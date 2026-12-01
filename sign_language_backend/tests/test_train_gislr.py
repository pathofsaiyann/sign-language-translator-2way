import importlib.util
from pathlib import Path
import unittest
import sys
import numpy as np
import json
import tempfile
import os
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "scripts"))
import torch

spec = importlib.util.spec_from_file_location('train_gislr', Path(__file__).resolve().parents[1] / 'scripts/train_gislr.py')
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


class TrainingTests(unittest.TestCase):
    def test_real_metadata_remapping_and_split(self):
        datasets, labels, participants = g.load_datasets(g.ROOT)
        self.assertEqual(len(labels),19)
        self.assertEqual(set(labels.values()),set(range(19)))
        self.assertEqual(labels['bad'],6)
        self.assertEqual(labels['man'],18)
        self.assertGreaterEqual(len(datasets['train']),608)
        self.assertGreaterEqual(len(datasets['val']),152)
        self.assertFalse(participants['train'] & participants['val'])
        for dataset in datasets.values():
            self.assertEqual(set(item[1] for item in dataset.items),set(range(19)))

    def test_shoulder_normalization_missing_and_invariance(self):
        raw = np.zeros((64,60,3),dtype=np.float32)
        raw[:20,11]=[1,2,3];raw[:20,12]=[3,2,3];raw[:20,18]=[5,4,3]
        norm=g.normalize_features(raw.reshape(64,180)).reshape(64,60,3)
        np.testing.assert_allclose(norm[0,11],[-.5,0,0])
        np.testing.assert_allclose(norm[0,12],[.5,0,0])
        np.testing.assert_allclose(norm[0,18],[1.5,1,0])
        transformed=raw.copy();active=np.any(raw!=0,axis=-1)
        transformed[active]=raw[active]*1.1+np.array([2,3,4])
        np.testing.assert_allclose(g.normalize_features(transformed.reshape(64,180)),norm.reshape(64,180),atol=1e-6)
        self.assertFalse(norm[20:].any());self.assertFalse(norm[:,0].any())
        raw[0,12]=raw[0,11];raw[1,11]=0;raw[2,11]=np.nan
        invalid=g.normalize_features(raw.reshape(64,180))
        self.assertTrue(np.isfinite(invalid).all());self.assertFalse(invalid[:3].any())

    def test_training_augmentation_and_validation_determinism(self):
        datasets,_,_=g.load_datasets(g.ROOT)
        train,val=datasets['train'],datasets['val']
        raw=train.items[0][0].clone()
        a,_,length=train[0];b,_,_=train[0]
        self.assertFalse(torch.equal(a,b));torch.testing.assert_close(train.items[0][0],raw)
        missing=raw.reshape(64,60,3).eq(0).all(-1)
        self.assertFalse(a.reshape(64,60,3)[missing].any())
        self.assertTrue(torch.isfinite(a).all())
        torch.testing.assert_close(val[0][0],val[0][0])
        dense=torch.ones(64,180)
        masked=g.augment_features(dense).eq(0).all(-1).sum().item()
        self.assertTrue(7<=masked<=9)

    def test_27_training_exports_and_server_compatibility(self):
        words=json.loads((g.ROOT/'config/vocabulary_27class.json').read_text())
        self.assertEqual(len(words),27)
        original=json.loads((g.ROOT/'models/labels_19class.json').read_text())
        self.assertEqual(words[:19],list(original))
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);metadata={'schema_version':2,'class_to_index':{w:i for i,w in enumerate(words)},'samples':{},'sample_info':{}}
            for split,participant in [('train','train-person'),('val','val-person')]:
                for index,word in enumerate(words):
                    relative=f'data/processed/{split}/{word}/{index}.npy'
                    path=root/relative;path.parent.mkdir(parents=True,exist_ok=True)
                    x=np.zeros((64,60,3),dtype=np.float32)
                    x[:3,11]=[.2,.5,.1];x[:3,12]=[.8,.5,.1];x[:3,18]=[.4,.3,.1]
                    np.save(path,x.reshape(64,180))
                    metadata['samples'][relative]=index
                    metadata['sample_info'][relative]={'split':split,'sign':word,'sequence_id':str(index),'participant_id':participant}
            (root/'metadata.json').write_text(json.dumps(metadata))
            datasets,labels,_=g.load_datasets(root,expected_classes=27)
            self.assertEqual(len(labels),27)
            with self.assertRaises(ValueError):g.load_datasets(root)
            with patch.object(sys,'argv',['train_gislr.py','--root',str(root),'--num-classes','27','--device','cpu','--epochs','1','--threads','2']):g.main()
            self.assertFalse((root/'models/model_gislr_19class.pth').exists())
            import server_websocket as server
            runtime=server.Runtime(server.Settings(weights=root/'models/model_gislr_27class.pth',labels=root/'models/labels_27class.json'))
            self.assertEqual(runtime.model.classifier.out_features,27)
            self.assertEqual(runtime.labels,words)
            index,confidence=runtime.predict(np.zeros((1,64,180),dtype=np.float32))
            self.assertTrue(0<=index<27);self.assertTrue(0<=confidence<=1)
            history=json.loads((root/'data/training_history.json').read_text())
            self.assertTrue(history['checkpoint_verified'])
            self.assertEqual(history['config']['num_classes'],27)
            with patch.dict(os.environ,{'SIGN_MODEL_WEIGHTS':str(root/'models/model_gislr_27class.pth'),'SIGN_MODEL_LABELS':str(root/'models/labels_27class.json')}):
                settings=server.Settings.from_env()
                self.assertEqual(settings.weights,root/'models/model_gislr_27class.pth')
                from fastapi.testclient import TestClient
                app=server.create_app(settings,runtime_factory=lambda _:runtime,
                                      detector_factory=lambda:SimpleNamespace(close=lambda:None))
                with TestClient(app) as client:self.assertEqual(client.get('/health').json()['classes'],27)
            with patch.dict(os.environ,{'SIGN_MODEL_WEIGHTS':'some.pth','SIGN_MODEL_LABELS':''}):
                with self.assertRaisesRegex(ValueError,'both SIGN_MODEL'):server.Settings.from_env()

    def test_padding_and_backward(self):
        torch.set_num_threads(2)
        model = g.GISLRBiLSTM().eval()
        x = torch.randn(2,64,180)
        x[0,10:] = 0
        lengths = torch.tensor([10,64])
        logits = model(x,lengths)
        self.assertEqual(logits.shape,(2,19))
        changed = x.clone()
        changed[0,10:] = 100
        torch.testing.assert_close(model(changed,lengths),logits)
        torch.testing.assert_close(model(x),logits)
        loss = torch.nn.CrossEntropyLoss()(logits,torch.tensor([0,18]))
        loss.backward()
        self.assertTrue(torch.isfinite(model.classifier.weight.grad).all())


if __name__ == '__main__':
    unittest.main()
