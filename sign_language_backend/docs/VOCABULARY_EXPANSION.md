# GISLR expansion from 19 to 27 classes

The requested 30-word list contains three exact labels absent from the official
cached GISLR label map and train.csv: `we`, `come`, `stop`. The approved scope is
27 available classes. No aliases or replacement samples are fabricated.

`config/vocabulary_27class.json` preserves the deployed 19 label indices and
appends `child`, `give`, `have`, `sick`, `hungry`, `thirsty`, `now`, `why` as indices
19–26. Reordering the first 19 labels from the proposal would invalidate the old
mapping, so its existing order is retained. The classifier still needs retraining:
a 19-logit checkpoint cannot recognize eight added signs merely by changing JSON.

## Coverage and current status

The source CSV has 10,216 candidate sequences across these 27 signs, including
2,889 for the eight added classes. The original metadata's 17/4 participant split
covers all target participants and is reused explicitly with --split-from.
See data/reports/vocabulary_expansion_coverage.json for counts per class/split.
Candidate counts do not guarantee every sequence passes feature/normalization checks.

The original 7,327 tensors and all active 19-class model assets are preserved.
None of the new 2,889 source parquet files are cached yet. Metadata preflight has
passed; no real 27-class dataset or trained checkpoint is claimed. Unit tests use
a tiny temporary synthetic dataset only to verify shape/export/reload behavior.
The default server continues to load the trained 19-class model.

## Extract into an isolated experiment directory

Run from sign_language_backend. These commands do not overwrite base metadata,
processed tensors, weights or training history:

```sh
# Validate source labels/participant assignments without downloads or NPY writes.
../.venv/bin/python scripts/extract_gislr.py \
  --classes-file config/vocabulary_27class.json \
  --split-from metadata.json --output-root experiments/gislr_27class --dry-run

# Configure Kaggle credentials/competition access, then download missing files.
../.venv/bin/python scripts/extract_gislr.py \
  --classes-file config/vocabulary_27class.json \
  --split-from metadata.json --output-root experiments/gislr_27class \
  --download --prompt-token
```

The extractor reuses its raw source cache; the isolated output initially converts
cached original-class parquet files again. Interrupted reruns validate existing
expanded outputs before adding missing samples. The explicit vocabulary must
contain unique exact available labels; absent labels fail before output extraction.
Do not point the new vocabulary at the old output root: old metadata indices differ.

## Train on the expanded metadata

After extraction completes and every class has valid examples in both splits:

```sh
python scripts/train_gislr.py --root experiments/gislr_27class \
  --num-classes 27 --device cuda --epochs 50
```

Use a CUDA-compatible PyTorch build on the GPU machine. CPU testing can use
--device cpu; timings/accuracy for the new dataset are not measured yet. Tensor
shape, normalization, augmentations, BiLSTM dimensions and regularization stay the
same; the classifier changes from 256→19 to 256→27. This starts a fresh model,
not a resumed 19-class checkpoint. The loader rejects missing split/class coverage.

Exports under experiments/gislr_27class:

- models/model_gislr_27class.pth
- models/labels_27class.json
- models/model_gislr_27class.config.json
- data/training_history.json

The default --num-classes 19 retains existing script/checkpoint compatibility.
Both vocabularies need their own matching weights, labels and normalization config.

## Switch inference only after validating the new checkpoint

From sign_language_backend, export both paths and restart the server:

```sh
export SIGN_MODEL_WEIGHTS=experiments/gislr_27class/models/model_gislr_27class.pth
export SIGN_MODEL_LABELS=experiments/gislr_27class/models/labels_27class.json
python scripts/server_websocket.py
```

Both variables must be supplied together. Relative paths resolve against the
backend directory. Config must match the labels; strict state loading rejects a
wrong classifier shape. /health reports the loaded class count. Unset both
variables to return to default 19-class assets. Root .env override semantics apply.
The browser protocol, feature shape, confidence/motion gates and submit gesture
are unchanged. A running old server must be restarted to load code/assets.

This expansion adds recognized words, not guaranteed grammatical intent or fluent
continuous-ASL translation. Evaluate sign-level confusion and sentence faithfulness
on unseen signers before claiming accuracy improvement.
