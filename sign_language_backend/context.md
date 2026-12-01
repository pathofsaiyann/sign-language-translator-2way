# AIML-SIGN current context

## Architecture and state
- Root project docs: README.md and FRONTEND_INTEGRATION.md (one level above backend).
  Canonical current state lives here; chronological history is docs/CONTEXT_HISTORY.md
  and progress.md. Read context/progress before work and update them after runs.
- Four supported entrypoints in scripts/: extract_gislr.py, train_gislr.py,
  server_websocket.py, inference_webcam.py. Shared preprocessing/event contracts
  are internal modules in scripts/_shared/. Pilot/placeholder/archive tooling and
  associated tests were removed; there are no legacy executable paths to maintain.
- Keep data/processed/, data/raw_shards/, models/, metadata.json and history intact.
  These existing assets were not regenerated or retrained during cleanup.

## Data and model
- Current scope is the deployed 19 signs. The optional expansion experiment is on hold.
- GISLR tensors: 7,327 raw finite float32 (64,180), train 5,967 / val 1,360;
  17 / 4 participant-isolated signers, zero overlap. Pose 0–17 (54 XYZ), left
  hand 0–20 (63 XYZ), right hand 0–20 (63 XYZ); missing joints zero-filled.
- Metadata schema v2 keeps original 30 requested indices; trained labels remap
  the 19 present signs to contiguous indices 0–18. Missing source signs were
  never substituted or synthesized. Data guide: docs/DATASET.md.
- BiLSTM: 180 input, 128 hidden, 2 bidirectional layers, dropout .4, linear 256→19.
  Shoulder midpoint/3D shoulder-distance normalization is shared between training
  and inference; invalid anchors mask frames. Training-only augmentation retained.
- Active assets: models/model_gislr_19class.pth, models/labels_19class.json,
  models/model_gislr_19class.config.json (shoulder_xyz_v1); training history is
  data/training_history.json. Best expanded 50-epoch val accuracy 71.1029% at
  epoch 45; final train 98.3912%, val 67.1324%. Live accuracy is unverified.
- Labels in index order: hello, bye, thankyou, please, yes, no, bad, water, drink, food, wait, home, see, look, go, tomorrow, where, who, man.

## Inference and gestures
- FastAPI loads strict weights_only state_dict, eval/inference_mode, shared CPU
  model lock. Per connection: dedicated worker-thread Holistic tracker, raw
  (1,64,180) FIFO. Static/missing hands bypass classification at variance .015.
- Warmup 64 frames; same label confidence >.70 for five continuous inference
  frames; adjacent duplicates suppressed; maximum 100 accepted glosses.
- Both wrists above their shoulders for 15 processed frames triggers submission.
  Raised-hand frames bypass classification, gesture latches until observed hands
  down, and empty gloss lists do not translate. No idle-timer sentence boundary.
- /ws/sign-language emits validated type=gloss_update, status (IDLE/SIGNING/
  SUBMITTING), sentence_complete or error, plus compatibility fields. One frame
  in flight; SUBMITTING is intermediate until completion/error. Ping/pong supported.
- /ws/two-way preserves private stage/submit drafts and room-scoped confirmed
  messages for the three-column frontend. Room IDs/sender strings are routing,
  not authenticated roles. Single worker; no persistence/replay or external pubsub.
- frontend/ mounts at http://localhost:8000; /health reports readiness. /webcam
  redirects to /. Sam controls left, confirmed chat center, Steve voice right.
  Web Speech drafts and sign previews never enter chat until confirmed. Optional
  TTS stops mic capture. Reference CLI remains a JPEG client with no local model.

## Environment, providers and security
- Root .env resolves to ENV_ROOT=backend ROOT.parent, explicitly loaded with
  override=True at server startup and each translation; reference CLI also uses
  root .env. Template is root .env.example; real keys were not changed or exposed.
- Translation: AsyncGroq openai/gpt-oss-20b → openai/gpt-oss-120b, then Gemini
  gemini-3.5-flash-lite via asyncio.to_thread; only after failure of every available
  attempt returns raw joined glosses. Groq 3s SDK / 4s async per model, Gemini
  12s HTTP / 12s async, retries=0; combined 20s budgets within 30s client limits.
- Request/model errors and missing credentials do not break the socket. Default
  logs omit transcript/provider body content; LLM_DEBUG=1 enables redacted details.
  Request and success logs include the provider model. Live synthetic translations
  succeeded independently on both Groq models and Gemini.
- HTTP CORS allow_origins=['*'], allow_credentials=False by default; override with
  SIGN_HTTP_ORIGINS. WebSockets independently check SIGN_ALLOWED_ORIGINS, default
  localhost:8000/3000/5173 and 127.0.0.1:8000. Native clients may omit Origin.
  Optional SIGN_WS_TOKEN native Bearer auth remains; browser session/role auth
  and gateway rate limiting are required before public deployment.
- JPEG-only decode, 2MiB JPEG / 3MiB JSON / 2048px side / 4MP limits, 8 active
  clients, 30s idle timeout; frontend-only static serving, CSP/nosniff/no-referrer.
- Root .env mode 0600. No hardcoded credentials found in scanned project text.
  Ignores cover .env/*.env, Python caches, both virtualenvs, .DS_Store and heavy
  processed/raw/run caches. Ignore rules were originally verified with 11 cases
  in a disposable repository. Git is now initialized; the 2026-11-20 handoff review
  scanned 48 historical text blobs without finding configured/provider credentials.

## 2026-11-09 cleanup and audit completion
- Removed obsolete pilot/placeholder/validator/archive scripts, three obsolete
  Python tests, duplicate web/ UI, legacy browser test and retired COLAB.md.
  Moved current docs under docs/ and preprocessing under scripts/_shared/.
- Processed cache ~343MiB; raw cache ~4GiB. All 7,327 NPY files remain. SHA-256
  hashes of weights/label/config, metadata and training history unchanged.
- Pillow upgraded from 12.3.0 to patched 13.0.0; requirements require >=13,<14.
  Active runtime pip-audit now reports one unique remaining protobuf advisory
  (two duplicate records): PYSEC-2026-1805 / CVE-2026-0994. MediaPipe 0.10.21
  requires protobuf<5; reported fixed versions 5.29.6 / 6.33.5 conflict. A compatible
  MediaPipe/protobuf migration remains a production blocker, not a clean audit.
- pip check also reports the existing MediaPipe platform metadata incompatibility,
  despite passing real Holistic smoke. Audit scope/limitations in docs/SECURITY_AUDIT.md.
- Passed 41 runtime/training/client Python tests + 6 extraction Python tests + 3
  frontend Node tests (50 total); targeted provider-log regression also passed.
  CLI help for extract/train/webcam verified. Full single-env discovery requires
  both data and runtime dependencies; existing workspace uses split environments.
- No live camera, microphone, TTS audio, model-provider request, public deployment,
  load/penetration test or data-environment vulnerability scan performed.
- Evidence: data/reports/cleanup_audit.json, runtime_versions.json,
  dependency_audit_before.json and dependency_audit.json. Restart normal server
  to load typed events, environment, provider and security changes.

## 2026-11-16 — Local backend and frontend launched
- Started the real FastAPI server with .venv-webcam/bin/python on localhost:8000;
  checkpoint loading and native MediaPipe Holistic startup completed successfully.
- Opened the unified frontend in the browser; UI reports Connected on /ws/two-way.
  Server process left running for user interaction. Camera/microphone remain opt-in.
- No source/model/data changes or live provider API requests were made.

## 2026-11-20 — Academic repository handoff review
- Re-ran 41 runtime/training/client Python tests, 6 extraction tests and 3 frontend
  Node tests: all 50 passed. No source-code or model changes were required.
- Checked tracked paths: private .env, virtualenv and Python cache paths were not
  tracked. Scanned 48 historical Git text blobs for configured/provider credential
  literals: none found. No commits, history rewriting or remote pushes performed.
- README now attributes the Kaggle ASL landmark dataset explicitly and distinguishes
  isolated recognition from Indian Sign Language. Added GPU handoff instructions:
  processed tensors must be transferred separately because they are gitignored;
  CUDA must be available before --device cuda training. GPU run remains unverified.
- Existing protobuf/MediaPipe advisory conflict and live provider/signing limitations
  remain. Documentation presents recorded metrics rather than claiming new GPU
  results or production readiness. Existing development history was preserved.

## 2026-11-20 — Detailed project study guide
- Created deliverables/AIML_SIGN_Project_Guide_Hinglish.docx at workspace root:
  18-page Hinglish overview covering scope/ASL attribution, per-class dataset
  counts, participant split, extraction, normalization/augmentation, BiLSTM,
  training/results, live inference, gestures, LLM fallback, voice/UI/protocol,
  file responsibilities, GPU handoff, limitations and 12 viva answers.
- Checked counts against metadata and metrics/config against saved training history;
  separates recorded CPU results from planned GPU training and live limitations.
- Used bundled document runtime; rendered the final DOCX and visually inspected
  all 18 pages. QA PDF/PNGs are temporary and not part of the user deliverable.
  No application/model/data changes or training were performed.

## 2026-11-23 — Approved 27-class vocabulary expansion prepared
- User proposed 30 labels; checked cached official source mapping/train.csv.
  we, come and stop are absent. User explicitly approved the 27 available classes.
- Added config/vocabulary_27class.json: deployed 19-class model label order retained,
  then child, give, have, sick, hungry, thirsty, now, why at indices 19–26.
- Source candidates total 10,216: 8,315 train / 1,901 val using existing 17/4 signer
  partition. 2,889 newly required parquet files are not cached; no real expanded
  extraction, provider download, GPU run or 27-class accuracy is claimed.
- Extractor supports --classes-file, --split-from and --dry-run. Explicit missing/
  duplicate labels fail; reference split must cover target participants without
  overlap. Metadata-only preflight passed without changing existing data.
- Trainer accepts --num-classes 19 or 27, validates coverage and exports count-named
  weights/labels/config. Default remains 19; expansion uses experiments/gislr_27class
  to isolate data, metadata, model and history. Model stays 180→BiLSTM128x2→256;
  output head becomes 27. Training is fresh, not resumed from 19-class weights.
- Server validates 19/27 label mappings and instantiates matching classifier.
  Optional paired SIGN_MODEL_WEIGHTS/SIGN_MODEL_LABELS select expanded artifacts;
  relative paths resolve against backend root. /health reports actual class count.
  Default active checkpoint remains the original 19-class model until explicitly
  selecting a verified new checkpoint and restarting.
- Passed 42 runtime/training/client + 7 extraction + 3 browser tests (52 total),
  including synthetic 27-class extraction/reruns, one-epoch temporary export and
  reload, paired env paths and health=27. Synthetic scores are not real results.
  Protected original weights/labels/config/metadata/history hashes are unchanged.
- Coverage report: data/reports/vocabulary_expansion_coverage.json. Commands and
  status: docs/VOCABULARY_EXPANSION.md; README and .env.example updated. Existing
  study-guide DOCX remains a dated explanation of the 19-class baseline.

## Gloss translation and draft validation
- Multi-gloss provider replies that echo the original words with only casing
  or punctuation changes advance to the next provider.
- The browser enables Sam's send button once the draft matches the current
  gloss sequence. If every provider fails, the raw draft stays private and
  the browser asks the user to retry translation or edit the draft.
- A live Groq call translated hello / water / please to
  "Hello, please give me water."
