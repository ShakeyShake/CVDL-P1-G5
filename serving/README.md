# serving/ : inference core and service

This folder serves the frozen final model behind the web app. It is being built in steps; the
inference core below is complete and verified. The ONNX export, the model runtime and the
FastAPI service are added in later Phase 2 steps.

## Inference core (`cvdl_infer/`)

A pure-numpy port of the final-model inference logic. It has no PyTorch dependency, so it can
be tested against the committed run outputs without any model weights. Every constant is read
from `final_model/Phase 3 - improvements/outputs/final_inference.json`; nothing is re-tuned.

- `config.py` : class taxonomy (`STAGES`, groups, crown rule) and loaders for the frozen
  temperatures, LAC thresholds and view weights.
- `postprocess.py` : `softmax`, `temperature_scaled_probs` (mean of temperature-scaled softmax),
  `lac_set` (the range rule), and `derive_answers` (most likely stage and confidence, calibrated
  range, coarse group, crown involvement, and the display gauge position).
- `fusion.py` : the "visibility rules" multi-photo fusion (`blind` plus the weighted
  log-probability sum), ported from notebook 10, using the stored view weights.

Source of each ported piece is cited in the module docstrings (`cvdl_lib.py`, notebooks 10 and
11).

## Tests (`tests/`)

Parity tests prove the port reproduces the stored outputs exactly:

- `test_parity.py`
  - Argmax decode of each run's stored validation logits reproduces the macro-F1, accuracy,
    within-one, QWK and MAE in that run's `result.json`.
  - The frozen temperature + LAC rule on the stored TEST logits reproduces the coverage,
    average size, single-stage fraction and per-stage coverage in
    `Phase 4 - final evaluation/outputs/FINAL_test_coverage.csv`, for local and cloud at the
    80% and 90% targets.
  - The cloud ensemble (mean of temperature-scaled softmax, argmax) reproduces the TEST
    macro-F1 in `FINAL_test_summary.json`.
- `test_derived.py` : unit tests for the range selection, group/crown mapping, gauge position
  and the fusion blinding and weighting on small hand-checked inputs.

### Running the tests

```bash
cd serving
pip install -r requirements-core.txt
PYTHONPATH=. python -m pytest tests -q
```

The tests are self-contained: they read a small bundled fixture set under `tests/fixtures/`
(the six runs' stored logits and metrics, the Phase 4 coverage/summary tables and an image_id to
label map), so no other branch is needed. Set `CVDL_DATA` to the full research repo root to run
them against the originals instead. Current status: 23 passed.

## Inference service (`app/`)

FastAPI service that runs the ONNX model set through onnxruntime (no PyTorch) and applies the
inference core.

- `GET /health` : liveness plus which model set is loaded.
- `POST /predict` : multipart form with one or more `images`, a `views` label per image
  (`FRONT`/`TOP`/`LEFT`/`RIGHT`/`BACK`), optional `rotations` (0/90/180/270) per image, and an
  optional `target` (`80%` default, `90%`). Returns the group, crown flag, calibrated stage
  range, most likely stage with confidence, per-stage probabilities, the gauge position and a
  per-photo breakdown. Several photos of one person are fused with the visibility rules. Uploads
  are processed in memory and never written to disk.

Mode is set by `CVDL_MODE`: `local` (single ConvNeXt) or `cloud` (six-model ensemble). The ONNX
models load from `CVDL_ONNX_DIR`, or are downloaded from Hugging Face (`CVDL_HF_REPO`) at startup
if absent.

### Run locally

```bash
cd serving
pip install -r requirements-serve.txt
# get the ONNX models: either export them (needs requirements-export.txt and the .pt in _weights/)
PYTHONPATH=. python3 export/export_onnx.py
# then run the API (local mode = single model, works offline)
CVDL_MODE=local CVDL_ONNX_DIR=export/onnx PYTHONPATH=. uvicorn app.main:app --port 8080
```

The frontend points at this API. For the offline demo, run both the API and the frontend on the
laptop with Wi-Fi off.

### Docker / cloud

```bash
docker build -t norwood-api serving/
docker run -p 8080:8080 -e CVDL_MODE=cloud -e CVDL_HF_REPO=<user>/<repo> norwood-api
```

The image carries no PyTorch; the model set is fetched from Hugging Face at startup. For Cloud
Run, deploy this image and set `CVDL_MODE`, `CVDL_HF_REPO` and `CVDL_ALLOW_ORIGINS`.

