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
