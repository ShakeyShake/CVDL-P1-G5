# Preprocessing handover

Start with `preprocessing_handover.ipynb`. The public Python interface is
`preprocessing.py`. The `runtime/` folder contains the shared implementation
used by that interface and must remain beside it. Do not copy notebook cells
into either baseline.

## Setup

Use Python 3.12 and install `requirements.txt` into the baseline environment.
The exact environment used for local verification is recorded in
`PACKAGE_PROVENANCE.json`. Compatibility with every allowed dependency version
has not been established. No installation occurs when importing the module.

This `handover_github/` folder is the sharing copy without dataset photographs.
Code, checker assets, configuration and manifests are included:

```text
handover_github/
  preprocessing_handover.ipynb
  preprocessing.py
  runtime/
  assets/
  configs/
  manifests/
  data/                 placeholder only, no photographs
  requirements.txt
  README.md
```

The notebook uses `Preprocessor.for_dataset()`, which resolves `data/` relative
to the packaged configuration. Supply the same dataset folders under `data/` before enabling dataset examples
or export. The supplied manifest references 1,399 photographs, but their image
files are deliberately absent here. No source-project code, catalogue or archive
is required. Image hashes will be checked against the saved manifest.
`Preprocessor()` remains prediction-only and does not load dataset metadata.
Explicit `dataset_root` remains available when another location is preferred.

Python and installed dependencies are prerequisites. For a local environment
inside this folder, use `python -m venv .venv`, then install requirements using
that environment's Python. The environment is not included in the upload list.

The preprocessing and augmentation comparison cells run bounded examples
directly and display labelled before/after photographs. If local photographs
are absent, the cell reports the missing path. `EXPORT_ALL_FIXED` remains false.
Full export is a separate optional operation. No full-dataset preprocessing is claimed as done.

## User-managed GitHub upload

The user will upload this image-free deliverable after local work is complete. No GitHub
repository URL or assistant push is required. Upload the files listed in
`UPLOAD_FILES.txt`, keeping the directory structure. That list includes code,
metadata and required checker assets, but excludes photographs, local outputs,
tests and environments. On the receiving machine, supply photographs under `data/`.

The local `data/` photograph contents are Git-ignored. Browser uploads do not
apply `.gitignore`, so select only the listed files rather than dragging the
entire working folder. The checkpoint is approximately 46.8 MB. If the chosen
upload method cannot accept it, use the preserved checkpoint source and SHA-256
under `assets/` to obtain the exact file separately.

## Shared split

Both baselines must use `manifests/split_manifest.csv`:

| Split | Photographs |
|---|---:|
| TRAIN | 980 |
| VALIDATION | 209 |
| TEST | 210 |

Stage `3V` was explicitly mapped to `3 vertex`. Six user-held records are listed
in `manifests/held_for_review.csv` and have no split membership. Person IDs were
confirmed local to each batch. Known identity, duplicate-group, explicit
duplicate-link and exact-hash connections were kept together. The compact
sharing manifest preserves the same 1,399 memberships and supplied labels while
omitting nested annotation notes. The original detailed records remain in the
source project. Manifest and original-image hashes are checked during use.

There are 905 included photographs without person IDs. Unknown overlap and
unrecorded duplicates cannot be ruled out. Some batches are absent from the
validation/test sets. The split does not establish representative evaluation.

## Baseline calls

```python
from preprocessing import Preprocessor, STAGE_TO_INDEX, close_result

processor = Preprocessor.for_dataset()
record = processor.records("TRAIN")[0]
result = processor.training(record["image_id"], epoch=current_epoch)
image = result["image"]
label_index = STAGE_TO_INDEX[record["accepted_stage"]]
# Convert image to the actual model tensor and normalise as its specification requires.
close_result(result)
```

The explicit shared class order is `1`, `2`, `3`, `3 vertex`, `4`, `5`, `6`, `7`.
Both model owners must retain the same encoding or document an equivalent
mapping. The functions return an RGB PIL photograph, source-canvas validity and
a trace. They do not apply model-specific normalisation, train a model or claim
validated tensors. Source-canvas validity is not a head, hair or coverage mask.

For validation/test, use `processor.fixed(image_id)` or
`processor.iter_split("VALIDATION")` / `processor.iter_split("TEST")`.
`processor.training` and augmented iteration reject non-TRAIN records. Advance
the epoch once per actual training epoch. The seed is configurable and defaults
to 42. Random augmentation is rotation within +/-10 degrees and brightness and
contrast factors within 0.9 to 1.1. Training augmentation runs from the original
photograph before resizing and padding.

## Dataset application and fixed export

The notebook provides a bounded real-image demonstration and an optional
`export_fixed` call covering all 1,399 records. Full export is disabled by default.
No full-dataset transformed set is included or claimed as already produced.
The export creates RGB PNGs, a processed manifest and per-image trace/error
records in a new folder. Existing folders are never overwritten or resumed.
`complete.json` means all requests were accounted for, not that all succeeded.
Check `summary.json` for errors, HELD outcomes and unresolved orientations.

The fixed cache can serve fixed inspection or evaluation. It must not replace
original-file TRAIN augmentation with augmentation after resizing. Use the
training API on originals to preserve the recorded operation order. Generated
images and local outputs are excluded by `.gitignore`.

## Future photographs

```python
from preprocessing import Preprocessor, close_result

processor = Preprocessor()
result = processor.process_bytes(actual_camera_or_upload_bytes)
# processor.process_file(actual_image_path) is also supported.
orientation_status = result["orientation_status"]
image = result["image"]
close_result(result)
```

No dataset root, manifest membership, stage or view is required for these calls.
No missing annotation is inferred. Calls do not display a review UI or learn
online. Invalid EXIF and unreadable photographs remain explicit failures.

## Orientation and other limitations

The actual sequence is original pixels, valid EXIF correction, automatic checker
attempt, selected fallback, RGB conversion, optional TRAIN augmentation, then
proportional fit and padding. The provisional target is configurable 512 x 512.

**Automatic acceptance remains disabled.** Current outputs use valid EXIF only
and retain `UNRESOLVED_EXIF_ONLY` with `ready_for_model=False`. Photographs can
remain sideways or upside down. A successful export or RGB canvas does not
establish uprightness or model readiness. Baseline owners must explicitly retain
and decide how to handle this limitation rather than silently changing the flag.

The checker assets include a pinned backbone, reference vectors and a minimal
hashed reference-provenance list in the original vector order. Saved query
rotation decisions and the old review JSON are not included or consulted.
Training-reference provenance remains distinct from independent evaluation.
Upstream checkpoint source and digest are retained under `assets/`. This task
does not assign a new licence to third-party weights or reference data.

ICC normalisation, full-dataset visual quality, actual baseline loaders/workers,
model-specific normalisation and training benefit remain unverified. Heatmaps,
face removal, synthetic generation, test files and historical experiments are
outside this handover package.
