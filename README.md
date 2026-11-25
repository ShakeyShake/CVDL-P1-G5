# CVDL-P1-G5: Norwood stage classification

AAI3001 Computer Vision and Deep Learning group project (SIT). The system classifies a single scalp or head photograph into a Hamilton-Norwood male-pattern hair-loss stage and serves that model through a web app. It is a self-check and screening aid, not a clinical diagnosis.

## Repository layout

```text
preprocessing/   Shared preprocessing package: public interface preprocessing.py, runtime/, configs/,
                 manifests/ and orientation assets. The frozen dataset split and image-hash verification live here.
training/        Exploratory and baseline notebooks: architecture/baseline comparison, a ResNet-18 + CORN
                 ordinal baseline, and a ResNet-18 improvement study.
final_model/     Model selection, improvement and final evaluation (Phases 1-4), the shared cvdl_lib.py,
                 the frozen final_inference.json, and the full report.
scraper/         M4 web-image scraper, labelling tool, combined-dataset builder and review gallery.
serving/         (coming) Inference service, model export and Dockerfile.
web/             (coming) Frontend.
```

## Result

On the sealed TEST set (210 real photos, opened once on 2026-11-21 after all settings were frozen):

| System | macro-F1 (95% CI) | NorwoodScore | Exact | Within one stage | QWK |
| --- | --- | --- | --- | --- | --- |
| Cloud: ConvNeXt-Tiny + DeiT-Small ensemble (6 models) | 0.522 (0.446-0.589) | 0.732 | 55.2% | 89.5% | 0.847 |
| Local: ConvNeXt-Tiny, single model | 0.488 (0.413-0.555) | 0.711 | 52.4% | 91.0% | 0.852 |
| Baseline: ResNet-18 recipe, same pipeline | 0.390 (0.320-0.454) | 0.614 | 43.3% | 76.2% | 0.724 |

Coarse questions are the most reliable: mild / moderate / advanced 83% correct (kappa 0.75); advanced (stage 5-7)
or not 91%; crown involved (3 vertex and above) or not 89-91%. Exact-stage accuracy is bounded by label quality:
two labels on the same picture agree only 48% of the time, consistent with published reliability studies of the
Norwood scale.

Full methods, results, limitations and references are in `final_model/REPORT.pdf` (source `final_model/REPORT.md`);
the step-by-step working log is in `final_model/docs/FINDINGS_LOG.md`.

## Classes

Eight stages in fixed order: `1, 2, 3, 3 vertex, 4, 5, 6, 7`. The index order is defined in
`preprocessing/preprocessing.py` (`STAGE_LABELS` / `STAGE_TO_INDEX`) and must not be reordered or renamed
(`3 vertex`, not `3V`).

## Shared preprocessing

All models consume the same pipeline through `preprocessing/preprocessing.py` (see `preprocessing/README.md`).
It verifies the frozen split manifest and per-image hashes, applies EXIF orientation, converts to RGB, optionally
augments TRAIN images, and fits and pads to 512 x 512. Model-specific steps (resize to 224, ToTensor, ImageNet
normalisation) belong to each model.

Two files in this package are SHA-256 verified with Windows CRLF line endings (`manifests/split_manifest.csv` and
the orientation `reference_provenance.json`) and are pinned with `-text` in `.gitattributes`. Do not convert them to
LF; it breaks the manifest and reference-provenance hash checks at load time.

## Data and privacy

No dataset photographs, image caches or model weights are committed (see `final_model/.gitignore`,
`scraper/.gitignore` and `preprocessing/.gitignore`). Model weights (45-110 MB each) are shared separately, never in
Git. Figures that displayed dataset photographs were removed from committed notebook outputs; re-running a cell
regenerates them locally.

## Reproducing

1. Install PyTorch (with CUDA for training) and the per-area requirements (`final_model/requirements.txt`,
   `preprocessing/requirements.txt`; Python 3.13).
2. Place the team data where each area's README expects it (not committed).
3. Preprocessing: see `preprocessing/README.md`. Model work: run the `final_model/` notebooks 01 to 12 in order;
   every run resumes if interrupted. The local model is the ConvNeXt-Tiny `*_soft_all` run; the cloud model is the
   six `*_soft_all` runs listed in `final_model/Phase 3 - improvements/outputs/final_inference.json`.

## Intended use and limitations

Self-check or screening aid only, not a medical diagnosis. It detects male-pattern loss; patchy loss, loss from
tight hairstyles and female-pattern loss need a doctor. Labels are not clinician-verified, validation scores are
optimistic, rare classes are small (12 TEST photos of 3 vertex), and TEST photos share sources with training, so
real-world performance may be lower. Details and future work are in the report.
