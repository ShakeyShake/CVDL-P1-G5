# CVDL-P1-G5: Norwood stage classification — final model and M4 scraper (Shi Qi)

AAI3001 CVDL project on male pattern balding. This branch contains Shi Qi's work: the M4 web-image scraper (`scraper/`) and the final model selection, improvement and evaluation (`final_model/`).

Model selection, improvement and final evaluation for the AAI3001 male-pattern-baldness project, built on the
team's frozen dataset split and shared preprocessing. The full write-up is in [`final_model/REPORT.pdf`](final_model/REPORT.pdf)
(source: [`final_model/REPORT.md`](final_model/REPORT.md)); the step-by-step working log with every finding and justification is in
[`final_model/docs/FINDINGS_LOG.md`](final_model/docs/FINDINGS_LOG.md).

## Result

On the sealed TEST set (210 real photos, opened once on 2026-11-21 after all settings were frozen):

| System | macro-F1 (95% CI) | NorwoodScore | Exact | Within one stage | QWK |
| --- | --- | --- | --- | --- | --- |
| **Cloud**: ConvNeXt-Tiny + DeiT-Small ensemble (6 models) | **0.522** (0.446–0.589) | **0.732** | 55.2% | 89.5% | 0.847 |
| **Local**: ConvNeXt-Tiny, single model | 0.488 (0.413–0.555) | 0.711 | 52.4% | 91.0% | 0.852 |
| Baseline: team ResNet-18 recipe, same pipeline | 0.390 (0.320–0.454) | 0.614 | 43.3% | 76.2% | 0.724 |

- Both final models beat the baseline on the same photos: +0.096 (local) and +0.131 (cloud) macro-F1, paired bootstrap P(better) 0.99 and 0.999.
- Coarse questions are much more reliable: mild / moderate / advanced 83% correct (κ 0.75); advanced (stage 5–7) or not 91%; crown involved (3 vertex and above) or not 89–91%.
- Calibrated "between" answers (e.g. "stage 6–7") contained the true stage 81% (local) and 78% (cloud) of the time at an 80% target, and 94% / 91% at a 90% target.
- Exact-stage accuracy is limited by label quality: two labels on the same picture agree only 48% of the time in our data, consistent with published reliability studies of the Hamilton–Norwood scale (Guarrera et al. 2009; Taylor et al. 2004).
- Intended use: a self-check or screening aid, not a clinical diagnosis.

## What was done

| Phase | Notebooks | Question | Outcome |
| --- | --- | --- | --- |
| 1. Fair comparison | `final_model/Phase 1 - model comparison/01–04` | Which architecture, under one recipe with 3 seeds and confidence intervals? | ConvNeXt-Tiny best (val macro-F1 0.559); top five statistically tied; ConvNeXt's errors significantly closer than ResNet-18's |
| 2. Synthetic data | `final_model/Phase 2 - synthetic data/05` | Do 739 FLUX.2 synthetic images help on real photos? | No (best change +0.008, not significant); synthetic-only model scores 0.19 on real photos |
| 2b. Label audit | `final_model/Phase 2 - synthetic data/06` | Are labels consistent? | 99 groups (207 TRAIN photos) carry conflicting stages, mostly the same Roboflow photo in two batches |
| 3a. Label decisions | `final_model/Phase 3 - improvements/07, 08` | How to train on disputed labels; handle rotated photos? | Soft labels adopted (+0.027 pooled, CI +0.001 to +0.055); rotation handled in the app |
| 3b. Model changes | `final_model/Phase 3 - improvements/09, 09b` | CORN head, 320 px, loss weighting, ensembles? | None significant; class-weighted loss kept; ConvNeXt + DeiT ensemble used for the cloud model |
| 3c. System additions | `final_model/Phase 3 - improvements/10, 11` | Combine several photos; calibrated ranges? | Visibility-rule fusion best per person (indicative, 53 people); conformal ranges with temperature scaling + LAC |
| 4. Final test | `final_model/Phase 4 - final evaluation/12` | Honest one-time estimate | Results above; lock file `outputs/TEST_OPENED.json` |

A custom **NorwoodScore** = mean of macro-F1, hard-pair-aware accuracy (near misses count only for stage pairs that
labellers disagree on in ≥ 10% of double-labelled TRAIN pictures: 1–2, 2–3, 3 vertex–4, 4–5, 6–7) and mean
neighbouring-pair AUC. Macro-F1 remains the primary, agreed metric.

## Folder layout

```text
scraper/                            M4 web-image scraper, labelling tool, combined-dataset builder, gallery (see scraper/README.md)
final_model/
  README.md                         this file
  REPORT.md, REPORT.pdf             full report (methods, results, limitations, references)
  requirements.txt                  exact library versions used
  docs/FINDINGS_LOG.md              working log: every check, decision and justification
  Phase 1 - model comparison/
    cvdl_lib.py                     shared code: data, augmentation, training, metrics, NorwoodScore, CORN, soft labels
    01_data_checks_and_cache.ipynb  integrity, shortcut and duplicate checks; image cache
    02_simple_baselines.ipynb       majority, source+view, frozen ResNet-50 / DINOv2 probes, k-NN
    03_finetune_comparison.ipynb    7 architectures x 3 learning rates x 3 seeds
    04_results_report.ipynb         leaderboard, bootstrap CIs, per stage/view/source, CPU speed
    outputs/                        result tables; runs/<run>/result.json + logits.npz (weights not committed)
  Phase 2 - synthetic data/         05 real vs synthetic, 06 label-conflict report, outputs/
  Phase 3 - improvements/           07–11 (label decisions, own review, CORN/320 px/ensembles, loss weighting,
                                    multi-photo fusion, between answers), outputs/ incl. final_inference.json
  Phase 4 - final evaluation/       12 one-time TEST evaluation, outputs/FINAL_*
  synthetic_generation/             M5 synthetic generator (team notebook adapted to run on a local GPU)
```

## Reproducing

1. Install PyTorch with CUDA, then `pip install -r final_model/requirements.txt` (versions as listed; Python 3.13).
2. Place the team's data under `final_model/Data/` (not committed): the preprocessing handover folder
   (`preprocessing.py`, `configs/`, `manifests/`), the `combined_dataset` folder (M1_D01 … M4) and the M5
   synthetic folder. `cvdl_lib.set_paths()` finds them automatically and checks every photo against the
   manifest's SHA-256; `DATA_DIR` in each notebook's first cell overrides the location.
3. Run the notebooks in order 01 → 12 with Jupyter. Every training run saves to `outputs/runs/<run>/` and is
   skipped when re-run, so an interrupted sweep resumes. Phase 1 takes about 1 h 45 min, Phases 2–3 about 4 h
   in total on an RTX 2060 SUPER.
4. Model weights (`best.pt`) are not in Git (45–110 MB each). The local model is
   `final_model/Phase 3 - improvements/outputs/runs/convnext_tiny_lr0.0003_s42_soft_all/best.pt`; the cloud ensemble is the
   six `*_soft_all` runs listed in `final_inference.json`.

TEST predictions were stored by every run at training time but were only scored in notebook 12, once, after
`final_inference.json` was frozen; its SHA-256 is recorded in `final_model/Phase 4 - final evaluation/outputs/TEST_OPENED.json`.

## Data and privacy

No dataset photographs, image caches or model weights are committed (see `final_model/.gitignore` and `scraper/.gitignore`). Figures that displayed
dataset photographs were removed from the committed notebook outputs; re-running a cell shows them locally.

## Contents of this branch

- `final_model/`: everything above.
- `scraper/` (repository root): the M4 web-image scraper (collect, de-duplicate, filter, review, package),
  the labelling tool, the combined-dataset builder and the review gallery. Code only; scraped images are
  excluded by `scraper/.gitignore`. See `scraper/README.md`.

## Limitations

No clinician-verified labels; validation was used for many decisions (validation scores are optimistic; the
once-opened TEST set is the honest estimate); rare classes are small (12 TEST photos of 3 vertex); TEST photos come
from the same web/Roboflow sources as training, so real-world performance may be lower. Details and future work
are in the report.
