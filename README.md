# CVDL-P1-G5: Norwood stage self-check

AAI3001 Computer Vision and Deep Learning group project (SIT). A web app that classifies a
single scalp or head photograph into a Hamilton-Norwood male-pattern hair-loss stage. It is a
self-check and screening aid, not a clinical diagnosis.

This `main` branch holds the **deployable web app** (the model served behind a frontend). The
research that produced the model lives on separate branches, one per workstream (see below).
The app is self-contained: it needs nothing from the other branches to run.

## This branch (`main`): the web app

```text
serving/   Inference service: FastAPI + onnxruntime, the exact-ported inference core
           (temperature, LAC range rule, multi-photo fusion, derived answers), the frozen
           final_inference.json and self-contained parity tests. Model weights are pulled from
           Hugging Face, never committed.
web/       Frontend (Next.js + Tailwind), deployed on Vercel. [in progress]
```

The deployed model is an **ONNX export** of the final runs (an optimised model), served with
onnxruntime so the container carries no PyTorch. Both a local (single ConvNeXt) and a cloud
(six-model ConvNeXt + DeiT ensemble) configuration are supported.

## Research workstreams (other branches)

Each part is independent and lives on its own branch. None imports code from another.

| Workstream | Branch | Contents |
|---|---|---|
| Shared preprocessing package | `preprocessing-handover` | EXIF/RGB/fit-pad pipeline, frozen split manifest, image-hash verification |
| Architecture and baseline comparison | `belle`, `wynn` | baseline comparison notebook; ResNet-18 + CORN ordinal baseline |
| Final model (selection, improvement, evaluation) | `shi-qi-final-model` | Phases 1-4, `cvdl_lib.py`, the full report and the frozen `final_inference.json` |
| Data scraper and labelling | `shi-qi-final-model` (`scraper/`) | web-image collection, de-duplication, filtering, review gallery |

To inspect a part: `git checkout <branch>`. (Branches can be renamed to purely functional names
if the team prefers.)

## Result (from the final-model evaluation)

Sealed TEST set, 210 real photos, opened once on 2026-11-21:

| System | macro-F1 | Within one stage |
|---|---:|---:|
| Cloud: ConvNeXt-Tiny + DeiT-Small ensemble (6 models) | 0.522 | 89.5% |
| Local: ConvNeXt-Tiny, single model | 0.488 | 91.0% |

Coarse answers are the most reliable: mild / moderate / advanced 83% correct; advanced or not
91%; crown involved or not 89-91%. Exact-stage accuracy is bounded by label quality (two labels
on the same photo agree only 48% of the time). Full methods and limitations are in the report on
the `shi-qi-final-model` branch (`final_model/REPORT.pdf`).

## Running the app locally

See `serving/README.md` for the inference service and `web/README.md` for the frontend. In
short: the service loads the ONNX model(s) and exposes `POST /predict` and `GET /health`; the
frontend talks to it. The local configuration runs with Wi-Fi off.

## Reproducing the research

Each branch documents its own setup. The model weights (not in Git) are shared separately and
hosted on Hugging Face for the app; the dataset photographs are not distributed.
