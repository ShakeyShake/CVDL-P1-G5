"""FastAPI inference service for the Norwood stage self-check.

Endpoints:
  GET  /health   -> liveness plus which model set is loaded.
  POST /predict  -> one or more photos of a single person, each with a view label and an
                    optional rotation; returns the group, crown flag, calibrated stage range,
                    most likely stage with confidence, per-stage probabilities and the gauge
                    position. Uploads are processed in memory and never written to disk.

The deployment mode ('local' single model or 'cloud' six-model ensemble) is set by the
CVDL_MODE environment variable. The model set loads once at startup.
"""
from __future__ import annotations

import os

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from cvdl_infer import TARGETS, VIEWS, load_config
from .download_weights import ensure_weights
from .runtime import ALLOWED_ROTATIONS, ONNX_DIR, ModelRunner

MODE = os.environ.get("CVDL_MODE", "cloud")
DEFAULT_TARGET = os.environ.get("CVDL_TARGET", "80%")
MAX_PHOTOS = int(os.environ.get("CVDL_MAX_PHOTOS", 6))
MAX_BYTES = int(os.environ.get("CVDL_MAX_UPLOAD_BYTES", 15_000_000))  # 15 MB per photo

app = FastAPI(title="Norwood stage self-check", version="1.0")

# The frontend (Vercel) calls this API cross-origin; restrict via CVDL_ALLOW_ORIGINS in prod.
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CVDL_ALLOW_ORIGINS", "*").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_runner: ModelRunner | None = None


@app.on_event("startup")
def _load():
    global _runner
    # Fetch the ONNX model set from Hugging Face if it is not already present locally.
    cfg = load_config()
    prefer_int8 = os.environ.get("CVDL_PREFER_INT8", "0") == "1"
    ensure_weights(cfg[MODE]["runs"], ONNX_DIR, prefer_int8=prefer_int8)
    _runner = ModelRunner(MODE)


@app.get("/health")
def health():
    if _runner is None:
        raise HTTPException(503, "model not loaded")
    return _runner.health()


@app.post("/predict")
async def predict(
    images: list[UploadFile] = File(..., description="One or more photos of the same person"),
    views: list[str] = Form(..., description="View label per image, aligned by order"),
    rotations: list[int] | None = Form(None, description="Optional rotation per image (0/90/180/270)"),
    target: str = Form(DEFAULT_TARGET, description="Coverage target for the stage range"),
):
    if _runner is None:
        raise HTTPException(503, "model not loaded")
    if target not in TARGETS:
        raise HTTPException(422, f"target must be one of {list(TARGETS)}")
    if len(images) != len(views):
        raise HTTPException(422, "images and views must have the same length")
    if not 1 <= len(images) <= MAX_PHOTOS:
        raise HTTPException(422, f"provide between 1 and {MAX_PHOTOS} photos")
    rots = rotations if rotations is not None else [0] * len(images)
    if len(rots) != len(images):
        raise HTTPException(422, "rotations, if given, must match the number of images")

    photos = []
    for img, view, rot in zip(images, views, rots):
        view = view.upper()
        if view not in VIEWS:
            raise HTTPException(422, f"unknown view {view!r}; expected one of {list(VIEWS)}")
        if int(rot) not in ALLOWED_ROTATIONS:
            raise HTTPException(422, f"rotation must be one of {ALLOWED_ROTATIONS}")
        raw = await img.read()
        if not raw:
            raise HTTPException(422, f"empty upload for a {view} image")
        if len(raw) > MAX_BYTES:
            raise HTTPException(413, f"image exceeds {MAX_BYTES} bytes")
        photos.append({"bytes": raw, "view": view, "rotation": int(rot)})

    try:
        return _runner.predict(photos, target=target)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:  # unreadable image, decode failure, etc.
        raise HTTPException(400, f"could not process the images: {e}")
