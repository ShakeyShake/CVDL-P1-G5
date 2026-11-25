"""Model runtime: load the ONNX model set for a mode and turn uploaded photos into answers.

The maths is the exact-ported inference core (cvdl_infer): per photo, average the
temperature-scaled softmax over the model set; across photos of one person, fuse with the
visibility rules; then derive the stage, calibrated range, group and crown answers. Models run
through onnxruntime, so this process needs no PyTorch.

Model set, temperature, thresholds and view weights all come from the frozen
``final_inference.json`` bundled in serving/.
"""
from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from cvdl_infer import (
    DEFAULT_TARGET,
    load_config,
    temperature_scaled_probs,
    threshold_for,
    temperature_for,
)
from cvdl_infer.fusion import fuse_visibility
from cvdl_infer.models import preprocess_pil
from cvdl_infer.postprocess import derive_answers

# Where the exported ONNX models live locally. Overridable; the deploy step points this at the
# directory the weights are downloaded into from Hugging Face.
ONNX_DIR = Path(os.environ.get("CVDL_ONNX_DIR", Path(__file__).resolve().parents[1] / "_weights" / "onnx"))
ALLOWED_ROTATIONS = (0, 90, 180, 270)


def _resolve_onnx(tag: str) -> Path:
    """Prefer the FP32 export; fall back to the INT8 file if only that is present."""
    fp32 = ONNX_DIR / f"{tag}.onnx"
    if fp32.exists():
        return fp32
    int8 = ONNX_DIR / f"{tag}.int8.onnx"
    if int8.exists():
        return int8
    raise FileNotFoundError(f"No ONNX model for run {tag!r} in {ONNX_DIR}")


class ModelRunner:
    """Holds the onnxruntime sessions for one deployment mode and runs the full pipeline."""

    def __init__(self, mode: str, onnx_dir: Path | None = None, threads: int | None = None):
        if mode not in ("local", "cloud"):
            raise ValueError("mode must be 'local' or 'cloud'")
        global ONNX_DIR
        if onnx_dir is not None:
            ONNX_DIR = Path(onnx_dir)
        self.mode = mode
        self.cfg = load_config()
        self.runs = list(self.cfg[mode]["runs"])
        self.temperature = temperature_for(self.cfg, mode)
        self.view_weights = self.cfg["multi_photo_fusion"]["view_weights"]

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads or os.environ.get("CVDL_THREADS", 4))
        so.inter_op_num_threads = 1
        self.sessions = []
        for tag in self.runs:
            sess = ort.InferenceSession(str(_resolve_onnx(tag)), so, providers=["CPUExecutionProvider"])
            self.sessions.append((tag, sess, sess.get_inputs()[0].name))

    # -- image handling -------------------------------------------------------------------
    @staticmethod
    def _load_image(raw: bytes, rotation: int) -> Image.Image:
        """Decode bytes, auto-upright by EXIF, then apply the user's manual rotation if any.

        Uploads are held in memory only; nothing is written to disk.
        """
        if rotation not in ALLOWED_ROTATIONS:
            raise ValueError(f"rotation must be one of {ALLOWED_ROTATIONS}")
        img = Image.open(io.BytesIO(raw))
        img = ImageOps.exif_transpose(img)
        if rotation:
            img = img.rotate(-rotation, expand=True)  # PIL rotates counter-clockwise
        return img

    def _photo_probs(self, img: Image.Image) -> np.ndarray:
        """One photo -> averaged temperature-scaled probabilities over the model set."""
        x = preprocess_pil(img, apply_exif=False)  # EXIF already applied in _load_image
        logits = [sess.run(None, {name: x})[0] for _, sess, name in self.sessions]
        return temperature_scaled_probs(logits, self.temperature)[0]

    # -- public API -----------------------------------------------------------------------
    def predict(self, photos: list[dict], target: str = DEFAULT_TARGET) -> dict:
        """Run one or more photos of a single person and return the derived answers.

        ``photos`` is a list of {"bytes": ..., "view": "FRONT"|..., "rotation": 0|90|180|270}.
        """
        if not photos:
            raise ValueError("no photos provided")
        q = threshold_for(self.cfg, self.mode, target)

        per_photo_probs, views, per_photo = [], [], []
        for p in photos:
            img = self._load_image(p["bytes"], int(p.get("rotation", 0)))
            probs = self._photo_probs(img)
            per_photo_probs.append(probs)
            views.append(p["view"])
            per_photo.append({"view": p["view"], **derive_answers(probs, q)})

        if len(per_photo_probs) == 1:
            fused = per_photo_probs[0]
            fusion_used = "single photo"
        else:
            fused = fuse_visibility(per_photo_probs, views, self.view_weights)
            fusion_used = "visibility rules"

        answers = derive_answers(fused, q)
        return {
            "mode": self.mode,
            "coverage_target": target,
            "fusion": fusion_used,
            "n_photos": len(photos),
            # Option A: EXIF correction plus the user rotate button; the orientation checker is
            # not used, so orientation is resolved by EXIF and any manual rotation only.
            "orientation_status": "EXIF_AND_MANUAL_ONLY",
            **answers,
            "per_photo": per_photo,
        }

    def health(self) -> dict:
        return {
            "status": "ok",
            "mode": self.mode,
            "models_loaded": len(self.sessions),
            "runs": self.runs,
            "temperature": self.temperature,
            "onnx_dir": str(ONNX_DIR),
        }
