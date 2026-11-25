"""Model loading and the image-to-tensor transform (PyTorch/timm).

Ported verbatim from ``cvdl_lib.py`` (``MEAN``/``STD``, ``fit_pad``, ``to_tensor``,
``build_model``) and the weights readme. This module is imported only where a model runtime is
needed (export and the service); the pure post-processing in this package does not depend on it,
so the parity tests run without torch.

Loading (from WEIGHTS_README.txt):
    m = timm.create_model("convnext_tiny.fb_in1k", pretrained=False, num_classes=8)
    m.load_state_dict(torch.load(path, map_location="cpu")); m.eval()
Input: team preprocessing (EXIF + RGB, fit-and-pad square), resized to 224, ImageNet mean/std.
Output order: 1, 2, 3, 3 vertex, 4, 5, 6, 7.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .config import K

# ImageNet statistics, identical to cvdl_lib.MEAN / cvdl_lib.STD.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
PAD_RGB = (0, 0, 0)
INPUT_SIZE = 224

# timm ids for the two deployment backbones (cvdl_lib.MODELS).
TIMM_ID = {
    "convnext_tiny": "convnext_tiny.fb_in1k",
    "deit_small": "deit_small_patch16_224.fb_in1k",
}


def model_key_for_run(tag: str) -> str:
    """Infer the backbone key from a run tag (e.g. 'deit_small_lr0.0001_s42_soft_all')."""
    if tag.startswith("convnext_tiny"):
        return "convnext_tiny"
    if tag.startswith("deit_small"):
        return "deit_small"
    raise ValueError(f"unknown backbone for run tag {tag!r}")


def fit_pad(img: Image.Image, size: int = INPUT_SIZE) -> Image.Image:
    """Keep aspect ratio, LANCZOS resize, centre on a black square. Ports cvdl_lib.fit_pad."""
    scale = min(size / img.width, size / img.height)
    w, h = max(1, round(img.width * scale)), max(1, round(img.height * scale))
    canvas = Image.new("RGB", (size, size), PAD_RGB)
    canvas.paste(img.resize((w, h), Image.Resampling.LANCZOS), ((size - w) // 2, (size - h) // 2))
    return canvas


def to_tensor_np(img: Image.Image) -> np.ndarray:
    """RGB PIL -> normalised CHW float32 numpy (1, 3, H, W). Ports cvdl_lib.to_tensor in numpy.

    Kept numpy-native so the ONNX runtime path needs no torch. The byte-for-byte maths matches
    cvdl_lib.to_tensor: pixels/255, then (x - mean) / std per channel.
    """
    x = np.asarray(img, dtype=np.float32) / 255.0          # H, W, C in [0, 1]
    x = x.transpose(2, 0, 1)                                 # C, H, W
    mean = np.asarray(MEAN, dtype=np.float32)[:, None, None]
    std = np.asarray(STD, dtype=np.float32)[:, None, None]
    x = (x - mean) / std
    return x[None, ...]                                      # 1, C, H, W


def preprocess_pil(img: Image.Image, apply_exif: bool = True) -> np.ndarray:
    """Full model-side transform from a raw uploaded image. Returns (1, 3, 224, 224).

    Reproduces the pipeline the models were trained on, in the self-contained form the app needs
    (Option A: EXIF correction plus a user rotate button, orientation checker not used):
      1. EXIF-transpose so camera-rotated photos are upright (skipped if the caller already
         applied a manual rotation).
      2. Convert to RGB.
      3. fit_pad to 224 (keep aspect ratio, LANCZOS, centre on black) — identical to
         cvdl_lib.fit_pad; fit-pad to 512 then 224 and fit-pad straight to 224 are equivalent
         because the padding ratio is preserved under a uniform resize.
      4. ImageNet normalisation.
    """
    if apply_exif:
        img = ImageOps.exif_transpose(img)
    return to_tensor_np(fit_pad(img.convert("RGB"), INPUT_SIZE))


def build_model(key: str, num_classes: int = K):
    """Create the timm backbone with a fresh K-way head (weights loaded separately)."""
    import timm

    return timm.create_model(TIMM_ID[key], pretrained=False, num_classes=num_classes)


def load_model(key: str, weights_path: str | Path):
    """Build the backbone and load a committed best.pt state_dict; returns an eval() model."""
    import torch

    model = build_model(key)
    state = torch.load(str(weights_path), map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def predict_logits(model, x_np: np.ndarray) -> np.ndarray:
    """Run a prepared (N, 3, 224, 224) numpy batch through a PyTorch model, return (N, K) logits."""
    import torch

    with torch.no_grad():
        out = model(torch.from_numpy(np.asarray(x_np, dtype=np.float32)))
    return out.cpu().numpy()
