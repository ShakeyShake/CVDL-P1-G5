"""Fetch the exported ONNX models from Hugging Face when they are not present locally.

Weights are never committed to Git. In deployment the service downloads them at startup from a
Hugging Face model repo named by the CVDL_HF_REPO environment variable. For local development
the models can instead sit in CVDL_ONNX_DIR directly (for example after running the export
script), in which case no download happens.
"""
from __future__ import annotations

import os
from pathlib import Path


def ensure_weights(runs: list[str], onnx_dir: Path, prefer_int8: bool = False) -> None:
    """Make sure an ONNX file exists for each run, downloading from Hugging Face if needed."""
    onnx_dir = Path(onnx_dir)
    onnx_dir.mkdir(parents=True, exist_ok=True)

    def present(tag: str) -> bool:
        return (onnx_dir / f"{tag}.onnx").exists() or (onnx_dir / f"{tag}.int8.onnx").exists()

    missing = [t for t in runs if not present(t)]
    if not missing:
        return

    repo = os.environ.get("CVDL_HF_REPO")
    if not repo:
        raise FileNotFoundError(
            f"ONNX models missing for {missing} in {onnx_dir} and CVDL_HF_REPO is not set. "
            "Either place the exported .onnx files there or set CVDL_HF_REPO to the model repo."
        )

    from huggingface_hub import hf_hub_download

    suffix = ".int8.onnx" if prefer_int8 else ".onnx"
    for tag in missing:
        filename = f"{tag}{suffix}"
        hf_hub_download(
            repo_id=repo, filename=filename, repo_type="model",
            local_dir=str(onnx_dir), token=os.environ.get("HF_TOKEN"),
        )
