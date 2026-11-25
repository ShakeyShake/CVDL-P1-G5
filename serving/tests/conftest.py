"""Shared fixtures and data loading for the parity tests.

The tests reproduce stored run outputs, so they need the committed run folders, the frozen
``final_inference.json``, the split manifest and the Phase 4 result tables. By default they
resolve these from the repository that contains this test file. Set the ``CVDL_DATA``
environment variable to point at an alternative root (used when running inside a sandbox where
only a copy of those files is available).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cvdl_infer import STAGE_TO_INDEX

LOCAL_RUNS = ["convnext_tiny_lr0.0003_s42_soft_all"]
CLOUD_RUNS = [
    "convnext_tiny_lr0.0003_s42_soft_all",
    "convnext_tiny_lr0.0003_s43_soft_all",
    "convnext_tiny_lr0.0003_s44_soft_all",
    "deit_small_lr0.0001_s42_soft_all",
    "deit_small_lr0.0001_s43_soft_all",
    "deit_small_lr0.0001_s44_soft_all",
]


def _data_root() -> Path:
    env = os.environ.get("CVDL_DATA")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for base in here.parents:
        if (base / "final_model").is_dir() and (base / "preprocessing").is_dir():
            return base
    raise FileNotFoundError("Could not locate repo root; set CVDL_DATA.")


ROOT = _data_root()
RUNS_DIR = ROOT / "final_model" / "Phase 3 - improvements" / "outputs" / "runs"
P4_DIR = ROOT / "final_model" / "Phase 4 - final evaluation" / "outputs"
CONFIG_PATH = ROOT / "final_model" / "Phase 3 - improvements" / "outputs" / "final_inference.json"
MANIFEST_PATH = ROOT / "preprocessing" / "manifests" / "split_manifest.csv"


@pytest.fixture(scope="session")
def cfg() -> dict:
    from cvdl_infer import load_config
    return load_config(CONFIG_PATH)


@pytest.fixture(scope="session")
def manifest() -> pd.DataFrame:
    m = pd.read_csv(MANIFEST_PATH)
    m["label"] = m["accepted_stage"].astype(str).map(STAGE_TO_INDEX).astype(int)
    return m.set_index("image_id")


def load_run(tag: str) -> dict:
    """Load one run's stored logits, ids and val metrics."""
    z = np.load(RUNS_DIR / tag / "logits.npz", allow_pickle=True)
    result = json.loads((RUNS_DIR / tag / "result.json").read_text())
    return {
        "tag": tag,
        "val_logits": z["val"].astype(np.float64),
        "test_logits": z["test"].astype(np.float64),
        "val_ids": [str(x) for x in z["val_ids"]],
        "test_ids": [str(x) for x in z["test_ids"]],
        "val": result["val"],
    }


def aligned_logits(tags: list[str], split: str) -> tuple[list[np.ndarray], list[str]]:
    """Return per-model logits for the given tags aligned to a common id order, plus ids.

    The six cloud runs must be averaged photo-by-photo, so each run is reindexed to the id
    order of the first run before stacking.
    """
    runs = [load_run(t) for t in tags]
    ref_ids = runs[0][f"{split}_ids"]
    out = []
    for r in runs:
        pos = {img: i for i, img in enumerate(r[f"{split}_ids"])}
        order = [pos[i] for i in ref_ids]
        out.append(r[f"{split}_logits"][order])
    return out, ref_ids
