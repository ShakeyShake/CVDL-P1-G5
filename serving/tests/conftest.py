"""Shared fixtures and data loading for the parity tests.

The tests are self-contained: they read a small bundled fixture set under tests/fixtures/
(the six runs' stored logits and metrics, the Phase 4 coverage/summary tables and a tiny
image_id to label map). Set the ``CVDL_DATA`` environment variable to point at the full
research repo root instead, if you want to run the tests against the originals.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

LOCAL_RUNS = ["convnext_tiny_lr0.0003_s42_soft_all"]
CLOUD_RUNS = [
    "convnext_tiny_lr0.0003_s42_soft_all",
    "convnext_tiny_lr0.0003_s43_soft_all",
    "convnext_tiny_lr0.0003_s44_soft_all",
    "deit_small_lr0.0001_s42_soft_all",
    "deit_small_lr0.0001_s43_soft_all",
    "deit_small_lr0.0001_s44_soft_all",
]

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _paths():
    """Resolve fixture paths, honouring CVDL_DATA (full repo) over the bundled fixtures."""
    env = os.environ.get("CVDL_DATA")
    if env:
        root = Path(env)
        return {
            "runs": root / "final_model" / "Phase 3 - improvements" / "outputs" / "runs",
            "coverage": root / "final_model" / "Phase 4 - final evaluation" / "outputs" / "FINAL_test_coverage.csv",
            "labels_from_manifest": root / "preprocessing" / "manifests" / "split_manifest.csv",
        }
    return {
        "runs": FIXTURES / "runs",
        "coverage": FIXTURES / "FINAL_test_coverage.csv",
        "labels_csv": FIXTURES / "labels.csv",
    }


PATHS = _paths()
RUNS_DIR = PATHS["runs"]
COVERAGE_CSV = PATHS["coverage"]


@pytest.fixture(scope="session")
def cfg() -> dict:
    from cvdl_infer import load_config
    return load_config()  # uses the bundled serving/final_inference.json


@pytest.fixture(scope="session")
def labels() -> pd.Series:
    """image_id -> integer label, from the bundled labels.csv or the full manifest."""
    from cvdl_infer import STAGE_TO_INDEX
    if "labels_csv" in PATHS:
        df = pd.read_csv(PATHS["labels_csv"])
        return df.set_index("image_id")["label"]
    m = pd.read_csv(PATHS["labels_from_manifest"])
    m["label"] = m["accepted_stage"].astype(str).map(STAGE_TO_INDEX).astype(int)
    return m.set_index("image_id")["label"]


def load_run(tag: str) -> dict:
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
    """Per-model logits for the given tags aligned to a common id order, plus the ids."""
    runs = [load_run(t) for t in tags]
    ref_ids = runs[0][f"{split}_ids"]
    out = []
    for r in runs:
        pos = {img: i for i, img in enumerate(r[f"{split}_ids"])}
        out.append(r[f"{split}_logits"][[pos[i] for i in ref_ids]])
    return out, ref_ids
