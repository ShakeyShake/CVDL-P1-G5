"""Parity tests: prove the ported inference core reproduces the stored run outputs exactly.

These run against the committed logits and result tables, so they need no model weights.

  - Decode parity: argmax over each run's stored validation logits reproduces the macro-F1,
    accuracy, within-one, QWK and MAE recorded in that run's result.json.
  - Range parity: the frozen temperature + LAC rule, applied to the stored TEST logits,
    reproduces the coverage, average size and single-stage fractions in FINAL_test_coverage.csv
    for both the local and cloud systems at the 80% and 90% targets, including the per-stage
    coverage columns.
  - Ensemble parity: the cloud ensemble (mean of temperature-scaled softmax, argmax) reproduces
    the macro-F1 recorded in FINAL_test_summary.json.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score, f1_score

from cvdl_infer import K, lac_set, temperature_scaled_probs, threshold_for, temperature_for
from conftest import CLOUD_RUNS, LOCAL_RUNS, P4_DIR, aligned_logits, load_run

ALL_RUNS = [
    "convnext_tiny_lr0.0003_s42_soft_all",
    "convnext_tiny_lr0.0003_s43_soft_all",
    "convnext_tiny_lr0.0003_s44_soft_all",
    "deit_small_lr0.0001_s42_soft_all",
    "deit_small_lr0.0001_s43_soft_all",
    "deit_small_lr0.0001_s44_soft_all",
]
TOL = 1e-9


def _macro_f1(y, p):
    return float(f1_score(y, p, average="macro", labels=list(range(K)), zero_division=0))


def _qwk(y, p):
    return float(cohen_kappa_score(y, p, labels=list(range(K)), weights="quadratic"))


@pytest.mark.parametrize("tag", ALL_RUNS)
def test_val_metrics_match_result_json(tag, manifest):
    """Argmax decode of stored val logits reproduces the metrics stored in result.json."""
    run = load_run(tag)
    y = manifest.loc[run["val_ids"], "label"].to_numpy()
    p = run["val_logits"].argmax(1)
    got = {
        "macro_f1": _macro_f1(y, p),
        "acc": float((y == p).mean()),
        "mae": float(np.abs(y - p).mean()),
        "within1": float((np.abs(y - p) <= 1).mean()),
        "qwk": _qwk(y, p),
    }
    for key, want in run["val"].items():
        if key in got:
            assert got[key] == pytest.approx(want, abs=1e-6), f"{tag} {key}: {got[key]} vs {want}"


def _coverage_stats(probs, y, q):
    sets = [lac_set(p, q) for p in probs]
    cov = np.mean([lo <= t <= hi for (lo, hi), t in zip(sets, y)])
    size = np.mean([hi - lo + 1 for lo, hi in sets])
    single = np.mean([lo == hi for lo, hi in sets])
    return float(cov), float(size), float(single), sets


@pytest.fixture(scope="module")
def final_coverage():
    df = pd.read_csv(P4_DIR / "FINAL_test_coverage.csv")
    return df.set_index(["system", "target"])


@pytest.mark.parametrize("kind,tags", [("local", LOCAL_RUNS), ("cloud", CLOUD_RUNS)])
@pytest.mark.parametrize("target", ["80%", "90%"])
def test_test_coverage_matches_final(kind, tags, target, cfg, manifest, final_coverage):
    """Frozen temperature + LAC rule on stored TEST logits reproduces FINAL_test_coverage.csv."""
    logits, ids = aligned_logits(tags, "test")
    y = manifest.loc[ids, "label"].to_numpy()
    T = temperature_for(cfg, kind)
    q = threshold_for(cfg, kind, target)
    probs = temperature_scaled_probs(logits, T)
    cov, size, single, sets = _coverage_stats(probs, y, q)

    row = final_coverage.loc[(kind, target)]
    assert cov == pytest.approx(float(row["TEST coverage"]), abs=TOL)
    assert size == pytest.approx(float(row["avg stages"]), abs=TOL)
    assert single == pytest.approx(float(row["single-stage answers"]), abs=TOL)

    # Per-stage coverage columns stored in the same table.
    from cvdl_infer import STAGE_TO_INDEX
    for col, stage in [("coverage 3 vertex", "3 vertex"), ("coverage 5", "5")]:
        k = STAGE_TO_INDEX[stage]
        want = float(row[col])
        got = np.mean([lo <= t <= hi for (lo, hi), t in zip(sets, y) if t == k])
        assert got == pytest.approx(want, abs=TOL), f"{kind} {target} {col}: {got} vs {want}"


@pytest.mark.parametrize("kind,tags,want", [("local", LOCAL_RUNS, 0.488), ("cloud", CLOUD_RUNS, 0.522)])
def test_test_macro_f1_matches_summary(kind, tags, want, cfg, manifest):
    """Ensemble argmax (mean of temperature-scaled softmax) reproduces the stored TEST macro-F1."""
    logits, ids = aligned_logits(tags, "test")
    y = manifest.loc[ids, "label"].to_numpy()
    T = temperature_for(cfg, kind)
    probs = temperature_scaled_probs(logits, T)
    got = round(_macro_f1(y, probs.argmax(1)), 3)
    assert got == pytest.approx(want, abs=5e-4), f"{kind} TEST macro-F1 {got} vs {want}"
