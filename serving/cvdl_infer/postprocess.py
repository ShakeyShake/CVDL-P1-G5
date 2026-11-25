"""Per-photo post-processing: temperature scaling, LAC range rule and derived answers.

All numeric behaviour is ported verbatim from the final-model work:
  - ``softmax`` matches ``cvdl_lib.softmax_np`` (float64, max-subtracted, row-wise).
  - ``temperature_scaled_probs`` matches ``probs_T`` in notebook 11 (mean over models of
    softmax(logits / T)).
  - ``lac_set`` matches ``lac_set`` in notebook 11 (keep every stage with prob >= 1 - q,
    then the range is min..max of the kept indices; if none clear the bar, keep argmax).

Nothing here re-tunes anything; thresholds and temperatures are passed in from the frozen
config (see config.py).
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from .config import (
    CROWN_MIN_INDEX,
    GROUP_OF_INDEX,
    K,
    STAGES,
)


def softmax(z: np.ndarray) -> np.ndarray:
    """Row-wise softmax, numerically identical to cvdl_lib.softmax_np.

    Accepts a 1-D vector (K,) or a 2-D batch (N, K); returns the same shape.
    """
    z = np.asarray(z, dtype=np.float64)
    one_d = z.ndim == 1
    if one_d:
        z = z[None, :]
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    out = e / e.sum(1, keepdims=True)
    return out[0] if one_d else out


def temperature_scaled_probs(logits_per_model: Sequence[np.ndarray], temperature: float) -> np.ndarray:
    """Mean over models of softmax(logits / T). Ports probs_T from notebook 11.

    ``logits_per_model`` is a list of (N, K) arrays, one per model (one entry for the local
    single model, six for the cloud ensemble). Returns (N, K) averaged probabilities.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    stacked = [softmax(np.asarray(z, dtype=np.float64) / temperature) for z in logits_per_model]
    return np.mean(stacked, axis=0)


def lac_set(p: np.ndarray, q: float) -> tuple[int, int]:
    """LAC prediction range for one photo. Ports lac_set from notebook 11.

    Keeps every stage whose probability is at least ``1 - q``; the range is the span from the
    lowest to the highest kept index (gaps filled). If no stage clears the bar, falls back to
    the single most likely stage.
    """
    p = np.asarray(p, dtype=np.float64)
    keep = np.where(p >= 1 - q)[0]
    if len(keep) == 0:
        keep = np.array([int(p.argmax())])
    return int(keep.min()), int(keep.max())


def group_of_index(idx: int) -> str:
    return GROUP_OF_INDEX[int(idx)]


def crown_involved_index(idx: int) -> bool:
    """True when the most likely stage is 3 vertex or above (crown/vertex affected)."""
    return int(idx) >= CROWN_MIN_INDEX


def gauge_index(p: np.ndarray) -> float:
    """Probability-weighted position on the 0..K-1 ordered axis, for the results gauge needle.

    Display-only. It lets the needle sit between two stages (e.g. "between 6 and 7, leaning 7")
    instead of snapping to a tick. It does not change any predicted stage, range or answer.
    """
    p = np.asarray(p, dtype=np.float64)
    return float(np.dot(np.arange(K), p))


def derive_answers(p: np.ndarray, q: float) -> dict:
    """All per-photo derived answers from one probability vector and one frozen threshold q.

    Returns the most likely exact stage and its confidence, the LAC range, the coarse group,
    crown involvement and the gauge position. ``q`` is the frozen threshold for the chosen
    coverage target (see config.threshold_for).
    """
    p = np.asarray(p, dtype=np.float64)
    top = int(p.argmax())
    lo, hi = lac_set(p, q)
    return {
        "probabilities": {STAGES[i]: float(p[i]) for i in range(K)},
        "most_likely_index": top,
        "most_likely_stage": STAGES[top],
        "confidence": float(p[top]),
        "range_index": [lo, hi],
        "range_stage": [STAGES[lo], STAGES[hi]],
        "range_label": STAGES[lo] if lo == hi else f"{STAGES[lo]}-{STAGES[hi]}",
        "range_size": hi - lo + 1,
        "group": group_of_index(top),
        "crown_involved": crown_involved_index(top),
        "gauge_index": gauge_index(p),
    }


def decode(logits: np.ndarray) -> np.ndarray:
    """Argmax decode for the CE head, identical to cvdl_lib.decode for head != 'corn'."""
    return np.asarray(logits).argmax(1)
