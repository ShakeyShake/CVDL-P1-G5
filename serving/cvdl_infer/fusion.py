"""Multi-photo fusion by the 'visibility rules' method.

Ported verbatim from ``10_multi_photo_fusion.ipynb`` (the ``blind`` and ``fuse`` functions,
"visibility rules" branch). The per-view weights come from the frozen config
(``multi_photo_fusion.view_weights`` in final_inference.json), which were derived in that
notebook as each view's validation accuracy normalised to its mean. Nothing is re-tuned here.

The notebook combined single-photo probabilities at temperature 1. In production we feed the
same per-photo probabilities the rest of the pipeline uses (temperature-scaled for the chosen
model set); the fusion maths (visibility blinding, weighted log-probability sum, argmax) is
unchanged.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .config import STAGE_TO_INDEX, VIEWS

# Indices whose distinction a given view physically cannot see (findings section 6).
_I3 = STAGE_TO_INDEX["3"]
_I3V = STAGE_TO_INDEX["3 vertex"]
_EARLY = [STAGE_TO_INDEX[s] for s in ("1", "2", "3")]

# Views that see the hairline but not the crown: 3 vs 3 vertex cannot be told apart.
_HAIRLINE_ONLY = ("FRONT", "LEFT", "RIGHT")


def blind(p: np.ndarray, view: str) -> np.ndarray:
    """Remove a view's vote where it physically cannot see the difference, then renormalise.

    Exact port of ``blind`` in notebook 10. FRONT/LEFT/RIGHT cannot see the crown, so the 3 vs
    3 vertex mass is shared equally; BACK cannot see the hairline, so the 1/2/3 mass is shared
    equally.
    """
    p = np.asarray(p, dtype=np.float64).copy()
    if view in _HAIRLINE_ONLY:
        p[[_I3, _I3V]] = p[[_I3, _I3V]].mean()
    if view == "BACK":
        p[_EARLY] = p[_EARLY].mean()
    return p / p.sum()


def fuse_visibility(
    probs_per_photo: Sequence[np.ndarray],
    views: Sequence[str],
    view_weights: dict,
) -> np.ndarray:
    """Fuse several photos of one person into one probability vector.

    Exact port of the "visibility rules" branch of ``fuse`` in notebook 10:
    ``logp = sum_v weight[v] * log(blind(p_v, v) + 1e-12)``; the fused stage is argmax(logp).
    Returns the normalised fused probability vector ``softmax(logp)`` so the caller can read
    off the fused top stage (argmax is identical) and, as an extension for multi-photo input,
    run the LAC range rule on it.
    """
    if len(probs_per_photo) != len(views):
        raise ValueError("probs_per_photo and views must have equal length")
    if len(probs_per_photo) == 0:
        raise ValueError("need at least one photo to fuse")
    for v in views:
        if v not in VIEWS:
            raise ValueError(f"unknown view {v!r}; expected one of {VIEWS}")

    logp = sum(
        float(view_weights[v]) * np.log(blind(p, v) + 1e-12)
        for p, v in zip(probs_per_photo, views)
    )
    logp = np.asarray(logp, dtype=np.float64)
    # Normalise to a probability vector without changing the argmax.
    logp = logp - logp.max()
    e = np.exp(logp)
    return e / e.sum()
