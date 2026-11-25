"""Unit tests for the derived answers and the fusion functions.

These check the ported logic on small, hand-verifiable inputs: the LAC range selection, the
coarse group and crown mappings, the gauge position, the visibility blinding rules and the
weighted fusion. They complement the parity tests, which prove the per-photo range maths on
the real stored outputs.
"""
from __future__ import annotations

import numpy as np
import pytest

from cvdl_infer import (
    STAGE_TO_INDEX,
    blind,
    derive_answers,
    fuse_visibility,
    gauge_index,
    lac_set,
)


def _onehotish(peak, mass=0.6, k=8):
    p = np.full(k, (1 - mass) / (k - 1))
    p[peak] = mass
    return p


def test_lac_set_keeps_stages_above_bar():
    # 1 - q = 0.162; indices 5 (0.55) and 6 (0.25) clear the bar, so the range is 5..6.
    p = np.array([0.0, 0.0, 0.0, 0.0, 0.10, 0.55, 0.25, 0.10])
    assert lac_set(p, q=0.838) == (5, 6)


def test_lac_set_fills_gaps_to_a_range():
    # Non-adjacent winners (idx 3 and 5 clear the 1 - q = 0.2 bar) fill to a contiguous 3..5
    # span; idx 4 (0.10) and the tails stay below the bar.
    p = np.array([0.0, 0.0, 0.0, 0.40, 0.10, 0.40, 0.05, 0.05])
    assert lac_set(p, q=0.80) == (3, 5)


def test_lac_set_falls_back_to_argmax_when_none_clear_bar():
    # Flat distribution, strict bar: nothing clears 1 - q, so keep the single best stage.
    p = np.full(8, 0.125)
    p[4] += 1e-6
    assert lac_set(p, q=0.05) == (4, 4)


def test_group_and_crown_mapping():
    assert derive_answers(_onehotish(0), q=0.8)["group"] == "mild"       # stage 1
    assert derive_answers(_onehotish(1), q=0.8)["group"] == "mild"       # stage 2
    assert derive_answers(_onehotish(2), q=0.8)["group"] == "moderate"   # stage 3
    assert derive_answers(_onehotish(3), q=0.8)["group"] == "moderate"   # 3 vertex
    assert derive_answers(_onehotish(4), q=0.8)["group"] == "moderate"   # stage 4
    assert derive_answers(_onehotish(5), q=0.8)["group"] == "advanced"   # stage 5
    assert derive_answers(_onehotish(7), q=0.8)["group"] == "advanced"   # stage 7

    # Crown involvement starts at 3 vertex.
    assert derive_answers(_onehotish(2), q=0.8)["crown_involved"] is False  # stage 3
    assert derive_answers(_onehotish(3), q=0.8)["crown_involved"] is True   # 3 vertex
    assert derive_answers(_onehotish(6), q=0.8)["crown_involved"] is True   # stage 6


def test_derive_answers_shape_and_labels():
    d = derive_answers(_onehotish(6, mass=0.7), q=0.838)
    assert d["most_likely_stage"] == "6"
    assert d["confidence"] == pytest.approx(0.7)
    assert d["range_index"][0] <= 6 <= d["range_index"][1]
    assert d["range_label"] in {"6", "5-6", "6-7", "5-7"}


def test_gauge_index_leans_toward_heavier_neighbour():
    # Mass split between stage 6 (idx 6) and stage 7 (idx 7), leaning 7.
    p = np.zeros(8)
    p[6], p[7] = 0.4, 0.6
    g = gauge_index(p)
    assert 6.0 < g < 7.0
    assert g == pytest.approx(6.6)


def test_blind_front_merges_three_and_three_vertex():
    i3, i3v = STAGE_TO_INDEX["3"], STAGE_TO_INDEX["3 vertex"]
    p = np.array([0.05, 0.05, 0.40, 0.10, 0.10, 0.10, 0.10, 0.10])
    out = blind(p, "FRONT")
    assert out[i3] == pytest.approx(out[i3v])            # the crown distinction is removed
    assert out.sum() == pytest.approx(1.0)


def test_blind_back_merges_early_stages():
    out = blind(np.array([0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05]), "BACK")
    early = [STAGE_TO_INDEX[s] for s in ("1", "2", "3")]
    assert out[early[0]] == pytest.approx(out[early[1]]) == pytest.approx(out[early[2]])
    assert out.sum() == pytest.approx(1.0)


def test_blind_top_is_unchanged_except_normalisation():
    # TOP sees the crown and the hairline, so no stages are merged.
    p = _onehotish(5, mass=0.5)
    out = blind(p, "TOP")
    assert np.allclose(out, p / p.sum())


def test_fuse_visibility_agrees_with_confident_photos():
    weights = {v: 1.0 for v in ("FRONT", "TOP", "LEFT", "RIGHT", "BACK")}
    # Two TOP photos (no blinding) both confident on stage 6 -> fused argmax is stage 6.
    photos = [_onehotish(6, mass=0.7), _onehotish(6, mass=0.6)]
    fused = fuse_visibility(photos, ["TOP", "TOP"], weights)
    assert int(fused.argmax()) == 6
    assert fused.sum() == pytest.approx(1.0)


def test_fuse_visibility_weights_the_more_reliable_view():
    # RIGHT (weight 1.081) says stage 5; BACK (weight 0.901) says stage 7. The heavier,
    # unblinded-for-this-pair view should pull the fused answer toward 5.
    weights = {"RIGHT": 1.081, "FRONT": 1.051, "LEFT": 0.997, "TOP": 0.969, "BACK": 0.901}
    photos = [_onehotish(5, mass=0.75), _onehotish(7, mass=0.6)]
    fused = fuse_visibility(photos, ["RIGHT", "BACK"], weights)
    assert int(fused.argmax()) == 5
