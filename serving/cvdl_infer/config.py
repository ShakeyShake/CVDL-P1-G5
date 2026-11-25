"""Frozen inference configuration and class taxonomy.

Every constant here is read from ``final_inference.json`` (produced by notebook 11,
``Phase 3 - improvements``) or ported verbatim from ``cvdl_lib.py``. Nothing in this
package re-tunes temperatures, thresholds, fusion weights or preprocessing. The source
of truth is the committed ``final_inference.json``; this module only loads and exposes it.
"""
from __future__ import annotations

import json
from pathlib import Path

# Fixed class order (handover section 2). DO NOT TOUCH: the trained models emit logits in
# exactly this order; reordering or renaming (e.g. "3V" for "3 vertex") silently corrupts
# every prediction, range and derived answer.
STAGES = ("1", "2", "3", "3 vertex", "4", "5", "6", "7")
STAGE_TO_INDEX = {s: i for i, s in enumerate(STAGES)}
K = len(STAGES)

# View order as used throughout the final-model work (cvdl_lib.VIEWS).
VIEWS = ("FRONT", "TOP", "LEFT", "RIGHT", "BACK")

# Coarse groupings used for the most reliable answers (build prompt C / handover 6.3).
# Indices, not labels, so the mapping is unaffected by display formatting.
GROUP_OF_INDEX = {
    0: "mild", 1: "mild",                         # stages 1, 2
    2: "moderate", 3: "moderate", 4: "moderate",  # stages 3, 3 vertex, 4
    5: "advanced", 6: "advanced", 7: "advanced",  # stages 5, 6, 7
}

# "Crown involved" means the crown/vertex is affected: 3 vertex and every stage above it.
CROWN_MIN_INDEX = STAGE_TO_INDEX["3 vertex"]  # == 3

# Coverage targets the final-model work calibrated and stored. 80% is the agreed default
# (narrower ranges); 90% is the wider, safer alternative. Both are always available.
DEFAULT_TARGET = "80%"
TARGETS = ("80%", "90%")


def _default_config_path() -> Path:
    """Locate the frozen final_inference.json.

    Prefers the copy bundled into serving/ (so the service is self-contained), then falls back
    to the final_model location when running inside the full research repo.
    """
    here = Path(__file__).resolve()
    # Bundled copy at the serving/ root (serving/cvdl_infer/config.py -> serving/).
    bundled = here.parents[1] / "final_inference.json"
    if bundled.exists():
        return bundled
    for base in here.parents:
        candidate = base / "final_model" / "Phase 3 - improvements" / "outputs" / "final_inference.json"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "final_inference.json not found. Pass an explicit path to load_config()."
    )


def load_config(path: str | Path | None = None) -> dict:
    """Load the frozen inference config.

    Returns the parsed ``final_inference.json`` with the stage order verified against this
    module's ``STAGES`` so a mismatched config fails loudly rather than mispredicting.
    """
    path = Path(path) if path is not None else _default_config_path()
    cfg = json.loads(Path(path).read_text())
    if tuple(cfg["stage_order"]) != STAGES:
        # DO NOT TOUCH: a divergent order here means the config and the code disagree about
        # what each logit index means. Refuse rather than silently relabel.
        raise ValueError(
            f"stage_order in {path} {cfg['stage_order']} does not match code STAGES {list(STAGES)}"
        )
    return cfg


def threshold_for(cfg: dict, kind: str, target: str) -> float:
    """Frozen LAC threshold q for a model set ('local'|'cloud') and target ('80%'|'90%')."""
    return float(cfg[kind][f"threshold_{target}"])


def temperature_for(cfg: dict, kind: str) -> float:
    """Frozen temperature T for a model set ('local'|'cloud')."""
    return float(cfg[kind]["temperature"])
