"""cvdl_infer: the exact-ported inference core for the Norwood stage web app.

Pure-numpy post-processing (temperature scaling, LAC range rule, derived answers and
multi-photo fusion) lives here and has no torch dependency, so it can be unit-tested against
the stored run outputs without any model weights. Model loading (timm/torch) lives in
``models.py`` and is imported lazily by the service, not by this package's tests.
"""
from .config import (
    DEFAULT_TARGET,
    GROUP_OF_INDEX,
    K,
    STAGE_TO_INDEX,
    STAGES,
    TARGETS,
    VIEWS,
    load_config,
    temperature_for,
    threshold_for,
)
from .fusion import blind, fuse_visibility
from .postprocess import (
    decode,
    derive_answers,
    gauge_index,
    lac_set,
    softmax,
    temperature_scaled_probs,
)

__all__ = [
    "STAGES", "STAGE_TO_INDEX", "K", "VIEWS", "GROUP_OF_INDEX",
    "DEFAULT_TARGET", "TARGETS",
    "load_config", "threshold_for", "temperature_for",
    "softmax", "temperature_scaled_probs", "lac_set", "derive_answers",
    "gauge_index", "decode",
    "blind", "fuse_visibility",
]
