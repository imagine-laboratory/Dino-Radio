"""Frozen vision-foundation-model backbones.

No encoder is ever fine-tuned; the only thing that varies between experiments
is which frozen space the patch tokens are read out of.
"""

from odfund.encoders.backbones import (
    MEAN,
    MODEL_ID,
    MODES,
    RADIO_ROOT,
    RADIO_VERSION,
    STD,
    build_feature_cache,
    descriptors,
    extract,
)

__all__ = [
    "MEAN", "MODEL_ID", "MODES", "RADIO_ROOT", "RADIO_VERSION", "STD",
    "build_feature_cache", "descriptors", "extract",
]
