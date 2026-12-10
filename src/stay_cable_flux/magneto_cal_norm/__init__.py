"""Temperature-compensated centered moment normalization and extreme gust weighting."""

from stay_cable_flux.magneto_cal_norm.contracts import (
    MOMENT_SCALE, CalibrationMoments, ChannelStats, MomentAccumulator, NormalizedStrandFeature,
)
from stay_cable_flux.magneto_cal_norm.service import (
    MagnetoCalNormalizer, merge_moment_accumulators, safe_exponential_weights,
)

__all__ = [
    "MOMENT_SCALE", "CalibrationMoments", "ChannelStats", "MagnetoCalNormalizer",
    "MomentAccumulator", "NormalizedStrandFeature",
    "merge_moment_accumulators", "safe_exponential_weights",
]
