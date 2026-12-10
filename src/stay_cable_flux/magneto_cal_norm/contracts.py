"""Contracts for centered-moment sensor normalization and gust-safe weighting."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Tuple

MOMENT_SCALE = 1_000_000_000
ZERO_VARIANCE_FLOOR = 1e-12


@dataclass(frozen=True)
class MomentAccumulator:
    """Exact integer-scaled additive moment accumulator for one scalar channel."""

    count: int = 0
    sum_scaled: int = 0
    sum_sq_scaled: int = 0
    min_scaled: int | None = None
    max_scaled: int | None = None

    def is_empty(self) -> bool:
        return self.count == 0

    def to_dict(self) -> dict[str, int | None]:
        return asdict(self)


@dataclass(frozen=True)
class ChannelStats:
    """Resolved channel mean, variance, standard deviation, and degeneracy flag."""

    channel_name: str
    count: int
    mean: float
    variance: float
    std: float
    degenerate: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationMoments:
    """Multi-channel calibration baseline moments across bridge stay cables."""

    coil_mv: ChannelStats
    steel_temp_c: ChannelStats
    humidity_pct: ChannelStats
    tension_loss: ChannelStats
    active_count: int
    empty_bucket: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "coil_mv": self.coil_mv.to_dict(), "steel_temp_c": self.steel_temp_c.to_dict(),
            "humidity_pct": self.humidity_pct.to_dict(), "tension_loss": self.tension_loss.to_dict(),
            "active_count": self.active_count, "empty_bucket": self.empty_bucket,
        }


@dataclass(frozen=True)
class NormalizedStrandFeature:
    """Normalized feature vector and target loss for one active stay cable."""

    pylon_id: str
    cable_id: str
    frame_ts_ms: int
    seq_no: int
    calibration_gen: int
    flux_z: float
    temp_z: float
    humidity_z: float
    age_factor: float
    target_loss_ratio: float
    gust_weight: float
    viv_rms_mm: float
    confidence_logit: float

    def feature_vector(self) -> Tuple[float, float, float, float]:
        return (self.flux_z, self.temp_z, self.humidity_z, self.age_factor)
