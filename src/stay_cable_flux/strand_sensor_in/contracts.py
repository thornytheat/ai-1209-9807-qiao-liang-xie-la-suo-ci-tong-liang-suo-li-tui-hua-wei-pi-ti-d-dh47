"""Data contracts for stay-cable magneto-elastic sensor ingestion."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Tuple

SENTINEL_COIL_FLOOR_MV = -9000.0
DEFAULT_MIN_TEMP_C = -60.0
DEFAULT_MAX_TEMP_C = 110.0


@dataclass(frozen=True)
class CoilFrame:
    """Single magneto-elastic sensor reading from one stay cable."""

    pylon_id: str
    cable_id: str
    frame_ts_ms: int
    seq_no: int
    coil_mv: float
    steel_temp_c: float
    humidity_pct: float
    age_years: float
    tension_kn: float
    baseline_tension_kn: float
    viv_rms_mm: float
    confidence_logit: float
    calibration_gen: int
    masked: bool = False
    maintenance_flag: bool = False

    def canonical_key(self) -> Tuple[str, str, int, int]:
        return (self.pylon_id, self.cable_id, self.frame_ts_ms, self.seq_no)

    def has_finite_channels(self) -> bool:
        return all(
            math.isfinite(val)
            for val in (
                self.coil_mv, self.steel_temp_c, self.humidity_pct, self.age_years,
                self.tension_kn, self.baseline_tension_kn, self.viv_rms_mm, self.confidence_logit,
            )
        )

    def tension_loss_ratio(self) -> float:
        if self.baseline_tension_kn <= 0.0:
            return 0.0
        return (self.baseline_tension_kn - self.tension_kn) / self.baseline_tension_kn

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class WindowPolicy:
    """Causal monitoring window and sentinel isolation policy."""

    window_cutoff_ms: int
    window_lookback_ms: int | None = None
    sentinel_coil_floor_mv: float = SENTINEL_COIL_FLOOR_MV
    min_steel_temp_c: float = DEFAULT_MIN_TEMP_C
    max_steel_temp_c: float = DEFAULT_MAX_TEMP_C
    strict_reject_future: bool = False

    def validate(self) -> None:
        if self.window_cutoff_ms < 0:
            raise ValueError("window_cutoff_ms must be non-negative")
        if self.window_lookback_ms is not None and self.window_lookback_ms < 0:
            raise ValueError("window_lookback_ms must be non-negative")
        if self.min_steel_temp_c >= self.max_steel_temp_c:
            raise ValueError("min_steel_temp_c must be lower than max_steel_temp_c")


@dataclass(frozen=True)
class IngestionAudit:
    """Summary counts of accepted, isolated, and causally rejected frames."""

    raw_count: int
    active_count: int
    future_rejected_count: int
    expired_rejected_count: int
    masked_isolated_count: int
    maintenance_isolated_count: int
    sentinel_isolated_count: int
    duplicate_dropped_count: int


@dataclass(frozen=True)
class CanonicalBatch:
    """Canonically sorted active frames with causal audit and content digest."""

    window_cutoff_ms: int
    active_frames: Tuple[CoilFrame, ...]
    isolated_frames: Tuple[CoilFrame, ...]
    future_frames: Tuple[CoilFrame, ...]
    audit: IngestionAudit
    canonical_digest: str
