"""Contracts for vortex-induced vibration outlier attenuation and calibration fencing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class FencePolicy:
    """Thresholds for vortex-induced vibration attenuation, quarantine, and generation fence."""

    expected_calibration_gen: int = 1
    viv_attenuate_mm: float = 12.0
    viv_quarantine_mm: float = 30.0
    flux_z_quarantine: float = 4.5
    confidence_temperature: float = 1.0
    min_attenuation_factor: float = 0.15

    def validate(self) -> None:
        if self.expected_calibration_gen < 1:
            raise ValueError("expected_calibration_gen must be >= 1")
        if self.viv_attenuate_mm < 0.0 or self.viv_quarantine_mm <= self.viv_attenuate_mm:
            raise ValueError("viv_quarantine_mm must exceed viv_attenuate_mm >= 0")
        if self.flux_z_quarantine <= 0.0 or self.confidence_temperature <= 0.0:
            raise ValueError("flux_z_quarantine and confidence_temperature must be positive")
        if not (0.0 < self.min_attenuation_factor <= 1.0):
            raise ValueError("min_attenuation_factor must be in (0, 1]")


@dataclass(frozen=True)
class LogNormalizerState:
    """Associative max-shifted exponential sum state for distributed weight normalization."""

    count: int = 0
    max_logit: float | None = None
    scaled_exp_sum: float = 0.0


@dataclass(frozen=True)
class CableFenceDecision:
    """Per-cable fencing outcome with attenuation factor and normalized confidence weight."""

    pylon_id: str
    cable_id: str
    frame_ts_ms: int
    seq_no: int
    calibration_gen: int
    status: str
    reason: str
    attenuation_factor: float
    effective_logit: float | None
    normalized_weight: float

    def canonical_key(self) -> Tuple[str, str, int, int]:
        return (self.pylon_id, self.cable_id, self.frame_ts_ms, self.seq_no)

    def is_eligible(self) -> bool:
        return self.status in {"accepted", "attenuated"} and self.normalized_weight > 0.0


@dataclass(frozen=True)
class FencedBatchReport:
    """Summary of fencing outcomes and normalized weights across a bridge span batch."""

    expected_calibration_gen: int
    decisions: Tuple[CableFenceDecision, ...]
    accepted_count: int
    attenuated_count: int
    quarantined_count: int
    stale_rejected_count: int
    weight_sum: float

    def weights_by_key(self) -> dict[Tuple[str, str, int, int], float]:
        return {dec.canonical_key(): dec.normalized_weight for dec in self.decisions}
