"""VIV outlier attenuation, quarantine gate, and overflow-safe confidence weighting."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from stay_cable_flux.gust_cable_fence.contracts import (
    CableFenceDecision, FencePolicy, FencedBatchReport, LogNormalizerState,
)
from stay_cable_flux.magneto_cal_norm.contracts import NormalizedStrandFeature
from stay_cable_flux.strand_sensor_in.contracts import CoilFrame


def _safe_exp(delta: float) -> float:
    return 0.0 if delta < -740.0 else math.exp(delta)


def build_log_normalizer(logits: Sequence[float], temperature: float = 1.0) -> LogNormalizerState:
    """Build an overflow/underflow-safe shifted exponential normalizer for one shard."""
    if temperature <= 0.0:
        raise ValueError("temperature must be strictly positive")
    scaled = [val / temperature for val in logits if math.isfinite(val)]
    if not scaled:
        return LogNormalizerState(0, None, 0.0)
    peak = max(scaled)
    return LogNormalizerState(len(scaled), peak, sum(_safe_exp(val - peak) for val in scaled))


def merge_log_normalizers(states: Iterable[LogNormalizerState]) -> LogNormalizerState:
    """Associatively combine shifted log-normalizer states from multiple pylon shards."""
    active = [st for st in states if st.count > 0 and st.max_logit is not None]
    if not active:
        return LogNormalizerState(0, None, 0.0)
    global_max = max(st.max_logit for st in active if st.max_logit is not None)
    total_count = sum(st.count for st in active)
    total_exp = sum(st.scaled_exp_sum * _safe_exp(st.max_logit - global_max) for st in active if st.max_logit is not None)
    return LogNormalizerState(total_count, global_max, total_exp)


def normalize_extreme_confidences(
    effective_logits: Sequence[float | None],
    temperature: float = 1.0,
    global_normalizer: LogNormalizerState | None = None,
) -> list[float]:
    """Normalize extreme positive/negative confidence logits without overflow or underflow."""
    if temperature <= 0.0:
        raise ValueError("temperature must be strictly positive")
    if not effective_logits:
        return []
    finite_logits = [val for val in effective_logits if val is not None and math.isfinite(val)]
    norm = global_normalizer if global_normalizer is not None else build_log_normalizer(finite_logits, temperature)
    if norm.count == 0 or norm.max_logit is None or norm.scaled_exp_sum <= 0.0:
        return [0.0] * len(effective_logits)
    weights: list[float] = []
    for raw in effective_logits:
        if raw is None or not math.isfinite(raw):
            weights.append(0.0)
            continue
        prob = _safe_exp((raw / temperature) - norm.max_logit) / norm.scaled_exp_sum
        weights.append(prob if math.isfinite(prob) else 0.0)
    return weights


class GustCableFence:
    """Enforces stale-generation rejection and VIV outlier attenuation/quarantine."""

    def __init__(self, policy: FencePolicy | None = None) -> None:
        self._policy = policy if policy is not None else FencePolicy()
        self._policy.validate()

    @property
    def policy(self) -> FencePolicy:
        return self._policy

    def with_generation(self, expected_calibration_gen: int) -> "GustCableFence":
        return GustCableFence(
            FencePolicy(
                expected_calibration_gen, self._policy.viv_attenuate_mm, self._policy.viv_quarantine_mm,
                self._policy.flux_z_quarantine, self._policy.confidence_temperature, self._policy.min_attenuation_factor,
            )
        )

    def compute_viv_attenuation(self, viv_rms_mm: float) -> tuple[str, float]:
        if not math.isfinite(viv_rms_mm) or viv_rms_mm < 0.0 or viv_rms_mm >= self._policy.viv_quarantine_mm:
            return "quarantined", 0.0
        if viv_rms_mm <= self._policy.viv_attenuate_mm:
            return "accepted", 1.0
        span = self._policy.viv_quarantine_mm - self._policy.viv_attenuate_mm
        ratio = (viv_rms_mm - self._policy.viv_attenuate_mm) / span
        floor = self._policy.min_attenuation_factor
        return "attenuated", max(floor, min(1.0, 1.0 - ratio * (1.0 - floor)))

    def _screen_feature(self, feature: NormalizedStrandFeature) -> tuple[str, str, float, float | None]:
        if feature.calibration_gen != self._policy.expected_calibration_gen:
            return "stale_rejected", "calibration_generation_mismatch", 0.0, None
        if abs(feature.flux_z) > self._policy.flux_z_quarantine:
            return "quarantined", "flux_z_outlier", 0.0, None
        viv_status, factor = self.compute_viv_attenuation(feature.viv_rms_mm)
        if viv_status == "quarantined":
            return "quarantined", "viv_rms_exceeded", 0.0, None
        if not math.isfinite(feature.confidence_logit):
            return "quarantined", "non_finite_confidence", 0.0, None
        reason = "nominal" if viv_status == "accepted" else "viv_attenuated"
        return viv_status, reason, factor, feature.confidence_logit + math.log(factor)

    def compute_shard_normalizer(self, features: Sequence[NormalizedStrandFeature]) -> LogNormalizerState:
        eligible = [self._screen_feature(feat)[3] for feat in features]
        return build_log_normalizer([v for v in eligible if v is not None], self._policy.confidence_temperature)

    def evaluate_features(
        self,
        features: Sequence[NormalizedStrandFeature],
        global_normalizer: LogNormalizerState | None = None,
    ) -> FencedBatchReport:
        ordered = sorted(features, key=lambda x: (x.pylon_id, x.cable_id, x.frame_ts_ms, x.seq_no))
        screened = [self._screen_feature(feat) for feat in ordered]
        weights = normalize_extreme_confidences(
            [item[3] for item in screened], self._policy.confidence_temperature, global_normalizer
        )
        counts = {"accepted": 0, "attenuated": 0, "quarantined": 0, "stale_rejected": 0}
        decisions: list[CableFenceDecision] = []
        for feat, (status, reason, factor, eff_logit), weight in zip(ordered, screened, weights):
            counts[status] += 1
            decisions.append(
                CableFenceDecision(
                    feat.pylon_id, feat.cable_id, feat.frame_ts_ms, feat.seq_no,
                    feat.calibration_gen, status, reason, factor, eff_logit, weight,
                )
            )
        return FencedBatchReport(
            self._policy.expected_calibration_gen, tuple(decisions),
            counts["accepted"], counts["attenuated"], counts["quarantined"],
            counts["stale_rejected"], sum(d.normalized_weight for d in decisions),
        )

    def screen_raw_frames_for_stale_gen(
        self, frames: Iterable[CoilFrame],
    ) -> tuple[list[CoilFrame], list[CoilFrame]]:
        valid, stale = [], []
        for frame in frames:
            (valid if frame.calibration_gen == self._policy.expected_calibration_gen else stale).append(frame)
        return valid, stale
