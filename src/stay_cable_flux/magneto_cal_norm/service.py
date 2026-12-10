"""Shifted exact centered-moment normalization and overflow-safe gust weighting."""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Iterable, Sequence

from stay_cable_flux.magneto_cal_norm.contracts import (
    MOMENT_SCALE, ZERO_VARIANCE_FLOOR, CalibrationMoments,
    ChannelStats, MomentAccumulator, NormalizedStrandFeature,
)
from stay_cable_flux.strand_sensor_in.contracts import CoilFrame

TEMP_COEFF_MV_PER_C = -0.35
AGE_NORM_YEARS = 20.0


def quantize_scalar(value: float, scale: int = MOMENT_SCALE) -> int:
    """Convert finite floating-point measurement to fixed-point integer ticks exactly."""
    if not math.isfinite(value):
        raise ValueError("cannot quantize non-finite measurement")
    return round(Fraction(value) * scale)


def accumulate_channel_values(values: Iterable[float]) -> MomentAccumulator:
    """Accumulate exact integer-scaled moments immune to large-offset cancellation."""
    count = sum_scaled = sum_sq_scaled = 0
    min_scaled: int | None = None
    max_scaled: int | None = None
    for raw in values:
        tick = quantize_scalar(raw)
        count += 1
        sum_scaled += tick
        sum_sq_scaled += tick * tick
        min_scaled = tick if min_scaled is None or tick < min_scaled else min_scaled
        max_scaled = tick if max_scaled is None or tick > max_scaled else max_scaled
    return MomentAccumulator(count, sum_scaled, sum_sq_scaled, min_scaled, max_scaled)


def merge_moment_accumulators(accumulators: Iterable[MomentAccumulator]) -> MomentAccumulator:
    """Commutatively and associatively combine partial channel moment accumulators."""
    count = sum_scaled = sum_sq_scaled = 0
    min_scaled: int | None = None
    max_scaled: int | None = None
    for acc in accumulators:
        if acc.count <= 0:
            continue
        count += acc.count
        sum_scaled += acc.sum_scaled
        sum_sq_scaled += acc.sum_sq_scaled
        if acc.min_scaled is not None and (min_scaled is None or acc.min_scaled < min_scaled):
            min_scaled = acc.min_scaled
        if acc.max_scaled is not None and (max_scaled is None or acc.max_scaled > max_scaled):
            max_scaled = acc.max_scaled
    return MomentAccumulator(count, sum_scaled, sum_sq_scaled, min_scaled, max_scaled)


def resolve_channel_stats(channel_name: str, acc: MomentAccumulator) -> ChannelStats:
    """Resolve shifted exact integer sums into mean, variance, and std safely."""
    if acc.count <= 0:
        return ChannelStats(channel_name, 0, 0.0, 0.0, 0.0, True)

    n = acc.count
    anchor = acc.min_scaled if acc.min_scaled is not None else 0
    mean = (anchor + (acc.sum_scaled - n * anchor) / n) / MOMENT_SCALE
    exact_num = n * acc.sum_sq_scaled - (acc.sum_scaled * acc.sum_scaled)
    if exact_num <= 0:
        return ChannelStats(channel_name, n, mean, 0.0, 0.0, True)

    variance = exact_num / ((n * n) * (MOMENT_SCALE * MOMENT_SCALE))
    if variance <= ZERO_VARIANCE_FLOOR:
        return ChannelStats(channel_name, n, mean, 0.0, 0.0, True)
    return ChannelStats(channel_name, n, mean, variance, math.sqrt(variance), False)


def safe_exponential_weights(
    logits: Sequence[float],
    active_mask: Sequence[bool] | None = None,
    temperature: float = 1.0,
) -> list[float]:
    """Compute max-shifted normalized exponential weights without overflow or underflow."""
    if temperature <= 0.0:
        raise ValueError("temperature must be strictly positive")
    if not logits:
        return []
    mask = [True] * len(logits) if active_mask is None else list(active_mask)
    if len(mask) != len(logits):
        raise ValueError("active_mask length must match logits length")

    scaled_active = [
        (idx, logit / temperature)
        for idx, (logit, enabled) in enumerate(zip(logits, mask))
        if enabled and math.isfinite(logit)
    ]
    if not scaled_active:
        return [0.0] * len(logits)

    max_val = max(val for _, val in scaled_active)
    exp_terms = [(idx, 0.0 if (val - max_val) < -740.0 else math.exp(val - max_val)) for idx, val in scaled_active]
    total = sum(term for _, term in exp_terms)
    weights = [0.0] * len(logits)
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(scaled_active)
        for idx, _ in scaled_active:
            weights[idx] = uniform
        return weights
    for idx, term in exp_terms:
        weights[idx] = term / total
    return weights


class MagnetoCalNormalizer:
    """Computes temperature-compensated permeability baselines and normalized features."""

    def __init__(self, temp_coeff_mv_per_c: float = TEMP_COEFF_MV_PER_C) -> None:
        self._temp_coeff = temp_coeff_mv_per_c

    def compensated_coil_mv(self, frame: CoilFrame) -> float:
        return frame.coil_mv - self._temp_coeff * (frame.steel_temp_c - 20.0)

    def summarize_partition(self, frames: Iterable[CoilFrame]) -> dict[str, MomentAccumulator]:
        active = [f for f in frames if not f.masked and not f.maintenance_flag]
        return {
            "coil_mv": accumulate_channel_values(self.compensated_coil_mv(f) for f in active),
            "steel_temp_c": accumulate_channel_values(f.steel_temp_c for f in active),
            "humidity_pct": accumulate_channel_values(f.humidity_pct for f in active),
            "tension_loss": accumulate_channel_values(f.tension_loss_ratio() for f in active),
        }

    def finalize_moments(self, partitions: Sequence[dict[str, MomentAccumulator]]) -> CalibrationMoments:
        if not partitions:
            empty = MomentAccumulator()
            return CalibrationMoments(
                resolve_channel_stats("coil_mv", empty), resolve_channel_stats("steel_temp_c", empty),
                resolve_channel_stats("humidity_pct", empty), resolve_channel_stats("tension_loss", empty),
                0, True,
            )
        merged_coil = merge_moment_accumulators(p["coil_mv"] for p in partitions)
        merged_temp = merge_moment_accumulators(p["steel_temp_c"] for p in partitions)
        merged_hum = merge_moment_accumulators(p["humidity_pct"] for p in partitions)
        merged_loss = merge_moment_accumulators(p["tension_loss"] for p in partitions)
        return CalibrationMoments(
            resolve_channel_stats("coil_mv", merged_coil), resolve_channel_stats("steel_temp_c", merged_temp),
            resolve_channel_stats("humidity_pct", merged_hum), resolve_channel_stats("tension_loss", merged_loss),
            merged_coil.count, merged_coil.count == 0,
        )

    def fit_moments(self, frames: Iterable[CoilFrame]) -> CalibrationMoments:
        return self.finalize_moments([self.summarize_partition(frames)])

    def standardize_scalar(self, value: float, stats: ChannelStats) -> float:
        if stats.degenerate or stats.std <= 0.0:
            return 0.0
        return (value - stats.mean) / stats.std

    def normalize_frames(
        self,
        frames: Sequence[CoilFrame],
        moments: CalibrationMoments | None = None,
        gust_temperature: float = 1.0,
    ) -> tuple[CalibrationMoments, list[NormalizedStrandFeature]]:
        active = sorted(
            [f for f in frames if not f.masked and not f.maintenance_flag],
            key=lambda item: item.canonical_key(),
        )
        resolved = moments if moments is not None else self.fit_moments(active)
        if not active or resolved.empty_bucket:
            return resolved, []
        gust_logits = [f.confidence_logit - 0.05 * max(0.0, f.viv_rms_mm - 10.0) for f in active]
        weights = safe_exponential_weights(gust_logits, temperature=gust_temperature)
        features = [
            NormalizedStrandFeature(
                f.pylon_id, f.cable_id, f.frame_ts_ms, f.seq_no, f.calibration_gen,
                self.standardize_scalar(self.compensated_coil_mv(f), resolved.coil_mv),
                self.standardize_scalar(f.steel_temp_c, resolved.steel_temp_c),
                self.standardize_scalar(f.humidity_pct, resolved.humidity_pct),
                f.age_years / AGE_NORM_YEARS, f.tension_loss_ratio(), w, f.viv_rms_mm, f.confidence_logit,
            )
            for f, w in zip(active, weights)
        ]
        return resolved, features
