"""Exact nanonewton integer-scaled commutative accumulator and retraction logic."""

from __future__ import annotations

from fractions import Fraction
import hashlib
import math
from typing import Iterable, Mapping, Sequence

from stay_cable_flux.magneto_cal_norm.contracts import NormalizedStrandFeature
from stay_cable_flux.pylon_shard_sum.contracts import (
    NANONEWTON_SCALE, PylonAccumulatorState, ReducedTensionSummary, ShardContribution,
)
from stay_cable_flux.strand_sensor_in.contracts import CoilFrame


def scale_to_ticks(value: float, scale: int = NANONEWTON_SCALE) -> int:
    """Quantize a finite scalar into exact nanonewton integer ticks."""
    if not math.isfinite(value):
        raise ValueError("non-finite value cannot be scaled into nanonewton ticks")
    return round(Fraction(value) * scale)


def compute_state_digest(state: PylonAccumulatorState) -> str:
    """Compute canonical SHA-256 digest over exact integer accumulator ticks."""
    pylon_part = ",".join(f"{p}:{c}" for p, c in sorted(state.pylon_counts) if c != 0)
    canonical = (
        f"n={state.active_count}|t={state.tension_nn_ticks}|b={state.baseline_nn_ticks}|"
        f"l={state.loss_ratio_ticks}|f={state.flux_mv_ticks}|wl={state.weighted_loss_ticks}|"
        f"ws={state.weight_sum_ticks}|p={pylon_part}"
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _seal(
    active_count: int, tension_nn: int, baseline_nn: int, loss_ratio: int,
    flux_mv: int, weighted_loss: int, weight_sum: int, pylon_counts: tuple[tuple[str, int], ...],
) -> PylonAccumulatorState:
    draft = PylonAccumulatorState(
        active_count, tension_nn, baseline_nn, loss_ratio, flux_mv, weighted_loss, weight_sum, pylon_counts, ""
    )
    return PylonAccumulatorState(
        active_count, tension_nn, baseline_nn, loss_ratio, flux_mv, weighted_loss, weight_sum,
        pylon_counts, compute_state_digest(draft),
    )


def merge_pylon_states(states: Iterable[PylonAccumulatorState]) -> PylonAccumulatorState:
    """Associatively and commutatively reduce multiple pylon accumulator states."""
    ac = tn = bn = lr = fm = wl = ws = 0
    counts: dict[str, int] = {}
    for st in states:
        if st.active_count == 0 and st.tension_nn_ticks == 0 and st.weight_sum_ticks == 0:
            continue
        ac += st.active_count
        tn += st.tension_nn_ticks
        bn += st.baseline_nn_ticks
        lr += st.loss_ratio_ticks
        fm += st.flux_mv_ticks
        wl += st.weighted_loss_ticks
        ws += st.weight_sum_ticks
        for pylon, cnt in st.pylon_counts:
            counts[pylon] = counts.get(pylon, 0) + cnt
    ordered = tuple(sorted((p, c) for p, c in counts.items() if c != 0))
    return _seal(ac, tn, bn, lr, fm, wl, ws, ordered)


def retract_contribution_from_state(
    state: PylonAccumulatorState, contribution: ShardContribution,
) -> PylonAccumulatorState:
    """Subtract an exact previously applied ShardContribution with zero residual drift."""
    if contribution.active_count > state.active_count:
        raise ValueError(f"cannot retract {contribution.active_count} from {state.active_count} active strands")
    merged: dict[str, int] = dict(state.pylon_counts)
    for pylon, cnt in contribution.pylon_counts:
        updated = merged.get(pylon, 0) - cnt
        if updated < 0:
            raise ValueError(f"retraction underflow for pylon {pylon}")
        if updated == 0:
            merged.pop(pylon, None)
        else:
            merged[pylon] = updated
    return _seal(
        state.active_count - contribution.active_count,
        state.tension_nn_ticks - contribution.tension_nn_ticks,
        state.baseline_nn_ticks - contribution.baseline_nn_ticks,
        state.loss_ratio_ticks - contribution.loss_ratio_ticks,
        state.flux_mv_ticks - contribution.flux_mv_ticks,
        state.weighted_loss_ticks - contribution.weighted_loss_ticks,
        state.weight_sum_ticks - contribution.weight_sum_ticks,
        tuple(sorted(merged.items())),
    )


class PylonShardAccumulator:
    """Stateful exact integer-tick accumulator supporting micro-batching and retraction."""

    def __init__(self, initial_state: PylonAccumulatorState | None = None) -> None:
        self._state = self._normalize_state(initial_state)

    @staticmethod
    def _normalize_state(state: PylonAccumulatorState | None) -> PylonAccumulatorState:
        if state is None:
            return _seal(0, 0, 0, 0, 0, 0, 0, ())
        return _seal(
            state.active_count, state.tension_nn_ticks, state.baseline_nn_ticks,
            state.loss_ratio_ticks, state.flux_mv_ticks, state.weighted_loss_ticks,
            state.weight_sum_ticks, state.pylon_counts,
        )

    @property
    def state(self) -> PylonAccumulatorState:
        return self._state

    def compute_contribution(
        self,
        shard_id: str,
        frames: Iterable[CoilFrame],
        weights_by_key: Mapping[tuple[str, str, int, int], float] | None = None,
    ) -> ShardContribution:
        """Convert active unmasked frames into an exact integer-tick ShardContribution."""
        ac = tn = bn = lr = fm = wl = ws = 0
        pylon_map: dict[str, int] = {}
        for frame in frames:
            if frame.masked or frame.maintenance_flag or not frame.has_finite_channels():
                continue
            if frame.baseline_tension_kn <= 0.0:
                continue
            weight = 1.0
            if weights_by_key is not None:
                weight = float(weights_by_key.get(frame.canonical_key(), 0.0))
                if not math.isfinite(weight) or weight < 0.0:
                    weight = 0.0
            loss = frame.tension_loss_ratio()
            ac += 1
            tn += scale_to_ticks(frame.tension_kn)
            bn += scale_to_ticks(frame.baseline_tension_kn)
            lr += scale_to_ticks(loss)
            fm += scale_to_ticks(frame.coil_mv)
            wl += scale_to_ticks(loss * weight)
            ws += scale_to_ticks(weight)
            pylon_map[frame.pylon_id] = pylon_map.get(frame.pylon_id, 0) + 1
        return ShardContribution(shard_id, ac, tn, bn, lr, fm, wl, ws, tuple(sorted(pylon_map.items())))

    def apply_contribution(self, contribution: ShardContribution) -> PylonAccumulatorState:
        contrib_state = _seal(
            contribution.active_count, contribution.tension_nn_ticks, contribution.baseline_nn_ticks,
            contribution.loss_ratio_ticks, contribution.flux_mv_ticks, contribution.weighted_loss_ticks,
            contribution.weight_sum_ticks, contribution.pylon_counts,
        )
        self._state = merge_pylon_states((self._state, contrib_state))
        return self._state

    def accumulate_batch(
        self,
        shard_id: str,
        frames: Iterable[CoilFrame],
        weights_by_key: Mapping[tuple[str, str, int, int], float] | None = None,
    ) -> ShardContribution:
        contribution = self.compute_contribution(shard_id, frames, weights_by_key)
        self.apply_contribution(contribution)
        return contribution

    def accumulate_features(
        self, shard_id: str, frames: Sequence[CoilFrame], features: Sequence[NormalizedStrandFeature],
    ) -> ShardContribution:
        weights_by_key = {(f.pylon_id, f.cable_id, f.frame_ts_ms, f.seq_no): f.gust_weight for f in features}
        return self.accumulate_batch(shard_id, frames, weights_by_key=weights_by_key)

    def retract(self, contribution: ShardContribution) -> PylonAccumulatorState:
        self._state = retract_contribution_from_state(self._state, contribution)
        return self._state

    def reset(self, restored_state: PylonAccumulatorState | None = None) -> PylonAccumulatorState:
        self._state = self._normalize_state(restored_state)
        return self._state

    def summarize(self) -> ReducedTensionSummary:
        st = self._state
        scale = float(NANONEWTON_SCALE)
        total_kn = st.tension_nn_ticks / scale
        if st.active_count <= 0:
            return ReducedTensionSummary(0, 0.0, 0.0, 0.0, 0.0, 0.0, {}, st.state_digest)
        weighted_loss = (st.weighted_loss_ticks / st.weight_sum_ticks) if st.weight_sum_ticks > 0 else 0.0
        return ReducedTensionSummary(
            st.active_count, total_kn, total_kn / st.active_count,
            (st.loss_ratio_ticks / scale) / st.active_count, weighted_loss,
            (st.flux_mv_ticks / scale) / st.active_count, dict(st.pylon_counts), st.state_digest,
        )
