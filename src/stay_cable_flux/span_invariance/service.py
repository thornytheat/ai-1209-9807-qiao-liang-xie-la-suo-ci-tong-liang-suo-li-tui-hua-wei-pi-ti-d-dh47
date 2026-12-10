"""Multi-topology batch invariance verifier and tracemalloc linear memory probe."""

from __future__ import annotations

import math
import random
import tracemalloc
from typing import Sequence

from stay_cable_flux.gust_cable_fence.contracts import FencePolicy
from stay_cable_flux.gust_cable_fence.service import GustCableFence, merge_log_normalizers
from stay_cable_flux.magneto_cal_norm.service import MagnetoCalNormalizer
from stay_cable_flux.pylon_shard_sum.service import PylonShardAccumulator, merge_pylon_states
from stay_cable_flux.span_invariance.contracts import (
    MemoryProbeReport, TopologyOutcome, TopologyParityReport,
)
from stay_cable_flux.strand_sensor_in.contracts import CoilFrame, WindowPolicy
from stay_cable_flux.strand_sensor_in.service import (
    StrandSensorIngestor, partition_by_pylon, slice_micro_batches,
)
from stay_cable_flux.tension_grad_acc.contracts import DegradationModelState, OptimizerConfig
from stay_cable_flux.tension_grad_acc.service import TensionGradientAccumulator


def generate_synthetic_span_frames(
    count: int = 24, window_cutoff_ms: int = 1733745600000, calibration_gen: int = 1, seed: int = 9807,
) -> list[CoilFrame]:
    """Generate deterministic multi-pylon stay-cable magneto-elastic sensor frames."""
    rng = random.Random(seed)
    pylons = ("N-PYLON-01", "N-PYLON-02", "S-PYLON-01", "S-PYLON-02")
    frames: list[CoilFrame] = []
    for idx in range(count):
        pylon = pylons[idx % len(pylons)]
        temp_c = 17.5 + 3.2 * math.sin(idx * 0.37) + rng.uniform(-0.2, 0.2)
        humidity = 58.0 + 8.0 * math.cos(idx * 0.29) + rng.uniform(-0.5, 0.5)
        base_kn = 5460.0 + (idx % 4) * 15.0
        loss_pct = 0.008 + 0.0007 * (idx % 7) + 0.0002 * (temp_c - 18.0)
        coil_mv = 4810.0 + 180.0 * loss_pct - 0.35 * (temp_c - 20.0) + rng.uniform(-0.15, 0.15)
        viv_rms = 34.5 if idx % 11 == 10 else 3.5 + (idx % 6) * 2.1
        frames.append(
            CoilFrame(
                pylon, f"{pylon[0]}C-{(idx // len(pylons)) + 1:02d}",
                window_cutoff_ms - (count - idx) * 1000, idx + 1,
                round(coil_mv, 6), round(temp_c, 4), round(humidity, 4),
                round(6.0 + (idx % 5) * 0.6, 3), round(base_kn * (1.0 - loss_pct), 4),
                base_kn, round(viv_rms, 3), round(1.5 + (idx % 5) * 0.35, 4), calibration_gen,
            )
        )
    return frames


class SpanInvarianceProbe:
    """Executes six scheduling topologies and verifies exact numerical invariance."""

    def __init__(
        self,
        window_policy: WindowPolicy,
        fence_policy: FencePolicy | None = None,
        optimizer_config: OptimizerConfig | None = None,
        initial_model: DegradationModelState | None = None,
    ) -> None:
        self._window_policy = window_policy
        self._fence_policy = fence_policy if fence_policy is not None else FencePolicy()
        self._opt_config = optimizer_config if optimizer_config is not None else OptimizerConfig()
        self._initial_model = (
            initial_model
            if initial_model is not None
            else DegradationModelState(calibration_gen=self._fence_policy.expected_calibration_gen)
        )

    def _run_partitioned_schedule(
        self, topology_name: str, shards: Sequence[Sequence[CoilFrame]],
    ) -> TopologyOutcome:
        ingestor = StrandSensorIngestor(self._window_policy)
        normalizer = MagnetoCalNormalizer()
        fence = GustCableFence(self._fence_policy)

        canonical_shards = [ingestor.ingest(shard) for shard in shards]
        global_moments = normalizer.finalize_moments(
            [normalizer.summarize_partition(batch.active_frames) for batch in canonical_shards]
        )
        shard_features = []
        norm_states = []
        for batch in canonical_shards:
            _, feats = normalizer.normalize_frames(batch.active_frames, moments=global_moments)
            shard_features.append((batch.active_frames, feats))
            norm_states.append(fence.compute_shard_normalizer(feats))
        global_log_norm = merge_log_normalizers(norm_states)

        pylon_states = []
        grad_acc = TensionGradientAccumulator(model_state=self._initial_model, config=self._opt_config)
        eligible_total = 0
        for idx, (active_frames, feats) in enumerate(shard_features):
            report = fence.evaluate_features(feats, global_normalizer=global_log_norm)
            eligible_total += report.accepted_count + report.attenuated_count
            shard_pylon = PylonShardAccumulator()
            shard_pylon.accumulate_batch(f"{topology_name}-{idx}", active_frames, report.weights_by_key())
            pylon_states.append(shard_pylon.state)

            worker_grad = TensionGradientAccumulator(model_state=self._initial_model, config=self._opt_config)
            worker_grad.accumulate_fenced_batch(feats, report)
            grad_acc.merge_buffer(worker_grad.buffer)

        summary = PylonShardAccumulator(merge_pylon_states(pylon_states)).summarize()
        step_report = grad_acc.finalize_step()
        return TopologyOutcome(
            topology_name, summary.active_count, eligible_total, summary.state_digest,
            summary.total_tension_kn, summary.weighted_loss_ratio,
            step_report.updated_state.weights, step_report.updated_state.bias, step_report.applied_grad_ticks,
        )

    def run_six_topology_parity(
        self, frames: Sequence[CoilFrame], micro_batch_size: int = 3, shuffle_seed: int = 42,
    ) -> TopologyParityReport:
        """Compare single, micro, full, shuffled, multi-pylon, and padded schedules."""
        ingestor = StrandSensorIngestor(self._window_policy)
        shuffled = list(frames)
        random.Random(shuffle_seed).shuffle(shuffled)
        padded = ingestor.inject_padding_frames(frames, padding_count=4, include_future=True)
        random.Random(shuffle_seed + 1).shuffle(padded)

        schedules: list[tuple[str, Sequence[Sequence[CoilFrame]]]] = [
            ("full", [list(frames)]),
            ("single", slice_micro_batches(frames, 1) or [[]]),
            ("micro", slice_micro_batches(frames, micro_batch_size) or [[]]),
            ("shuffled", slice_micro_batches(shuffled, micro_batch_size) or [[]]),
            ("multi_pylon", list(partition_by_pylon(frames).values()) or [[]]),
            ("padded", slice_micro_batches(padded, micro_batch_size + 1) or [[]]),
        ]
        outcomes = tuple(self._run_partitioned_schedule(name, shards) for name, shards in schedules)
        ref = outcomes[0]
        all_digests = all(o.state_digest == ref.state_digest for o in outcomes)
        all_counts = all(o.active_count == ref.active_count and o.eligible_count == ref.eligible_count for o in outcomes)
        all_grads = all(o.applied_grad_ticks == ref.applied_grad_ticks for o in outcomes)

        max_w_diff = max(
            [0.0]
            + [abs(a - b) for o in outcomes[1:] for a, b in zip(o.final_weights, ref.final_weights)]
            + [abs(o.final_bias - ref.final_bias) for o in outcomes[1:]]
        )
        max_t_diff = max([0.0] + [abs(o.total_tension_kn - ref.total_tension_kn) for o in outcomes[1:]])
        passed = all_digests and all_counts and all_grads and max_w_diff <= 1e-12 and max_t_diff <= 1e-12
        return TopologyParityReport(
            ref.topology_name, all_digests, all_counts, all_grads, max_w_diff, max_t_diff, passed, outcomes
        )

    def run_memory_probe(
        self, small_count: int = 200, large_count: int = 1000, chunk_size: int = 25,
    ) -> MemoryProbeReport:
        """Measure streaming peak heap allocation under tracemalloc across scale factors."""
        if small_count <= 0 or large_count <= small_count:
            raise ValueError("large_count must exceed small_count > 0")

        def _measure(total_items: int) -> tuple[float, int]:
            was_tracing = tracemalloc.is_tracing()
            if not was_tracing:
                tracemalloc.start()
            tracemalloc.reset_peak()
            base_curr, _ = tracemalloc.get_traced_memory()
            acc = PylonShardAccumulator()
            ingestor = StrandSensorIngestor(self._window_policy)
            pylons = ("N-PYLON-01", "N-PYLON-02", "S-PYLON-01", "S-PYLON-02")
            for start in range(0, total_items, chunk_size):
                chunk = [
                    CoilFrame(
                        pylons[i % 4], f"C-{i % 16:02d}",
                        self._window_policy.window_cutoff_ms - 1000 - (i % 500), i + 1,
                        4820.0 + (i % 9) * 0.4, 18.5 + (i % 5) * 0.2, 62.0, 7.0,
                        5400.0 - (i % 10) * 1.5, 5460.0, 4.5, 2.0, self._fence_policy.expected_calibration_gen,
                    )
                    for i in range(start, min(total_items, start + chunk_size))
                ]
                acc.accumulate_batch(f"mem-{start}", ingestor.ingest(chunk).active_frames)
            _, peak_bytes = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()
            return max(1.0, (peak_bytes - base_curr) / 1024.0), acc.state.active_count

        small_kb, _ = _measure(small_count)
        large_kb, final_active = _measure(large_count)
        growth = large_kb / max(small_kb, 1.0)
        bound = max(3.5, (large_count / float(small_count)) * 2.0)
        return MemoryProbeReport(small_count, large_count, small_kb, large_kb, growth, bound, growth <= bound, final_active)
