"""Unit tests for span_invariance six-topology parity and tracemalloc memory baseline."""

from __future__ import annotations

from pathlib import Path
import unittest

from stay_cable_flux.gust_cable_fence.contracts import FencePolicy
from stay_cable_flux.span_invariance.service import (
    SpanInvarianceProbe,
    generate_synthetic_span_frames,
)
from stay_cable_flux.strand_sensor_in.contracts import WindowPolicy
from stay_cable_flux.strand_sensor_in.service import load_span_payload
from stay_cable_flux.tension_grad_acc.contracts import OptimizerConfig


class TestSpanInvariance(unittest.TestCase):
    def test_six_topology_exact_parity(self) -> None:
        cutoff = 1733745600000
        frames = generate_synthetic_span_frames(count=24, window_cutoff_ms=cutoff, calibration_gen=1, seed=9807)
        probe = SpanInvarianceProbe(
            window_policy=WindowPolicy(window_cutoff_ms=cutoff),
            fence_policy=FencePolicy(expected_calibration_gen=1),
            optimizer_config=OptimizerConfig(base_lr=0.08, max_grad_norm=1.2),
        )
        report = probe.run_six_topology_parity(frames, micro_batch_size=3, shuffle_seed=19)

        self.assertTrue(report.parity_passed)
        self.assertTrue(report.all_digests_match)
        self.assertTrue(report.all_counts_match)
        self.assertTrue(report.all_grad_ticks_match)
        self.assertLessEqual(report.max_weight_abs_diff, 1e-12)
        self.assertLessEqual(report.max_tension_abs_diff, 1e-12)
        self.assertEqual(len(report.outcomes), 6)

    def test_sample_span_files_pass_six_topology_parity(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cutoff_n, _, north = load_span_payload(root / "sample_data" / "north_pylon_span.json")
        cutoff_s, _, south = load_span_payload(root / "sample_data" / "south_pylon_span.json")
        cutoff = min(cutoff_n, cutoff_s)
        probe = SpanInvarianceProbe(window_policy=WindowPolicy(window_cutoff_ms=cutoff))
        report = probe.run_six_topology_parity(north + south, micro_batch_size=2)
        self.assertTrue(report.parity_passed)
        self.assertGreater(report.outcomes[0].active_count, 0)

    def test_different_micro_batch_sizes_match_exactly(self) -> None:
        cutoff = 1733745600000
        frames = generate_synthetic_span_frames(count=19, window_cutoff_ms=cutoff, calibration_gen=1, seed=55)
        probe = SpanInvarianceProbe(window_policy=WindowPolicy(window_cutoff_ms=cutoff))
        r2 = probe.run_six_topology_parity(frames, micro_batch_size=2, shuffle_seed=1)
        r5 = probe.run_six_topology_parity(frames, micro_batch_size=5, shuffle_seed=2)
        self.assertTrue(r2.parity_passed)
        self.assertTrue(r5.parity_passed)
        self.assertEqual(r2.outcomes[0].state_digest, r5.outcomes[0].state_digest)
        self.assertEqual(r2.outcomes[0].applied_grad_ticks, r5.outcomes[0].applied_grad_ticks)

    def test_tracemalloc_memory_probe_within_linear_bound(self) -> None:
        cutoff = 1733745600000
        probe = SpanInvarianceProbe(window_policy=WindowPolicy(window_cutoff_ms=cutoff))
        mem = probe.run_memory_probe(small_count=100, large_count=500, chunk_size=25)
        self.assertTrue(mem.within_linear_bound)
        self.assertEqual(mem.final_active_count, 500)
        self.assertGreater(mem.small_peak_kb, 0.0)
        self.assertGreater(mem.large_peak_kb, 0.0)

    def test_empty_dataset_parity_handles_zero_frames_safely(self) -> None:
        probe = SpanInvarianceProbe(window_policy=WindowPolicy(window_cutoff_ms=1000))
        report = probe.run_six_topology_parity([], micro_batch_size=2)
        self.assertTrue(report.parity_passed)
        self.assertEqual(report.outcomes[0].active_count, 0)

    def test_invalid_memory_probe_arguments_raise_value_error(self) -> None:
        probe = SpanInvarianceProbe(window_policy=WindowPolicy(window_cutoff_ms=1000))
        with self.assertRaises(ValueError):
            probe.run_memory_probe(small_count=200, large_count=100)


if __name__ == "__main__":
    unittest.main()
