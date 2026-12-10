"""Unit tests for magneto_cal_norm centered moments and gust-safe weighting."""

from __future__ import annotations

import math
import random
import unittest

from stay_cable_flux.magneto_cal_norm.service import (
    MagnetoCalNormalizer,
    accumulate_channel_values,
    merge_moment_accumulators,
    resolve_channel_stats,
    safe_exponential_weights,
)
from stay_cable_flux.strand_sensor_in.contracts import CoilFrame


def _frame(seq_no: int, coil_mv: float, temp_c: float = 20.0, viv: float = 4.0, logit: float = 1.0) -> CoilFrame:
    return CoilFrame(
        pylon_id="N-PYLON-01",
        cable_id=f"NC-{seq_no:02d}",
        frame_ts_ms=1000 + seq_no,
        seq_no=seq_no,
        coil_mv=coil_mv,
        steel_temp_c=temp_c,
        humidity_pct=60.0 + seq_no * 0.5,
        age_years=6.0,
        tension_kn=5420.0 - seq_no * 4.0,
        baseline_tension_kn=5460.0,
        viv_rms_mm=viv,
        confidence_logit=logit,
        calibration_gen=1,
    )


class TestMagnetoCalNorm(unittest.TestCase):
    def test_large_offset_moments_and_zero_variance_guard(self) -> None:
        base = 1_000_000_000.0
        deltas = (1.0, 2.0, 3.0, 4.0, 5.0)
        shifted = [base + d for d in deltas]

        acc = accumulate_channel_values(shifted)
        stats = resolve_channel_stats("coil_mv", acc)
        expected_var = sum((d - 3.0) ** 2 for d in deltas) / len(deltas)
        self.assertFalse(stats.degenerate)
        self.assertAlmostEqual(stats.mean, base + 3.0, places=9)
        self.assertAlmostEqual(stats.variance, expected_var, places=11)

        micro_base = 1_000_000.0
        micro_deltas = (0.001, 0.002, 0.003, 0.004, 0.005)
        micro_acc = accumulate_channel_values([micro_base + d for d in micro_deltas])
        micro_stats = resolve_channel_stats("micro_mv", micro_acc)
        self.assertAlmostEqual(micro_stats.variance, 2e-6, places=11)

        const_acc = accumulate_channel_values([4820.5, 4820.5, 4820.5])
        const_stats = resolve_channel_stats("constant_channel", const_acc)
        self.assertTrue(const_stats.degenerate)
        self.assertEqual(const_stats.variance, 0.0)
        normalizer = MagnetoCalNormalizer()
        self.assertEqual(normalizer.standardize_scalar(4820.5, const_stats), 0.0)

    def test_empty_bucket_guard_returns_safe_zero_moments(self) -> None:
        normalizer = MagnetoCalNormalizer()
        moments, features = normalizer.normalize_frames([])
        self.assertTrue(moments.empty_bucket)
        self.assertEqual(moments.active_count, 0)
        self.assertTrue(moments.coil_mv.degenerate)
        self.assertEqual(features, [])

    def test_partition_merge_exact_order_and_split_invariance(self) -> None:
        normalizer = MagnetoCalNormalizer()
        frames = [_frame(i, 4815.0 + i * 1.375, temp_c=17.0 + i * 0.4) for i in range(1, 13)]

        full_moments = normalizer.fit_moments(frames)
        shuffled = list(frames)
        random.Random(31).shuffle(shuffled)
        parts = [
            normalizer.summarize_partition(shuffled[:3]),
            normalizer.summarize_partition(shuffled[3:7]),
            normalizer.summarize_partition(shuffled[7:]),
        ]
        merged_moments = normalizer.finalize_moments(parts)

        self.assertEqual(full_moments.coil_mv.mean, merged_moments.coil_mv.mean)
        self.assertEqual(full_moments.coil_mv.variance, merged_moments.coil_mv.variance)
        self.assertEqual(full_moments.steel_temp_c.std, merged_moments.steel_temp_c.std)
        self.assertEqual(full_moments.tension_loss.variance, merged_moments.tension_loss.variance)

    def test_safe_exponential_weights_extreme_positive_and_negative_logits(self) -> None:
        high_weights = safe_exponential_weights([2500.0, 2501.0, 2499.0])
        self.assertTrue(all(math.isfinite(w) for w in high_weights))
        self.assertAlmostEqual(sum(high_weights), 1.0, places=12)
        self.assertGreater(high_weights[1], high_weights[0])

        low_weights = safe_exponential_weights([-2500.0, -2499.0, -2502.0])
        self.assertTrue(all(math.isfinite(w) for w in low_weights))
        self.assertAlmostEqual(sum(low_weights), 1.0, places=12)

        masked_weights = safe_exponential_weights([10.0, 1000.0, 10.0], active_mask=[True, False, True])
        self.assertEqual(masked_weights[1], 0.0)
        self.assertAlmostEqual(masked_weights[0], 0.5, places=12)
        self.assertAlmostEqual(masked_weights[2], 0.5, places=12)

    def test_thermal_permeability_compensation_shift(self) -> None:
        normalizer = MagnetoCalNormalizer(temp_coeff_mv_per_c=-0.5)
        cold = _frame(1, coil_mv=4800.0, temp_c=10.0)
        warm = _frame(2, coil_mv=4800.0, temp_c=30.0)
        self.assertLess(normalizer.compensated_coil_mv(cold), normalizer.compensated_coil_mv(warm))

    def test_merge_empty_and_non_empty_accumulators(self) -> None:
        a = accumulate_channel_values([10.0, 20.0])
        empty = accumulate_channel_values([])
        b = accumulate_channel_values([30.0])
        merged = merge_moment_accumulators([empty, b, a, empty])
        stats = resolve_channel_stats("test", merged)
        self.assertEqual(stats.count, 3)
        self.assertAlmostEqual(stats.mean, 20.0, places=9)


if __name__ == "__main__":
    unittest.main()
