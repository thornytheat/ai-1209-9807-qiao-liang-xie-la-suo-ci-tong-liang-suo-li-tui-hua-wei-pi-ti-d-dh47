"""Unit tests for gust_cable_fence VIV outlier quarantine and extreme weight safety."""

from __future__ import annotations

import math
import unittest

from stay_cable_flux.gust_cable_fence.contracts import FencePolicy
from stay_cable_flux.gust_cable_fence.service import (
    GustCableFence,
    merge_log_normalizers,
    normalize_extreme_confidences,
)
from stay_cable_flux.magneto_cal_norm.contracts import NormalizedStrandFeature
from stay_cable_flux.strand_sensor_in.contracts import CoilFrame


def _feat(
    cable_id: str,
    seq_no: int,
    viv_rms_mm: float = 5.0,
    flux_z: float = 0.5,
    confidence_logit: float = 2.0,
    calibration_gen: int = 2,
) -> NormalizedStrandFeature:
    return NormalizedStrandFeature(
        pylon_id="N-PYLON-01",
        cable_id=cable_id,
        frame_ts_ms=1000 + seq_no,
        seq_no=seq_no,
        calibration_gen=calibration_gen,
        flux_z=flux_z,
        temp_z=0.1,
        humidity_z=-0.2,
        age_factor=0.35,
        target_loss_ratio=0.01,
        gust_weight=0.5,
        viv_rms_mm=viv_rms_mm,
        confidence_logit=confidence_logit,
    )


class TestGustCableFence(unittest.TestCase):
    def test_extreme_confidence_weights_no_overflow_underflow(self) -> None:
        extreme_pos = normalize_extreme_confidences([10_000.0, 10_002.0, 9_999.0, None])
        self.assertTrue(all(math.isfinite(w) for w in extreme_pos))
        self.assertEqual(extreme_pos[3], 0.0)
        self.assertAlmostEqual(sum(extreme_pos), 1.0, places=12)
        self.assertGreater(extreme_pos[1], extreme_pos[0])

        extreme_neg = normalize_extreme_confidences([-10_000.0, -9_998.0, -10_001.0])
        self.assertTrue(all(math.isfinite(w) for w in extreme_neg))
        self.assertAlmostEqual(sum(extreme_neg), 1.0, places=12)
        self.assertGreater(extreme_neg[1], extreme_neg[0])

    def test_viv_outlier_quarantine_and_stale_gen_rejection(self) -> None:
        fence = GustCableFence(
            FencePolicy(
                expected_calibration_gen=2,
                viv_attenuate_mm=10.0,
                viv_quarantine_mm=28.0,
                flux_z_quarantine=4.0,
            )
        )
        feats = [
            _feat("NC-NOM", 1, viv_rms_mm=4.0, calibration_gen=2),
            _feat("NC-GUST", 2, viv_rms_mm=19.0, calibration_gen=2),
            _feat("NC-VIV-OUT", 3, viv_rms_mm=35.0, calibration_gen=2),
            _feat("NC-FLUX-OUT", 4, viv_rms_mm=4.0, flux_z=5.5, calibration_gen=2),
            _feat("NC-STALE", 5, viv_rms_mm=4.0, calibration_gen=1),
        ]
        report = fence.evaluate_features(feats)
        by_id = {d.cable_id: d for d in report.decisions}

        self.assertEqual(by_id["NC-NOM"].status, "accepted")
        self.assertEqual(by_id["NC-GUST"].status, "attenuated")
        self.assertLess(by_id["NC-GUST"].attenuation_factor, 1.0)
        self.assertEqual(by_id["NC-VIV-OUT"].status, "quarantined")
        self.assertEqual(by_id["NC-VIV-OUT"].normalized_weight, 0.0)
        self.assertEqual(by_id["NC-FLUX-OUT"].status, "quarantined")
        self.assertEqual(by_id["NC-STALE"].status, "stale_rejected")
        self.assertEqual(by_id["NC-STALE"].normalized_weight, 0.0)
        self.assertAlmostEqual(report.weight_sum, 1.0, places=12)

    def test_distributed_log_normalizer_merge_matches_global(self) -> None:
        fence = GustCableFence(FencePolicy(expected_calibration_gen=2))
        feats = [
            _feat("NC-1", 1, viv_rms_mm=5.0, confidence_logit=800.0),
            _feat("NC-2", 2, viv_rms_mm=16.0, confidence_logit=802.0),
            _feat("NC-3", 3, viv_rms_mm=6.0, confidence_logit=799.0),
            _feat("NC-4", 4, viv_rms_mm=40.0, confidence_logit=900.0),
        ]
        full_report = fence.evaluate_features(feats)

        n1 = fence.compute_shard_normalizer(feats[:2])
        n2 = fence.compute_shard_normalizer(feats[2:])
        global_norm = merge_log_normalizers([n1, n2])

        r1 = fence.evaluate_features(feats[:2], global_normalizer=global_norm)
        r2 = fence.evaluate_features(feats[2:], global_normalizer=global_norm)

        merged_weights = {**r1.weights_by_key(), **r2.weights_by_key()}
        for key, expected in full_report.weights_by_key().items():
            self.assertAlmostEqual(merged_weights[key], expected, places=12)

    def test_all_quarantined_returns_zero_weights(self) -> None:
        fence = GustCableFence(FencePolicy(expected_calibration_gen=3))
        feats = [
            _feat("NC-1", 1, viv_rms_mm=45.0, calibration_gen=3),
            _feat("NC-2", 2, viv_rms_mm=5.0, calibration_gen=1),
        ]
        report = fence.evaluate_features(feats)
        self.assertEqual(report.weight_sum, 0.0)
        self.assertEqual(report.accepted_count, 0)

    def test_screen_raw_frames_for_stale_gen(self) -> None:
        fence = GustCableFence(FencePolicy(expected_calibration_gen=4))
        frames = [
            CoilFrame("N", "C1", 100, 1, 4800.0, 18.0, 60.0, 7.0, 5400.0, 5460.0, 4.0, 1.0, 4),
            CoilFrame("N", "C2", 101, 2, 4800.0, 18.0, 60.0, 7.0, 5400.0, 5460.0, 4.0, 1.0, 3),
        ]
        valid, stale = fence.screen_raw_frames_for_stale_gen(frames)
        self.assertEqual(len(valid), 1)
        self.assertEqual(len(stale), 1)

    def test_invalid_fence_policy_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            GustCableFence(FencePolicy(viv_attenuate_mm=20.0, viv_quarantine_mm=15.0))
        with self.assertRaises(ValueError):
            GustCableFence(FencePolicy(expected_calibration_gen=0))


if __name__ == "__main__":
    unittest.main()
