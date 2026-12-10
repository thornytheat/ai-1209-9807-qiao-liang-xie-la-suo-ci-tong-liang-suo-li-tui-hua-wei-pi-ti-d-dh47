"""Unit tests for tension_grad_acc micro-batch gradient accumulation and fencing."""

from __future__ import annotations

import math
import random
import unittest

from stay_cable_flux.magneto_cal_norm.contracts import NormalizedStrandFeature
from stay_cable_flux.tension_grad_acc.contracts import DegradationModelState, OptimizerConfig
from stay_cable_flux.tension_grad_acc.service import (
    StaleCalibrationGenError,
    TensionGradientAccumulator,
    clip_gradient_l2,
    compute_fatigue_lr,
)


def _norm_feature(
    idx: int,
    calibration_gen: int = 1,
    target_loss: float = 0.02,
    gust_weight: float = 0.1,
) -> NormalizedStrandFeature:
    return NormalizedStrandFeature(
        pylon_id="N-PYLON-01",
        cable_id=f"NC-{idx:02d}",
        frame_ts_ms=2000 + idx,
        seq_no=idx,
        calibration_gen=calibration_gen,
        flux_z=-1.2 + idx * 0.25,
        temp_z=0.4 - idx * 0.08,
        humidity_z=0.15 * ((idx % 3) - 1),
        age_factor=0.35 + idx * 0.02,
        target_loss_ratio=target_loss + idx * 0.001,
        gust_weight=gust_weight,
        viv_rms_mm=5.0,
        confidence_logit=2.0,
    )


class TestTensionGradAcc(unittest.TestCase):
    def test_micro_batch_grad_parity_and_generation_fence(self) -> None:
        features = [_norm_feature(i, calibration_gen=1, gust_weight=0.1) for i in range(1, 11)]
        cfg = OptimizerConfig(base_lr=0.1, fatigue_decay=0.05, ridge_lambda=1e-3, max_grad_norm=0.5)
        init = DegradationModelState(calibration_gen=1, step_index=0)

        full_acc = TensionGradientAccumulator(model_state=init, config=cfg)
        full_acc.accumulate_micro_batch(features)
        full_step = full_acc.finalize_step()

        shuffled = list(features)
        random.Random(73).shuffle(shuffled)
        micro_acc = TensionGradientAccumulator(model_state=init, config=cfg)
        for start in range(0, len(shuffled), 3):
            micro_acc.accumulate_micro_batch(shuffled[start : start + 3])
        micro_step = micro_acc.finalize_step()

        self.assertEqual(full_step.applied_grad_ticks, micro_step.applied_grad_ticks)
        self.assertEqual(full_step.updated_state.weights, micro_step.updated_state.weights)
        self.assertEqual(full_step.updated_state.bias, micro_step.updated_state.bias)

        stale_feat = _norm_feature(99, calibration_gen=1)
        with self.assertRaises(StaleCalibrationGenError):
            micro_acc.accumulate_micro_batch([stale_feat])

    def test_l2_norm_clipping_applied_at_step_finalization(self) -> None:
        clipped, raw_norm, clipped_norm, was_clipped = clip_gradient_l2([3.0, 4.0, 0.0], max_norm=1.0)
        self.assertTrue(was_clipped)
        self.assertAlmostEqual(raw_norm, 5.0, places=9)
        self.assertAlmostEqual(clipped_norm, 1.0, places=9)
        self.assertAlmostEqual(clipped[0], 0.6, places=9)
        self.assertAlmostEqual(clipped[1], 0.8, places=9)

        large_err_feats = [_norm_feature(i, target_loss=25.0, gust_weight=0.25) for i in range(1, 5)]
        acc = TensionGradientAccumulator(
            config=OptimizerConfig(base_lr=0.05, max_grad_norm=0.25)
        )
        acc.accumulate_micro_batch(large_err_feats)
        report = acc.finalize_step()
        self.assertTrue(report.was_clipped)
        self.assertAlmostEqual(report.clipped_grad_norm, 0.25, places=9)

    def test_fatigue_decay_schedule_monotonically_decreases(self) -> None:
        lr0 = compute_fatigue_lr(0.1, 0.25, 0)
        lr2 = compute_fatigue_lr(0.1, 0.25, 2)
        lr10 = compute_fatigue_lr(0.1, 0.25, 10)
        self.assertAlmostEqual(lr0, 0.1, places=12)
        self.assertGreater(lr0, lr2)
        self.assertGreater(lr2, lr10)

    def test_merge_worker_buffers_and_reject_mismatched_buffer_gen(self) -> None:
        feats = [_norm_feature(i, calibration_gen=3) for i in range(1, 7)]
        init = DegradationModelState(calibration_gen=3)
        w1 = TensionGradientAccumulator(model_state=init)
        w2 = TensionGradientAccumulator(model_state=init)
        w1.accumulate_micro_batch(feats[:3])
        w2.accumulate_micro_batch(feats[3:])

        merged = TensionGradientAccumulator(model_state=init)
        merged.merge_buffer(w1.buffer)
        merged.merge_buffer(w2.buffer)
        step_merged = merged.finalize_step()

        direct = TensionGradientAccumulator(model_state=init)
        direct.accumulate_micro_batch(feats)
        step_direct = direct.finalize_step()
        self.assertEqual(step_merged.applied_grad_ticks, step_direct.applied_grad_ticks)

        stale_worker = TensionGradientAccumulator(model_state=DegradationModelState(calibration_gen=2))
        with self.assertRaises(StaleCalibrationGenError):
            merged.merge_buffer(stale_worker.buffer)

    def test_reset_for_rollback_purges_inflight_gradients(self) -> None:
        acc = TensionGradientAccumulator(model_state=DegradationModelState(calibration_gen=2))
        acc.accumulate_micro_batch([_norm_feature(1, calibration_gen=2)])
        self.assertEqual(acc.buffer.sample_count, 1)

        restored = DegradationModelState(calibration_gen=5, step_index=1, weights=(0.01, 0.0, 0.0, 0.02), bias=0.005)
        acc.reset_for_rollback(restored)
        self.assertEqual(acc.buffer.sample_count, 0)
        self.assertEqual(acc.model_state.calibration_gen, 5)

    def test_empty_step_finalization_preserves_weights_safely(self) -> None:
        init = DegradationModelState(calibration_gen=1, weights=(0.02, -0.01, 0.0, 0.03), bias=0.01)
        acc = TensionGradientAccumulator(model_state=init)
        report = acc.finalize_step()
        self.assertEqual(report.sample_count, 0)
        self.assertEqual(report.updated_state.weights, init.weights)
        self.assertTrue(math.isfinite(report.mean_squared_error))


if __name__ == "__main__":
    unittest.main()
