"""Micro-batch tension degradation gradient accumulator with L2 clipping and fencing."""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Mapping, Sequence

from stay_cable_flux.gust_cable_fence.contracts import FencedBatchReport
from stay_cable_flux.magneto_cal_norm.contracts import NormalizedStrandFeature
from stay_cable_flux.tension_grad_acc.contracts import (
    FEATURE_DIM, GRAD_SCALE, DegradationModelState,
    GradientBuffer, OptimizerConfig, OptimizerStepReport,
)


class StaleCalibrationGenError(ValueError):
    """Raised when incoming micro-batch generation does not match active model fence."""


def compute_fatigue_lr(base_lr: float, fatigue_decay: float, step_index: int) -> float:
    """Compute inverse-time fatigue decay learning rate for current optimization step."""
    if step_index < 0:
        raise ValueError("step_index must be non-negative")
    return base_lr / (1.0 + fatigue_decay * step_index)


def clip_gradient_l2(grad_vector: Sequence[float], max_norm: float) -> tuple[list[float], float, float, bool]:
    """Clip a full finalized gradient vector by global L2 norm."""
    if max_norm <= 0.0:
        raise ValueError("max_norm must be strictly positive")
    raw_norm = math.sqrt(sum(val * val for val in grad_vector))
    if raw_norm <= max_norm or raw_norm == 0.0:
        return list(grad_vector), raw_norm, raw_norm, False
    scale = max_norm / raw_norm
    clipped = [val * scale for val in grad_vector]
    return clipped, raw_norm, math.sqrt(sum(val * val for val in clipped)), True


def _quantize_grad(value: float) -> int:
    if not math.isfinite(value):
        raise ValueError("non-finite gradient term encountered")
    return round(Fraction(value) * GRAD_SCALE)


class TensionGradientAccumulator:
    """Accumulates exact integer-scaled degradation gradients across micro-batches."""

    def __init__(
        self, model_state: DegradationModelState | None = None, config: OptimizerConfig | None = None,
    ) -> None:
        self._config = config if config is not None else OptimizerConfig()
        self._config.validate()
        self._model = model_state if model_state is not None else DegradationModelState()
        self._buffer = GradientBuffer(calibration_gen=self._model.calibration_gen)

    @property
    def model_state(self) -> DegradationModelState:
        return self._model

    @property
    def buffer(self) -> GradientBuffer:
        return self._buffer

    @property
    def config(self) -> OptimizerConfig:
        return self._config

    def predict_loss_ratio(self, feature: NormalizedStrandFeature) -> float:
        return self._model.bias + sum(w * x for w, x in zip(self._model.weights, feature.feature_vector()))

    def accumulate_micro_batch(
        self,
        features: Sequence[NormalizedStrandFeature],
        weights_by_key: Mapping[tuple[str, str, int, int], float] | None = None,
        batch_calibration_gen: int | None = None,
    ) -> GradientBuffer:
        """Accumulate exact integer-scaled gradients for one micro-batch with gen fencing."""
        expected_gen = self._model.calibration_gen
        if batch_calibration_gen is not None and batch_calibration_gen != expected_gen:
            raise StaleCalibrationGenError(f"batch gen {batch_calibration_gen} != active {expected_gen}")
        for feat in features:
            if feat.calibration_gen != expected_gen:
                raise StaleCalibrationGenError(
                    f"cable {feat.pylon_id}/{feat.cable_id} gen {feat.calibration_gen} != active {expected_gen}"
                )

        dw = [0, 0, 0, 0]
        db = dwt = dloss = added = 0
        for feat in features:
            key = (feat.pylon_id, feat.cable_id, feat.frame_ts_ms, feat.seq_no)
            sample_w = float(weights_by_key.get(key, 0.0)) if weights_by_key is not None else feat.gust_weight
            if not math.isfinite(sample_w) or sample_w <= 0.0:
                continue
            err = self.predict_loss_ratio(feat) - feat.target_loss_ratio
            vec = feat.feature_vector()
            for idx in range(FEATURE_DIM):
                dw[idx] += _quantize_grad(2.0 * sample_w * err * vec[idx])
            db += _quantize_grad(2.0 * sample_w * err)
            dwt += _quantize_grad(sample_w)
            dloss += _quantize_grad(sample_w * err * err)
            added += 1

        prev = self._buffer
        self._buffer = GradientBuffer(
            expected_gen, prev.sample_count + added, prev.micro_batch_count + 1,
            prev.weight_sum_ticks + dwt,
            (
                prev.grad_weight_ticks[0] + dw[0], prev.grad_weight_ticks[1] + dw[1],
                prev.grad_weight_ticks[2] + dw[2], prev.grad_weight_ticks[3] + dw[3],
            ),
            prev.grad_bias_ticks + db, prev.loss_sum_ticks + dloss,
        )
        return self._buffer

    def accumulate_fenced_batch(
        self, features: Sequence[NormalizedStrandFeature], fence_report: FencedBatchReport,
    ) -> GradientBuffer:
        expected_gen = self._model.calibration_gen
        if fence_report.expected_calibration_gen != expected_gen:
            raise StaleCalibrationGenError(
                f"fence report gen {fence_report.expected_calibration_gen} != active {expected_gen}"
            )
        wmap = fence_report.weights_by_key()
        eligible = [f for f in features if wmap.get((f.pylon_id, f.cable_id, f.frame_ts_ms, f.seq_no), 0.0) > 0.0]
        return self.accumulate_micro_batch(eligible, weights_by_key=wmap, batch_calibration_gen=expected_gen)

    def merge_buffer(self, other: GradientBuffer) -> GradientBuffer:
        if other.calibration_gen != self._model.calibration_gen:
            raise StaleCalibrationGenError(f"buffer gen {other.calibration_gen} != active {self._model.calibration_gen}")
        cur = self._buffer
        self._buffer = GradientBuffer(
            cur.calibration_gen, cur.sample_count + other.sample_count,
            cur.micro_batch_count + other.micro_batch_count, cur.weight_sum_ticks + other.weight_sum_ticks,
            (
                cur.grad_weight_ticks[0] + other.grad_weight_ticks[0],
                cur.grad_weight_ticks[1] + other.grad_weight_ticks[1],
                cur.grad_weight_ticks[2] + other.grad_weight_ticks[2],
                cur.grad_weight_ticks[3] + other.grad_weight_ticks[3],
            ),
            cur.grad_bias_ticks + other.grad_bias_ticks, cur.loss_sum_ticks + other.loss_sum_ticks,
        )
        return self._buffer

    def finalize_step(self, next_calibration_gen: int | None = None) -> OptimizerStepReport:
        buf = self._buffer
        prev_gen = self._model.calibration_gen
        target_gen = next_calibration_gen if next_calibration_gen is not None else prev_gen + 1
        eff_lr = compute_fatigue_lr(self._config.base_lr, self._config.fatigue_decay, self._model.step_index)

        if buf.weight_sum_ticks <= 0 or buf.sample_count == 0:
            self._model = DegradationModelState(target_gen, self._model.step_index, self._model.weights, self._model.bias)
            self._buffer = GradientBuffer(calibration_gen=target_gen)
            return OptimizerStepReport(
                prev_gen, target_gen, self._model.step_index, 0, buf.micro_batch_count,
                eff_lr, 0.0, 0.0, False, 0.0, self._model, (0, 0, 0, 0, 0),
            )

        denom = float(buf.weight_sum_ticks)
        raw_grads = [
            (buf.grad_weight_ticks[i] / denom) + self._config.ridge_lambda * self._model.weights[i]
            for i in range(FEATURE_DIM)
        ] + [buf.grad_bias_ticks / denom]
        clipped, raw_norm, clipped_norm, was_clipped = clip_gradient_l2(raw_grads, self._config.max_grad_norm)
        new_weights = (
            self._model.weights[0] - eff_lr * clipped[0], self._model.weights[1] - eff_lr * clipped[1],
            self._model.weights[2] - eff_lr * clipped[2], self._model.weights[3] - eff_lr * clipped[3],
        )
        applied_ticks = (*buf.grad_weight_ticks, buf.grad_bias_ticks)
        self._model = DegradationModelState(
            target_gen, self._model.step_index + 1, new_weights, self._model.bias - eff_lr * clipped[4]
        )
        self._buffer = GradientBuffer(calibration_gen=target_gen)
        return OptimizerStepReport(
            prev_gen, target_gen, self._model.step_index, buf.sample_count, buf.micro_batch_count,
            eff_lr, raw_norm, clipped_norm, was_clipped, buf.loss_sum_ticks / denom, self._model, applied_ticks,
        )

    def reset_for_rollback(self, restored_state: DegradationModelState) -> DegradationModelState:
        self._model = restored_state
        self._buffer = GradientBuffer(calibration_gen=restored_state.calibration_gen)
        return self._model
