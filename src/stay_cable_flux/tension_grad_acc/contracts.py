"""Contracts for stay-cable tension degradation micro-batch gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

FEATURE_DIM = 4
GRAD_SCALE = 1_000_000_000


@dataclass(frozen=True)
class OptimizerConfig:
    """Hyperparameters for micro-batch degradation gradient accumulation and updates."""

    base_lr: float = 0.08
    fatigue_decay: float = 0.05
    ridge_lambda: float = 1e-4
    max_grad_norm: float = 1.5

    def validate(self) -> None:
        if self.base_lr <= 0.0 or self.max_grad_norm <= 0.0:
            raise ValueError("base_lr and max_grad_norm must be strictly positive")
        if self.fatigue_decay < 0.0 or self.ridge_lambda < 0.0:
            raise ValueError("fatigue_decay and ridge_lambda must be non-negative")


@dataclass(frozen=True)
class DegradationModelState:
    """Version-fenced parameter snapshot of the cable tension-loss estimator."""

    calibration_gen: int = 1
    step_index: int = 0
    weights: Tuple[float, float, float, float] = (0.012, -0.004, 0.003, 0.015)
    bias: float = 0.008

    def to_dict(self) -> dict[str, object]:
        return {
            "calibration_gen": self.calibration_gen, "step_index": self.step_index,
            "weights": list(self.weights), "bias": self.bias,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "DegradationModelState":
        raw_weights = data.get("weights", [0.012, -0.004, 0.003, 0.015])
        if not isinstance(raw_weights, (list, tuple)) or len(raw_weights) != FEATURE_DIM:
            raise ValueError("weights must be a 4-element numeric sequence")
        w = tuple(float(v) for v in raw_weights)
        return cls(
            int(data.get("calibration_gen", 1)), int(data.get("step_index", 0)),
            (w[0], w[1], w[2], w[3]), float(data.get("bias", 0.008)),
        )


@dataclass(frozen=True)
class GradientBuffer:
    """Exact integer-scaled gradient accumulation buffer across micro-batches."""

    calibration_gen: int
    sample_count: int = 0
    micro_batch_count: int = 0
    weight_sum_ticks: int = 0
    grad_weight_ticks: Tuple[int, int, int, int] = (0, 0, 0, 0)
    grad_bias_ticks: int = 0
    loss_sum_ticks: int = 0


@dataclass(frozen=True)
class OptimizerStepReport:
    """Diagnostics emitted when an accumulated micro-batch gradient step is finalized."""

    prev_gen: int
    next_gen: int
    step_index: int
    sample_count: int
    micro_batch_count: int
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    mean_squared_error: float
    updated_state: DegradationModelState
    applied_grad_ticks: Tuple[int, int, int, int, int]
