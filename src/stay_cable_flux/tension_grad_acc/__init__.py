"""Micro-batch tension degradation gradient accumulation, L2 norm cap, and gen fencing."""

from stay_cable_flux.tension_grad_acc.contracts import (
    FEATURE_DIM, GRAD_SCALE, DegradationModelState, GradientBuffer, OptimizerConfig, OptimizerStepReport,
)
from stay_cable_flux.tension_grad_acc.service import (
    StaleCalibrationGenError, TensionGradientAccumulator, clip_gradient_l2, compute_fatigue_lr,
)

__all__ = [
    "FEATURE_DIM", "GRAD_SCALE", "DegradationModelState", "GradientBuffer", "OptimizerConfig",
    "OptimizerStepReport", "StaleCalibrationGenError", "TensionGradientAccumulator",
    "clip_gradient_l2", "compute_fatigue_lr",
]
