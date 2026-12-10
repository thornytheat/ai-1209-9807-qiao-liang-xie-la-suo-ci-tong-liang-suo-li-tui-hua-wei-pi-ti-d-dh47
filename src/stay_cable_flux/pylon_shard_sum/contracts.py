"""Contracts for integer nanonewton-scaled commutative bridge pylon accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

NANONEWTON_SCALE = 1_000_000_000


def _decode_counts(raw: object) -> Tuple[Tuple[str, int], ...]:
    if not isinstance(raw, dict):
        return ()
    return tuple(sorted((str(k), int(v)) for k, v in raw.items() if int(v) != 0))


@dataclass(frozen=True)
class ShardContribution:
    """Exact integer-tick contribution produced by one pylon or micro-batch."""

    shard_id: str
    active_count: int
    tension_nn_ticks: int
    baseline_nn_ticks: int
    loss_ratio_ticks: int
    flux_mv_ticks: int
    weighted_loss_ticks: int
    weight_sum_ticks: int
    pylon_counts: Tuple[Tuple[str, int], ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "shard_id": self.shard_id, "active_count": self.active_count,
            "tension_nn_ticks": self.tension_nn_ticks, "baseline_nn_ticks": self.baseline_nn_ticks,
            "loss_ratio_ticks": self.loss_ratio_ticks, "flux_mv_ticks": self.flux_mv_ticks,
            "weighted_loss_ticks": self.weighted_loss_ticks, "weight_sum_ticks": self.weight_sum_ticks,
            "pylon_counts": dict(self.pylon_counts),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "ShardContribution":
        return cls(
            str(data.get("shard_id", "restored")), int(data["active_count"]),
            int(data["tension_nn_ticks"]), int(data["baseline_nn_ticks"]),
            int(data["loss_ratio_ticks"]), int(data["flux_mv_ticks"]),
            int(data["weighted_loss_ticks"]), int(data["weight_sum_ticks"]),
            _decode_counts(data.get("pylon_counts", {})),
        )


@dataclass(frozen=True)
class PylonAccumulatorState:
    """Exact commutative bridge-wide accumulator state in nanonewton integer ticks."""

    active_count: int = 0
    tension_nn_ticks: int = 0
    baseline_nn_ticks: int = 0
    loss_ratio_ticks: int = 0
    flux_mv_ticks: int = 0
    weighted_loss_ticks: int = 0
    weight_sum_ticks: int = 0
    pylon_counts: Tuple[Tuple[str, int], ...] = ()
    state_digest: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "active_count": self.active_count, "tension_nn_ticks": self.tension_nn_ticks,
            "baseline_nn_ticks": self.baseline_nn_ticks, "loss_ratio_ticks": self.loss_ratio_ticks,
            "flux_mv_ticks": self.flux_mv_ticks, "weighted_loss_ticks": self.weighted_loss_ticks,
            "weight_sum_ticks": self.weight_sum_ticks, "pylon_counts": dict(self.pylon_counts),
            "state_digest": self.state_digest,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "PylonAccumulatorState":
        return cls(
            int(data.get("active_count", 0)), int(data.get("tension_nn_ticks", 0)),
            int(data.get("baseline_nn_ticks", 0)), int(data.get("loss_ratio_ticks", 0)),
            int(data.get("flux_mv_ticks", 0)), int(data.get("weighted_loss_ticks", 0)),
            int(data.get("weight_sum_ticks", 0)), _decode_counts(data.get("pylon_counts", {})),
            str(data.get("state_digest", "")),
        )


@dataclass(frozen=True)
class ReducedTensionSummary:
    """Human-readable floating-point bridge tension report derived from exact ticks."""

    active_count: int
    total_tension_kn: float
    mean_tension_kn: float
    mean_loss_ratio: float
    weighted_loss_ratio: float
    mean_flux_mv: float
    pylon_breakdown: dict[str, int]
    state_digest: str
