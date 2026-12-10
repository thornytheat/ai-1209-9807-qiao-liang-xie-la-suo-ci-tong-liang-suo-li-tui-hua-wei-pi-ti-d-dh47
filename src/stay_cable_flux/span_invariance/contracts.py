"""Contracts for six-topology invariance parity probes and tracemalloc memory checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Tuple


@dataclass(frozen=True)
class TopologyOutcome:
    """Captured exact outputs for one batching or sharding execution topology."""

    topology_name: str
    active_count: int
    eligible_count: int
    state_digest: str
    total_tension_kn: float
    weighted_loss_ratio: float
    final_weights: Tuple[float, float, float, float]
    final_bias: float
    applied_grad_ticks: Tuple[int, int, int, int, int]

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["final_weights"] = list(self.final_weights)
        data["applied_grad_ticks"] = list(self.applied_grad_ticks)
        return data


@dataclass(frozen=True)
class TopologyParityReport:
    """Comparison matrix proving exact invariance across six execution schedules."""

    reference_topology: str
    all_digests_match: bool
    all_counts_match: bool
    all_grad_ticks_match: bool
    max_weight_abs_diff: float
    max_tension_abs_diff: float
    parity_passed: bool
    outcomes: Tuple[TopologyOutcome, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "reference_topology": self.reference_topology, "all_digests_match": self.all_digests_match,
            "all_counts_match": self.all_counts_match, "all_grad_ticks_match": self.all_grad_ticks_match,
            "max_weight_abs_diff": self.max_weight_abs_diff, "max_tension_abs_diff": self.max_tension_abs_diff,
            "parity_passed": self.parity_passed, "outcomes": [o.to_dict() for o in self.outcomes],
        }


@dataclass(frozen=True)
class MemoryProbeReport:
    """Tracemalloc peak allocation profile across streaming batch sizes."""

    small_count: int
    large_count: int
    small_peak_kb: float
    large_peak_kb: float
    growth_factor: float
    expected_linear_bound: float
    within_linear_bound: bool
    final_active_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "small_count": self.small_count, "large_count": self.large_count,
            "small_peak_kb": round(self.small_peak_kb, 3), "large_peak_kb": round(self.large_peak_kb, 3),
            "growth_factor": round(self.growth_factor, 3),
            "expected_linear_bound": round(self.expected_linear_bound, 3),
            "within_linear_bound": self.within_linear_bound, "final_active_count": self.final_active_count,
        }
