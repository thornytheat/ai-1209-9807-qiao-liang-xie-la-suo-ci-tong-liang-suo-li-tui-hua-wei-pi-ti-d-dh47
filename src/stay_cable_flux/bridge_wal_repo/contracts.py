"""Contracts for SQLite WAL checkpoint persistence, retraction, and rollback."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from stay_cable_flux.pylon_shard_sum.contracts import PylonAccumulatorState, ShardContribution
from stay_cable_flux.tension_grad_acc.contracts import DegradationModelState


@dataclass(frozen=True)
class CalibrationCheckpoint:
    """Durable bridge calibration generation snapshot stored in SQLite WAL."""

    gen_version: int
    parent_version: int
    model_state: DegradationModelState
    accumulator_state: PylonAccumulatorState
    state_digest: str
    status: str
    reason: str
    created_ts_ms: int

    def to_dict(self) -> dict[str, object]:
        return {
            "gen_version": self.gen_version, "parent_version": self.parent_version,
            "model_state": self.model_state.to_dict(), "accumulator_state": self.accumulator_state.to_dict(),
            "state_digest": self.state_digest, "status": self.status,
            "reason": self.reason, "created_ts_ms": self.created_ts_ms,
        }


@dataclass(frozen=True)
class PylonCommitRecord:
    """Durable record of one idempotent pylon micro-batch commit."""

    batch_key: str
    pylon_id: str
    gen_version: int
    active_count: int
    contribution: ShardContribution
    grad_ticks: tuple[int, int, int, int, int]
    payload_hash: str
    retracted: bool
    committed_ts_ms: int


@dataclass(frozen=True)
class CommitReceipt:
    """Response emitted by BridgeWalRepository.commit_batch."""

    batch_key: str
    gen_version: int
    deduplicated: bool
    state_digest: str
    active_count: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RetractReceipt:
    """Response emitted when a late-arriving or faulty pylon batch is retracted."""

    retract_id: str
    batch_key: str
    new_gen_version: int
    already_retracted: bool
    state_digest: str
    active_count: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RollbackReceipt:
    """Response emitted when calibration rolls back to an earlier target generation."""

    target_gen: int
    new_fence_gen: int
    invalidated_versions: tuple[int, ...]
    restored_digest: str
    reason: str

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["invalidated_versions"] = list(self.invalidated_versions)
        return data
