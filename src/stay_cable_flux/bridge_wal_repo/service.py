"""SQLite WAL repository enforcing BEGIN IMMEDIATE concurrency, idempotency, and rollback."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

from stay_cable_flux.bridge_wal_repo.contracts import (
    CalibrationCheckpoint, CommitReceipt, PylonCommitRecord, RetractReceipt, RollbackReceipt,
)
from stay_cable_flux.pylon_shard_sum.contracts import PylonAccumulatorState, ShardContribution
from stay_cable_flux.tension_grad_acc.contracts import DegradationModelState


class OptimisticConcurrencyError(RuntimeError):
    """Raised when expected calibration generation lags behind the active WAL head."""


class IdempotencyConflictError(ValueError):
    """Raised when an existing batch_key is reused with a different payload hash."""


class CheckpointNotFoundError(KeyError):
    """Raised when a requested calibration generation or batch key does not exist."""


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cable_calibrations (
    gen_version INTEGER PRIMARY KEY, parent_version INTEGER NOT NULL,
    weights_json TEXT NOT NULL, accumulator_json TEXT NOT NULL,
    state_digest TEXT NOT NULL, status TEXT NOT NULL,
    reason TEXT NOT NULL, created_ts_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS pylon_commits (
    batch_key TEXT PRIMARY KEY, pylon_id TEXT NOT NULL, gen_version INTEGER NOT NULL,
    active_count INTEGER NOT NULL, contribution_json TEXT NOT NULL, grad_ticks_json TEXT NOT NULL,
    payload_hash TEXT NOT NULL, retracted INTEGER NOT NULL DEFAULT 0, committed_ts_ms INTEGER NOT NULL,
    FOREIGN KEY (gen_version) REFERENCES cable_calibrations(gen_version)
);
CREATE TABLE IF NOT EXISTS retracted_strands (
    retract_id TEXT PRIMARY KEY, batch_key TEXT NOT NULL, reason TEXT NOT NULL,
    new_gen_version INTEGER NOT NULL, retracted_ts_ms INTEGER NOT NULL,
    FOREIGN KEY (batch_key) REFERENCES pylon_commits(batch_key),
    FOREIGN KEY (new_gen_version) REFERENCES cable_calibrations(gen_version)
);
"""

INSERT_CAL_SQL = (
    "INSERT INTO cable_calibrations (gen_version, parent_version, weights_json, "
    "accumulator_json, state_digest, status, reason, created_ts_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
)


class BridgeWalRepository:
    """Durable SQLite WAL checkpoint ledger for stay-cable calibration generations."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA busy_timeout = 5000")
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.executescript(SCHEMA_SQL)
        self._ensure_genesis_checkpoint()

    def _ensure_genesis_checkpoint(self) -> None:
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM cable_calibrations").fetchone()
        if row is not None and int(row["cnt"]) > 0:
            return
        genesis_model = DegradationModelState(calibration_gen=1, step_index=0)
        genesis_acc = PylonAccumulatorState(state_digest=hashlib.sha256(b"genesis").hexdigest())
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                "INSERT OR IGNORE INTO cable_calibrations VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    1, 0, json.dumps(genesis_model.to_dict(), sort_keys=True),
                    json.dumps(genesis_acc.to_dict(), sort_keys=True),
                    genesis_acc.state_digest, "ACTIVE", "genesis", int(time.time() * 1000),
                ),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def close(self) -> None:
        self._conn.close()

    def _row_to_checkpoint(self, row: sqlite3.Row) -> CalibrationCheckpoint:
        return CalibrationCheckpoint(
            gen_version=int(row["gen_version"]),
            parent_version=int(row["parent_version"]),
            model_state=DegradationModelState.from_dict(json.loads(str(row["weights_json"]))),
            accumulator_state=PylonAccumulatorState.from_dict(json.loads(str(row["accumulator_json"]))),
            state_digest=str(row["state_digest"]),
            status=str(row["status"]),
            reason=str(row["reason"]),
            created_ts_ms=int(row["created_ts_ms"]),
        )

    def _next_gen(self) -> int:
        row = self._conn.execute("SELECT COALESCE(MAX(gen_version), 0) AS m FROM cable_calibrations").fetchone()
        return int(row["m"]) + 1

    def _active_head_row(self) -> sqlite3.Row:
        row = self._conn.execute(
            "SELECT * FROM cable_calibrations WHERE status = 'ACTIVE' ORDER BY gen_version DESC LIMIT 1"
        ).fetchone()
        if row is None:
            raise CheckpointNotFoundError("no active calibration checkpoint exists")
        return row

    def get_active_checkpoint(self) -> CalibrationCheckpoint:
        return self._row_to_checkpoint(self._active_head_row())

    def get_checkpoint(self, gen_version: int) -> CalibrationCheckpoint:
        row = self._conn.execute(
            "SELECT * FROM cable_calibrations WHERE gen_version = ?", (gen_version,)
        ).fetchone()
        if row is None:
            raise CheckpointNotFoundError(f"calibration generation {gen_version} not found")
        return self._row_to_checkpoint(row)

    def list_calibrations(self, limit: int = 50) -> list[CalibrationCheckpoint]:
        rows = self._conn.execute(
            "SELECT * FROM cable_calibrations ORDER BY gen_version DESC LIMIT ?", (limit,)
        ).fetchall()
        return [self._row_to_checkpoint(row) for row in rows]

    def get_commit(self, batch_key: str) -> PylonCommitRecord:
        row = self._conn.execute("SELECT * FROM pylon_commits WHERE batch_key = ?", (batch_key,)).fetchone()
        if row is None:
            raise CheckpointNotFoundError(f"commit batch_key '{batch_key}' not found")
        t = [int(x) for x in json.loads(str(row["grad_ticks_json"]))]
        return PylonCommitRecord(
            batch_key=str(row["batch_key"]), pylon_id=str(row["pylon_id"]),
            gen_version=int(row["gen_version"]), active_count=int(row["active_count"]),
            contribution=ShardContribution.from_dict(json.loads(str(row["contribution_json"]))),
            grad_ticks=(t[0], t[1], t[2], t[3], t[4]),
            payload_hash=str(row["payload_hash"]), retracted=bool(row["retracted"]),
            committed_ts_ms=int(row["committed_ts_ms"]),
        )

    def commit_batch(
        self,
        batch_key: str,
        pylon_id: str,
        expected_gen: int,
        payload_hash: str,
        contribution: ShardContribution,
        grad_ticks: tuple[int, int, int, int, int],
        next_model_state: DegradationModelState,
        next_accumulator_state: PylonAccumulatorState,
        reason: str = "micro_batch_commit",
    ) -> CommitReceipt:
        """Persist an idempotent batch commit under BEGIN IMMEDIATE optimistic locking."""
        if not batch_key.strip():
            raise ValueError("batch_key must be non-empty")
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            existing = self._conn.execute(
                "SELECT * FROM pylon_commits WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            if existing is not None:
                if str(existing["payload_hash"]) != payload_hash:
                    raise IdempotencyConflictError(f"batch_key '{batch_key}' payload mismatch")
                ckpt = self._conn.execute(
                    "SELECT state_digest FROM cable_calibrations WHERE gen_version = ?",
                    (int(existing["gen_version"]),),
                ).fetchone()
                self._conn.execute("COMMIT")
                return CommitReceipt(
                    batch_key, int(existing["gen_version"]), True,
                    str(ckpt["state_digest"]) if ckpt else "", int(existing["active_count"]),
                )

            active_gen = int(self._active_head_row()["gen_version"])
            if expected_gen != active_gen:
                raise OptimisticConcurrencyError(
                    f"stale calibration generation {expected_gen}; active head is {active_gen}"
                )

            new_gen = self._next_gen()
            persisted = DegradationModelState(
                new_gen, next_model_state.step_index, next_model_state.weights, next_model_state.bias
            )
            self._conn.execute(
                INSERT_CAL_SQL,
                (
                    new_gen, active_gen, json.dumps(persisted.to_dict(), sort_keys=True),
                    json.dumps(next_accumulator_state.to_dict(), sort_keys=True),
                    next_accumulator_state.state_digest, "ACTIVE", reason, now_ms,
                ),
            )
            self._conn.execute(
                "INSERT INTO pylon_commits VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)",
                (
                    batch_key, pylon_id, new_gen, contribution.active_count,
                    json.dumps(contribution.to_dict(), sort_keys=True),
                    json.dumps(list(grad_ticks)), payload_hash, now_ms,
                ),
            )
            self._conn.execute("COMMIT")
            return CommitReceipt(
                batch_key, new_gen, False, next_accumulator_state.state_digest, next_accumulator_state.active_count
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def retract_batch(
        self,
        batch_key: str,
        reason: str,
        updated_model_state: DegradationModelState,
        updated_accumulator_state: PylonAccumulatorState,
    ) -> RetractReceipt:
        """Retract a previously committed strand batch and advance fence generation."""
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            commit_row = self._conn.execute(
                "SELECT * FROM pylon_commits WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            if commit_row is None:
                raise CheckpointNotFoundError(f"commit batch_key '{batch_key}' not found")

            head = self._active_head_row()
            if int(commit_row["retracted"]) == 1:
                ret = self._conn.execute(
                    "SELECT retract_id FROM retracted_strands WHERE batch_key = ? ORDER BY retracted_ts_ms DESC LIMIT 1",
                    (batch_key,),
                ).fetchone()
                self._conn.execute("COMMIT")
                acc_data = json.loads(str(head["accumulator_json"]))
                return RetractReceipt(
                    str(ret["retract_id"]) if ret else f"retract-{batch_key}", batch_key,
                    int(head["gen_version"]), True, str(head["state_digest"]), int(acc_data.get("active_count", 0)),
                )

            new_gen = self._next_gen()
            retract_id = hashlib.sha256(f"{batch_key}:{new_gen}:{reason}".encode("utf-8")).hexdigest()[:16]
            persisted = DegradationModelState(
                new_gen, updated_model_state.step_index, updated_model_state.weights, updated_model_state.bias
            )
            self._conn.execute(
                INSERT_CAL_SQL,
                (
                    new_gen, int(head["gen_version"]), json.dumps(persisted.to_dict(), sort_keys=True),
                    json.dumps(updated_accumulator_state.to_dict(), sort_keys=True),
                    updated_accumulator_state.state_digest, "ACTIVE", f"retract:{batch_key}", now_ms,
                ),
            )
            self._conn.execute("UPDATE pylon_commits SET retracted = 1 WHERE batch_key = ?", (batch_key,))
            self._conn.execute(
                "INSERT INTO retracted_strands VALUES (?, ?, ?, ?, ?)",
                (retract_id, batch_key, reason, new_gen, now_ms),
            )
            self._conn.execute("COMMIT")
            return RetractReceipt(
                retract_id, batch_key, new_gen, False,
                updated_accumulator_state.state_digest, updated_accumulator_state.active_count,
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def rollback_to(self, target_gen: int, reason: str = "manual_rollback") -> RollbackReceipt:
        """Roll back active bridge calibration to target_gen under a fresh monotonic fence."""
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            target = self._conn.execute(
                "SELECT * FROM cable_calibrations WHERE gen_version = ?", (target_gen,)
            ).fetchone()
            if target is None:
                raise CheckpointNotFoundError(f"target generation {target_gen} not found")

            newer = self._conn.execute(
                "SELECT gen_version FROM cable_calibrations WHERE gen_version > ? AND status = 'ACTIVE' ORDER BY gen_version",
                (target_gen,),
            ).fetchall()
            invalidated = tuple(int(r["gen_version"]) for r in newer)
            if invalidated:
                self._conn.execute(
                    "UPDATE cable_calibrations SET status = 'ROLLED_BACK' WHERE gen_version > ? AND status = 'ACTIVE'",
                    (target_gen,),
                )
                self._conn.execute("UPDATE pylon_commits SET retracted = 1 WHERE gen_version > ?", (target_gen,))

            fence_gen = self._next_gen()
            restored = DegradationModelState.from_dict(json.loads(str(target["weights_json"])))
            fenced = DegradationModelState(fence_gen, restored.step_index, restored.weights, restored.bias)
            self._conn.execute(
                INSERT_CAL_SQL,
                (
                    fence_gen, target_gen, json.dumps(fenced.to_dict(), sort_keys=True),
                    str(target["accumulator_json"]), str(target["state_digest"]),
                    "ACTIVE", f"rollback:{reason}", now_ms,
                ),
            )
            self._conn.execute("COMMIT")
            return RollbackReceipt(target_gen, fence_gen, invalidated, str(target["state_digest"]), reason)
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
