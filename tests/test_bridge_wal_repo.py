"""Unit tests for bridge_wal_repo SQLite WAL concurrency, idempotency, retract, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from stay_cable_flux.bridge_wal_repo.service import (
    BridgeWalRepository,
    CheckpointNotFoundError,
    IdempotencyConflictError,
    OptimisticConcurrencyError,
)
from stay_cable_flux.pipeline import StayCablePipeline
from stay_cable_flux.pylon_shard_sum.contracts import PylonAccumulatorState, ShardContribution
from stay_cable_flux.span_invariance.service import generate_synthetic_span_frames
from stay_cable_flux.tension_grad_acc.contracts import DegradationModelState


def _sample_contribution(shard_id: str, count: int, tension_ticks: int) -> ShardContribution:
    return ShardContribution(
        shard_id=shard_id,
        active_count=count,
        tension_nn_ticks=tension_ticks,
        baseline_nn_ticks=count * 5460 * 1_000_000_000,
        loss_ratio_ticks=count * 10_000_000,
        flux_mv_ticks=count * 4820 * 1_000_000_000,
        weighted_loss_ticks=10_000_000,
        weight_sum_ticks=1_000_000_000,
        pylon_counts=(("N-PYLON-01", count),),
    )


class TestBridgeWalRepo(unittest.TestCase):
    def test_optimistic_lock_idempotency_retract_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "bridge_wal.sqlite3"
            pipeline = StayCablePipeline(db_path=db_file)
            try:
                cutoff = 1733745600000
                frames_g1 = generate_synthetic_span_frames(count=6, window_cutoff_ms=cutoff, calibration_gen=1, seed=101)
                res1 = pipeline.commit_span_batch("bk-01", frames_g1, cutoff, expected_gen=1)
                gen2 = int(res1["receipt"]["gen_version"])
                self.assertEqual(gen2, 2)

                # Idempotent duplicate replay must deduplicate without advancing head
                dup = pipeline.commit_span_batch("bk-01", frames_g1, cutoff, expected_gen=1)
                self.assertTrue(dup["receipt"]["deduplicated"])
                self.assertEqual(pipeline.active_checkpoint.gen_version, 2)

                # Commit batch 2 under gen 2 -> head becomes gen 3
                frames_g2 = generate_synthetic_span_frames(count=4, window_cutoff_ms=cutoff, calibration_gen=2, seed=202)
                res2 = pipeline.commit_span_batch("bk-02", frames_g2, cutoff, expected_gen=2)
                self.assertEqual(res2["receipt"]["gen_version"], 3)

                # Stale worker using gen 1 fails optimistic lock
                with self.assertRaises(OptimisticConcurrencyError):
                    pipeline.commit_span_batch("bk-stale", frames_g1, cutoff, expected_gen=1)

                # Retract batch 2 restores exact active count of batch 1 and advances gen to 4
                retracted = pipeline.retract_committed_batch("bk-02", reason="late_drift")
                self.assertEqual(retracted["retract"]["active_count"], res1["receipt"]["active_count"])
                self.assertEqual(retracted["retract"]["new_gen_version"], 4)

                # Roll back to gen 2 issues monotonic fence gen 5 isolating stale gen 3/4 workers
                rb = pipeline.rollback_calibration(target_gen=2, reason="restore_gen2")
                self.assertEqual(rb["rollback"]["new_fence_gen"], 5)
                self.assertEqual(rb["rollback"]["restored_digest"], res1["receipt"]["state_digest"])
                with self.assertRaises(OptimisticConcurrencyError):
                    pipeline.commit_span_batch("bk-post-rb-stale", frames_g2, cutoff, expected_gen=3)
            finally:
                pipeline.close()

    def test_idempotency_conflict_on_mismatched_payload_hash(self) -> None:
        repo = BridgeWalRepository(":memory:")
        try:
            contrib = _sample_contribution("b1", 2, 10_000)
            acc = PylonAccumulatorState(active_count=2, tension_nn_ticks=10_000, state_digest="dig-1")
            repo.commit_batch(
                batch_key="k-1",
                pylon_id="N-01",
                expected_gen=1,
                payload_hash="hash-alpha",
                contribution=contrib,
                grad_ticks=(1, 2, 3, 4, 5),
                next_model_state=DegradationModelState(calibration_gen=2, step_index=1),
                next_accumulator_state=acc,
            )
            with self.assertRaises(IdempotencyConflictError):
                repo.commit_batch(
                    batch_key="k-1",
                    pylon_id="N-01",
                    expected_gen=2,
                    payload_hash="hash-beta",
                    contribution=contrib,
                    grad_ticks=(1, 2, 3, 4, 5),
                    next_model_state=DegradationModelState(calibration_gen=3, step_index=2),
                    next_accumulator_state=acc,
                )
        finally:
            repo.close()

    def test_retract_is_idempotent_on_repeated_call(self) -> None:
        repo = BridgeWalRepository(":memory:")
        try:
            contrib = _sample_contribution("b1", 2, 20_000)
            acc1 = PylonAccumulatorState(active_count=2, tension_nn_ticks=20_000, state_digest="d1")
            repo.commit_batch(
                batch_key="k-ret",
                pylon_id="N-01",
                expected_gen=1,
                payload_hash="h1",
                contribution=contrib,
                grad_ticks=(0, 0, 0, 0, 0),
                next_model_state=DegradationModelState(calibration_gen=2, step_index=1),
                next_accumulator_state=acc1,
            )
            acc_zero = PylonAccumulatorState(active_count=0, tension_nn_ticks=0, state_digest="d0")
            first = repo.retract_batch("k-ret", "faulty_coil", DegradationModelState(calibration_gen=3), acc_zero)
            second = repo.retract_batch("k-ret", "faulty_coil", DegradationModelState(calibration_gen=3), acc_zero)
            self.assertFalse(first.already_retracted)
            self.assertTrue(second.already_retracted)
            self.assertEqual(first.new_gen_version, second.new_gen_version)
        finally:
            repo.close()

    def test_file_backed_wal_mode_enabled_and_persists_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "persist.sqlite3"
            repo1 = BridgeWalRepository(db_path)
            contrib = _sample_contribution("p1", 3, 33_000)
            acc = PylonAccumulatorState(active_count=3, tension_nn_ticks=33_000, state_digest="persisted")
            repo1.commit_batch(
                batch_key="persist-key",
                pylon_id="S-01",
                expected_gen=1,
                payload_hash="ph-1",
                contribution=contrib,
                grad_ticks=(10, 20, 30, 40, 50),
                next_model_state=DegradationModelState(calibration_gen=2, step_index=1),
                next_accumulator_state=acc,
            )
            repo1.close()

            repo2 = BridgeWalRepository(db_path)
            try:
                head = repo2.get_active_checkpoint()
                self.assertEqual(head.gen_version, 2)
                self.assertEqual(head.state_digest, "persisted")
                rec = repo2.get_commit("persist-key")
                self.assertEqual(rec.active_count, 3)
            finally:
                repo2.close()

    def test_missing_checkpoint_and_commit_raise_not_found(self) -> None:
        repo = BridgeWalRepository(":memory:")
        try:
            with self.assertRaises(CheckpointNotFoundError):
                repo.get_checkpoint(999)
            with self.assertRaises(CheckpointNotFoundError):
                repo.get_commit("non-existent")
            with self.assertRaises(CheckpointNotFoundError):
                repo.rollback_to(999, "bad_target")
        finally:
            repo.close()

    def test_list_calibrations_returns_descending_history(self) -> None:
        repo = BridgeWalRepository(":memory:")
        try:
            for step in range(1, 4):
                acc = PylonAccumulatorState(active_count=step, tension_nn_ticks=step * 1000, state_digest=f"d-{step}")
                repo.commit_batch(
                    batch_key=f"seq-{step}",
                    pylon_id="N-01",
                    expected_gen=step,
                    payload_hash=f"ph-{step}",
                    contribution=_sample_contribution(f"s-{step}", 1, 1000),
                    grad_ticks=(step, 0, 0, 0, 0),
                    next_model_state=DegradationModelState(calibration_gen=step + 1, step_index=step),
                    next_accumulator_state=acc,
                )
            history = repo.list_calibrations(limit=10)
            gens = [item.gen_version for item in history]
            self.assertEqual(gens, [4, 3, 2, 1])
        finally:
            repo.close()


if __name__ == "__main__":
    unittest.main()
