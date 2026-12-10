"""End-to-end stay-cable flux micro-batch coordinator across all seven subpackages."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

from stay_cable_flux.bridge_wal_repo.contracts import CalibrationCheckpoint, CommitReceipt
from stay_cable_flux.bridge_wal_repo.service import BridgeWalRepository, OptimisticConcurrencyError
from stay_cable_flux.gust_cable_fence.contracts import FencePolicy
from stay_cable_flux.gust_cable_fence.service import GustCableFence
from stay_cable_flux.magneto_cal_norm.service import MagnetoCalNormalizer
from stay_cable_flux.pylon_shard_sum.service import PylonShardAccumulator
from stay_cable_flux.span_invariance.contracts import MemoryProbeReport, TopologyParityReport
from stay_cable_flux.span_invariance.service import SpanInvarianceProbe
from stay_cable_flux.strand_sensor_in.contracts import CoilFrame, WindowPolicy
from stay_cable_flux.strand_sensor_in.service import StrandSensorIngestor, build_frame_from_dict
from stay_cable_flux.tension_grad_acc.contracts import OptimizerConfig
from stay_cable_flux.tension_grad_acc.service import StaleCalibrationGenError, TensionGradientAccumulator


def _compute_payload_hash(window_cutoff_ms: int, frames: Sequence[CoilFrame]) -> str:
    ordered = [f.to_dict() for f in sorted(frames, key=lambda item: item.canonical_key())]
    encoded = json.dumps({"window_cutoff_ms": window_cutoff_ms, "frames": ordered}, sort_keys=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class StayCablePipeline:
    """Orchestrates causal ingestion, normalization, fencing, gradients, and WAL checkpoints."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        fence_policy: FencePolicy | None = None,
        optimizer_config: OptimizerConfig | None = None,
    ) -> None:
        self._repo = BridgeWalRepository(db_path=db_path)
        self._base_fence_policy = fence_policy if fence_policy is not None else FencePolicy()
        self._opt_config = optimizer_config if optimizer_config is not None else OptimizerConfig()
        self._normalizer = MagnetoCalNormalizer()
        head = self._repo.get_active_checkpoint()
        self._pylon_acc = PylonShardAccumulator(head.accumulator_state)
        self._grad_acc = TensionGradientAccumulator(model_state=head.model_state, config=self._opt_config)

    @property
    def repository(self) -> BridgeWalRepository:
        return self._repo

    @property
    def active_checkpoint(self) -> CalibrationCheckpoint:
        return self._repo.get_active_checkpoint()

    def close(self) -> None:
        self._repo.close()

    def _sync_from_head(self) -> CalibrationCheckpoint:
        head = self._repo.get_active_checkpoint()
        self._pylon_acc.reset(head.accumulator_state)
        self._grad_acc.reset_for_rollback(head.model_state)
        return head

    def commit_span_batch(
        self,
        batch_key: str,
        frames: Sequence[CoilFrame],
        window_cutoff_ms: int,
        expected_gen: int | None = None,
        pylon_id: str = "ALL-PYLONS",
        micro_batch_size: int = 4,
    ) -> dict[str, object]:
        """Execute full 6-stage micro-batch pipeline and commit atomically to SQLite WAL."""
        head = self._sync_from_head()
        target_gen = head.gen_version if expected_gen is None else expected_gen
        payload_hash = _compute_payload_hash(window_cutoff_ms, frames)

        try:
            existing = self._repo.get_commit(batch_key)
            if existing.payload_hash == payload_hash:
                ckpt = self._repo.get_checkpoint(existing.gen_version)
                receipt = CommitReceipt(batch_key, existing.gen_version, True, ckpt.state_digest, existing.active_count)
                return {
                    "receipt": receipt.to_dict(), "audit": {"deduplicated": True},
                    "model_state": ckpt.model_state.to_dict(),
                    "tension_summary": PylonShardAccumulator(ckpt.accumulator_state).summarize().__dict__,
                }
        except KeyError:
            pass

        if target_gen != head.gen_version:
            raise OptimisticConcurrencyError(f"expected_gen {target_gen} != active head {head.gen_version}")

        canonical = StrandSensorIngestor(WindowPolicy(window_cutoff_ms=window_cutoff_ms)).ingest(frames)
        moments, features = self._normalizer.normalize_frames(canonical.active_frames)
        fence_report = GustCableFence(self._base_fence_policy).with_generation(head.gen_version).evaluate_features(features)
        if any(dec.status == "stale_rejected" for dec in fence_report.decisions):
            stale_gens = sorted({d.calibration_gen for d in fence_report.decisions if d.status == "stale_rejected"})
            raise StaleCalibrationGenError(f"rejected stale calibration gens {stale_gens}; active is {head.gen_version}")

        work_pylon = PylonShardAccumulator(head.accumulator_state)
        contribution = work_pylon.accumulate_batch(batch_key, canonical.active_frames, fence_report.weights_by_key())

        work_grad = TensionGradientAccumulator(model_state=head.model_state, config=self._opt_config)
        step = max(1, micro_batch_size)
        for idx in range(0, len(features), step):
            work_grad.accumulate_fenced_batch(features[idx : idx + step], fence_report)
        step_report = work_grad.finalize_step(next_calibration_gen=head.gen_version + 1)

        receipt = self._repo.commit_batch(
            batch_key, pylon_id, target_gen, payload_hash, contribution,
            step_report.applied_grad_ticks, step_report.updated_state, work_pylon.state,
        )
        new_head = self._sync_from_head()
        return {
            "receipt": receipt.to_dict(),
            "audit": {
                "raw_count": canonical.audit.raw_count, "active_count": canonical.audit.active_count,
                "future_rejected_count": canonical.audit.future_rejected_count,
                "masked_isolated_count": canonical.audit.masked_isolated_count,
                "maintenance_isolated_count": canonical.audit.maintenance_isolated_count,
                "sentinel_isolated_count": canonical.audit.sentinel_isolated_count,
                "quarantined_count": fence_report.quarantined_count,
                "attenuated_count": fence_report.attenuated_count,
            },
            "moments": moments.to_dict(),
            "model_state": new_head.model_state.to_dict(),
            "tension_summary": self._pylon_acc.summarize().__dict__,
        }

    def commit_from_dicts(
        self, batch_key: str, raw_frames: Sequence[dict[str, object]],
        window_cutoff_ms: int, expected_gen: int | None = None, pylon_id: str = "ALL-PYLONS",
    ) -> dict[str, object]:
        return self.commit_span_batch(
            batch_key, [build_frame_from_dict(item) for item in raw_frames], window_cutoff_ms, expected_gen, pylon_id
        )

    def retract_committed_batch(self, batch_key: str, reason: str = "late_strand_fault") -> dict[str, object]:
        head = self._sync_from_head()
        commit_rec = self._repo.get_commit(batch_key)
        updated_acc = (
            head.accumulator_state
            if commit_rec.retracted
            else PylonShardAccumulator(head.accumulator_state).retract(commit_rec.contribution)
        )
        receipt = self._repo.retract_batch(batch_key, reason, head.model_state, updated_acc)
        new_head = self._sync_from_head()
        return {
            "retract": receipt.to_dict(),
            "active_head": new_head.to_dict(),
            "tension_summary": self._pylon_acc.summarize().__dict__,
        }

    def rollback_calibration(self, target_gen: int, reason: str = "operator_rollback") -> dict[str, object]:
        receipt = self._repo.rollback_to(target_gen=target_gen, reason=reason)
        new_head = self._sync_from_head()
        return {
            "rollback": receipt.to_dict(),
            "active_head": new_head.to_dict(),
            "tension_summary": self._pylon_acc.summarize().__dict__,
        }

    def list_calibrations(self, limit: int = 25) -> dict[str, object]:
        head = self._repo.get_active_checkpoint()
        return {
            "active_gen": head.gen_version,
            "active_digest": head.state_digest,
            "calibrations": [ckpt.to_dict() for ckpt in self._repo.list_calibrations(limit=limit)],
        }

    def run_invariance_audit(
        self, frames: Sequence[CoilFrame], window_cutoff_ms: int,
    ) -> tuple[TopologyParityReport, MemoryProbeReport]:
        head = self._repo.get_active_checkpoint()
        probe = SpanInvarianceProbe(
            WindowPolicy(window_cutoff_ms=window_cutoff_ms),
            GustCableFence(self._base_fence_policy).with_generation(head.gen_version).policy,
            self._opt_config, head.model_state,
        )
        return probe.run_six_topology_parity(frames), probe.run_memory_probe(120, 600, 20)
