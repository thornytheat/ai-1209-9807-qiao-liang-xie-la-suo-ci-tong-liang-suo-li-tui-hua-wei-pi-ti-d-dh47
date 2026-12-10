"""Unit tests for strand_sensor_in causal window ingestion and mask isolation."""

from __future__ import annotations

import math
from pathlib import Path
import random
import unittest

from stay_cable_flux.strand_sensor_in.contracts import CoilFrame, WindowPolicy
from stay_cable_flux.strand_sensor_in.service import (
    FutureFrameLeakError,
    StrandSensorIngestor,
    build_frame_from_dict,
    load_span_payload,
    partition_by_pylon,
    slice_micro_batches,
)


def _make_frame(
    pylon_id: str = "N-PYLON-01",
    cable_id: str = "NC-01",
    frame_ts_ms: int = 1000,
    seq_no: int = 1,
    coil_mv: float = 4820.0,
    steel_temp_c: float = 18.5,
    tension_kn: float = 5400.0,
    masked: bool = False,
    maintenance_flag: bool = False,
) -> CoilFrame:
    return CoilFrame(
        pylon_id=pylon_id,
        cable_id=cable_id,
        frame_ts_ms=frame_ts_ms,
        seq_no=seq_no,
        coil_mv=coil_mv,
        steel_temp_c=steel_temp_c,
        humidity_pct=60.0,
        age_years=7.0,
        tension_kn=tension_kn,
        baseline_tension_kn=5460.0,
        viv_rms_mm=4.5,
        confidence_logit=2.0,
        calibration_gen=1,
        masked=masked,
        maintenance_flag=maintenance_flag,
    )


class TestStrandSensorIn(unittest.TestCase):
    def test_causal_cutoff_rejects_future_frames(self) -> None:
        ingestor = StrandSensorIngestor(WindowPolicy(window_cutoff_ms=2000))
        frames = [
            _make_frame(cable_id="NC-01", frame_ts_ms=1500, seq_no=1),
            _make_frame(cable_id="NC-02", frame_ts_ms=2000, seq_no=2),
            _make_frame(cable_id="NC-03", frame_ts_ms=2001, seq_no=3),
        ]
        batch = ingestor.ingest(frames)
        self.assertEqual(batch.audit.active_count, 2)
        self.assertEqual(batch.audit.future_rejected_count, 1)
        self.assertEqual(len(batch.future_frames), 1)
        self.assertEqual(batch.future_frames[0].cable_id, "NC-03")

        strict_ingestor = StrandSensorIngestor(
            WindowPolicy(window_cutoff_ms=2000, strict_reject_future=True)
        )
        with self.assertRaises(FutureFrameLeakError):
            strict_ingestor.ingest(frames)

    def test_lookback_window_filters_expired_frames(self) -> None:
        ingestor = StrandSensorIngestor(
            WindowPolicy(window_cutoff_ms=5000, window_lookback_ms=1000)
        )
        frames = [
            _make_frame(cable_id="NC-OLD", frame_ts_ms=3999, seq_no=1),
            _make_frame(cable_id="NC-EDGE", frame_ts_ms=4000, seq_no=2),
            _make_frame(cable_id="NC-NOW", frame_ts_ms=5000, seq_no=3),
        ]
        batch = ingestor.ingest(frames)
        self.assertEqual(batch.audit.expired_rejected_count, 1)
        self.assertEqual([f.cable_id for f in batch.active_frames], ["NC-EDGE", "NC-NOW"])

    def test_maintenance_masked_and_sentinel_isolation(self) -> None:
        ingestor = StrandSensorIngestor(WindowPolicy(window_cutoff_ms=5000))
        frames = [
            _make_frame(cable_id="NC-OK", seq_no=1),
            _make_frame(cable_id="NC-MASK", seq_no=2, masked=True),
            _make_frame(cable_id="NC-MAINT", seq_no=3, maintenance_flag=True),
            _make_frame(cable_id="NC-SENT", seq_no=4, coil_mv=-9999.0),
            _make_frame(cable_id="NC-NAN", seq_no=5, coil_mv=math.nan),
        ]
        batch = ingestor.ingest(frames)
        self.assertEqual(batch.audit.active_count, 1)
        self.assertEqual(batch.audit.masked_isolated_count, 1)
        self.assertEqual(batch.audit.maintenance_isolated_count, 1)
        self.assertEqual(batch.audit.sentinel_isolated_count, 2)
        self.assertEqual(batch.active_frames[0].cable_id, "NC-OK")

    def test_canonical_order_and_digest_invariance_under_shuffle(self) -> None:
        ingestor = StrandSensorIngestor(WindowPolicy(window_cutoff_ms=5000))
        frames = [
            _make_frame(pylon_id="S-01", cable_id="SC-02", frame_ts_ms=1200, seq_no=4),
            _make_frame(pylon_id="N-01", cable_id="NC-01", frame_ts_ms=1100, seq_no=1),
            _make_frame(pylon_id="N-01", cable_id="NC-02", frame_ts_ms=1150, seq_no=2),
            _make_frame(pylon_id="S-01", cable_id="SC-01", frame_ts_ms=1180, seq_no=3),
        ]
        shuffled = list(frames)
        random.Random(17).shuffle(shuffled)
        batch_a = ingestor.ingest(frames)
        batch_b = ingestor.ingest(shuffled)
        self.assertEqual(batch_a.canonical_digest, batch_b.canonical_digest)
        self.assertEqual(batch_a.active_frames, batch_b.active_frames)

    def test_duplicate_canonical_keys_are_dropped(self) -> None:
        ingestor = StrandSensorIngestor(WindowPolicy(window_cutoff_ms=5000))
        dup = _make_frame(cable_id="NC-DUP", frame_ts_ms=1500, seq_no=9)
        batch = ingestor.ingest([dup, dup])
        self.assertEqual(batch.audit.active_count, 1)
        self.assertEqual(batch.audit.duplicate_dropped_count, 1)

    def test_sample_payload_loading_and_partition_helpers(self) -> None:
        sample_path = Path(__file__).resolve().parents[1] / "sample_data" / "north_pylon_span.json"
        cutoff_ms, cal_gen, frames = load_span_payload(sample_path)
        self.assertGreater(cutoff_ms, 0)
        self.assertEqual(cal_gen, 1)
        self.assertGreaterEqual(len(frames), 5)

        shards = partition_by_pylon(frames)
        self.assertIn("N-PYLON-01", shards)
        self.assertIn("N-PYLON-02", shards)
        slices = slice_micro_batches(frames, 2)
        self.assertEqual(sum(len(s) for s in slices), len(frames))

        with self.assertRaises(ValueError):
            build_frame_from_dict({"pylon_id": "N-01"})


if __name__ == "__main__":
    unittest.main()
