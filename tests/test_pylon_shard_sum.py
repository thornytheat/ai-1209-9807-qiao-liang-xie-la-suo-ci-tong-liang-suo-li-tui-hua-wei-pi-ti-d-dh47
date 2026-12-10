"""Unit tests for pylon_shard_sum exact nanonewton accumulation and retraction."""

from __future__ import annotations

import random
import unittest

from stay_cable_flux.pylon_shard_sum.service import (
    PylonShardAccumulator,
    merge_pylon_states,
    retract_contribution_from_state,
)
from stay_cable_flux.strand_sensor_in.contracts import CoilFrame


def _cable_frame(
    pylon_id: str,
    cable_id: str,
    seq_no: int,
    tension_kn: float,
    coil_mv: float = 4820.123456,
    masked: bool = False,
    maintenance_flag: bool = False,
) -> CoilFrame:
    return CoilFrame(
        pylon_id=pylon_id,
        cable_id=cable_id,
        frame_ts_ms=10000 + seq_no,
        seq_no=seq_no,
        coil_mv=coil_mv,
        steel_temp_c=18.5,
        humidity_pct=62.0,
        age_years=7.0,
        tension_kn=tension_kn,
        baseline_tension_kn=5460.0,
        viv_rms_mm=5.0,
        confidence_logit=2.0,
        calibration_gen=1,
        masked=masked,
        maintenance_flag=maintenance_flag,
    )


class TestPylonShardSum(unittest.TestCase):
    def test_masked_and_padding_frames_zero_contribution(self) -> None:
        base_frames = [
            _cable_frame("N-PYLON-01", "NC-01", 1, 5410.125),
            _cable_frame("N-PYLON-02", "NC-02", 2, 5395.875),
        ]
        padded_frames = base_frames + [
            _cable_frame("PAD-01", "P-01", 91, 99999.0, masked=True),
            _cable_frame("PAD-02", "P-02", 92, 88888.0, maintenance_flag=True),
        ]

        acc_clean = PylonShardAccumulator()
        acc_clean.accumulate_batch("clean", base_frames)

        acc_padded = PylonShardAccumulator()
        acc_padded.accumulate_batch("padded", padded_frames)

        self.assertEqual(acc_clean.state, acc_padded.state)
        self.assertEqual(acc_clean.state.state_digest, acc_padded.state.state_digest)
        self.assertEqual(acc_padded.state.active_count, 2)

    def test_single_micro_full_and_shuffled_exact_digest_parity(self) -> None:
        frames = [
            _cable_frame("N-PYLON-01" if i % 2 == 0 else "S-PYLON-01", f"C-{i:02d}", i, 5400.0 + i * 0.1234567)
            for i in range(1, 15)
        ]

        full_acc = PylonShardAccumulator()
        full_acc.accumulate_batch("full", frames)

        single_acc = PylonShardAccumulator()
        for idx, frame in enumerate(frames):
            single_acc.accumulate_batch(f"s-{idx}", [frame])

        shuffled = list(frames)
        random.Random(99).shuffle(shuffled)
        micro_acc = PylonShardAccumulator()
        for start in range(0, len(shuffled), 3):
            micro_acc.accumulate_batch(f"m-{start}", shuffled[start : start + 3])

        self.assertEqual(full_acc.state.state_digest, single_acc.state.state_digest)
        self.assertEqual(full_acc.state.state_digest, micro_acc.state.state_digest)
        self.assertEqual(full_acc.state.tension_nn_ticks, micro_acc.state.tension_nn_ticks)

    def test_multi_pylon_shard_merge_associativity(self) -> None:
        north = [_cable_frame("N-PYLON", f"NC-{i}", i, 5412.333333 + i) for i in range(1, 5)]
        south = [_cable_frame("S-PYLON", f"SC-{i}", 10 + i, 5389.666667 + i) for i in range(1, 5)]

        acc_n = PylonShardAccumulator()
        acc_n.accumulate_batch("north", north)
        acc_s = PylonShardAccumulator()
        acc_s.accumulate_batch("south", south)

        merged_ns = merge_pylon_states([acc_n.state, acc_s.state])
        merged_sn = merge_pylon_states([acc_s.state, acc_n.state])

        combined = PylonShardAccumulator()
        combined.accumulate_batch("all", north + south)

        self.assertEqual(merged_ns.state_digest, merged_sn.state_digest)
        self.assertEqual(merged_ns.state_digest, combined.state.state_digest)

    def test_exact_retraction_leaves_zero_floating_residual(self) -> None:
        batch_a = [_cable_frame("N-PYLON", "NC-01", 1, 5411.111111)]
        batch_b = [_cable_frame("S-PYLON", "SC-02", 2, 5399.999999)]

        acc = PylonShardAccumulator()
        acc.accumulate_batch("a", batch_a)
        digest_after_a = acc.state.state_digest
        ticks_after_a = acc.state.tension_nn_ticks

        contrib_b = acc.accumulate_batch("b", batch_b)
        self.assertNotEqual(acc.state.state_digest, digest_after_a)

        acc.retract(contrib_b)
        self.assertEqual(acc.state.state_digest, digest_after_a)
        self.assertEqual(acc.state.tension_nn_ticks, ticks_after_a)
        self.assertEqual(acc.state.active_count, 1)

    def test_retraction_underflow_raises_value_error(self) -> None:
        acc = PylonShardAccumulator()
        contrib = acc.accumulate_batch("only", [_cable_frame("N-PYLON", "NC-01", 1, 5400.0)])
        acc.retract(contrib)
        with self.assertRaises(ValueError):
            retract_contribution_from_state(acc.state, contrib)

    def test_summarize_empty_and_weighted_loss(self) -> None:
        empty_acc = PylonShardAccumulator()
        empty_summary = empty_acc.summarize()
        self.assertEqual(empty_summary.active_count, 0)
        self.assertEqual(empty_summary.weighted_loss_ratio, 0.0)

        f1 = _cable_frame("N-PYLON", "NC-01", 1, 5405.4)
        f2 = _cable_frame("N-PYLON", "NC-02", 2, 5350.8)
        weights = {f1.canonical_key(): 0.75, f2.canonical_key(): 0.25}
        acc = PylonShardAccumulator()
        acc.accumulate_batch("w", [f1, f2], weights_by_key=weights)
        summary = acc.summarize()
        expected = 0.75 * f1.tension_loss_ratio() + 0.25 * f2.tension_loss_ratio()
        self.assertAlmostEqual(summary.weighted_loss_ratio, expected, places=7)


if __name__ == "__main__":
    unittest.main()
