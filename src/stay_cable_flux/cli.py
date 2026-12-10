"""Command-line interface for demo diagnostics, benchmarks, fault replay, and HTTP server."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time
import tracemalloc
from typing import Sequence

from stay_cable_flux.bridge_wal_repo.service import OptimisticConcurrencyError
from stay_cable_flux.http_api import create_http_server
from stay_cable_flux.pipeline import StayCablePipeline
from stay_cable_flux.span_invariance.service import generate_synthetic_span_frames
from stay_cable_flux.strand_sensor_in.contracts import CoilFrame
from stay_cable_flux.strand_sensor_in.service import load_span_payload
from stay_cable_flux.tension_grad_acc.service import StaleCalibrationGenError


def _default_sample_frames() -> tuple[int, list[CoilFrame]]:
    repo_root = Path(__file__).resolve().parents[2]
    north_path = repo_root / "sample_data" / "north_pylon_span.json"
    south_path = repo_root / "sample_data" / "south_pylon_span.json"
    if north_path.is_file() and south_path.is_file():
        cn, _, fn = load_span_payload(north_path)
        cs, _, fs = load_span_payload(south_path)
        return min(cn, cs), fn + fs
    cutoff = 1733745600000
    return cutoff, generate_synthetic_span_frames(18, cutoff, 1)


def run_demo() -> dict[str, object]:
    """Execute end-to-end sample stay-cable commit and six-topology parity probe."""
    cutoff_ms, frames = _default_sample_frames()
    pipeline = StayCablePipeline(":memory:")
    try:
        parity, memory = pipeline.run_invariance_audit(frames, cutoff_ms)
        commit_res = pipeline.commit_span_batch("demo-span-001", frames, cutoff_ms, 1, "BRIDGE-MAIN")
        return {
            "command": "demo", "parity_passed": parity.parity_passed,
            "max_weight_abs_diff": parity.max_weight_abs_diff,
            "memory_within_linear_bound": memory.within_linear_bound,
            "commit": commit_res, "calibrations": pipeline.list_calibrations(5),
        }
    finally:
        pipeline.close()


def run_bench(items: int = 360, batches: int = 12) -> dict[str, object]:
    """Benchmark micro-batch ingestion, normalization, fencing, and WAL commit throughput."""
    if items <= 0 or batches <= 0:
        raise ValueError("items and batches must be positive integers")
    per_batch = max(1, items // batches)
    cutoff_ms = 1733745600000
    latencies_ms: list[float] = []
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()

    pipeline = StayCablePipeline(":memory:")
    t_start = time.perf_counter()
    processed = 0
    try:
        for idx in range(batches):
            head_gen = pipeline.active_checkpoint.gen_version
            batch = generate_synthetic_span_frames(per_batch, cutoff_ms, head_gen, 9807 + idx)
            t0 = time.perf_counter()
            pipeline.commit_span_batch(f"bench-{idx:04d}", batch, cutoff_ms, head_gen, f"PYLON-{idx % 4}")
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            processed += len(batch)
    finally:
        total_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        final_gen = pipeline.active_checkpoint.gen_version
        pipeline.close()

    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, max(0, int(len(sorted_lat) * 0.95) - 1))
    return {
        "command": "bench", "items": processed, "batches": batches, "final_gen": final_gen,
        "elapsed_ms": round(total_ms, 3),
        "throughput_items_per_sec": round(processed / max(total_ms / 1000.0, 1e-6), 2),
        "median_ms": round(statistics.median(sorted_lat), 3),
        "p95_ms": round(sorted_lat[p95_idx], 3),
        "peak_memory_kb": round(peak_bytes / 1024.0, 2),
    }


def run_fault_replay() -> dict[str, object]:
    """Replay parity, stale-generation, idempotency, late-retraction, and rollback faults."""
    cutoff_ms, base_frames = _default_sample_frames()
    pipeline = StayCablePipeline(":memory:")
    try:
        parity, memory = pipeline.run_invariance_audit(base_frames, cutoff_ms)
        res1 = pipeline.commit_span_batch("fault-b1", base_frames, cutoff_ms, 1)
        gen_b1 = int(res1["receipt"]["gen_version"])
        replay = pipeline.commit_span_batch("fault-b1", base_frames, cutoff_ms, 1)
        idempotent_ok = bool(replay["receipt"]["deduplicated"])

        frames_g2 = generate_synthetic_span_frames(8, cutoff_ms, gen_b1, 9901)
        res2 = pipeline.commit_span_batch("fault-b2", frames_g2, cutoff_ms, gen_b1)
        gen_b2 = int(res2["receipt"]["gen_version"])

        stale_rejected = False
        try:
            pipeline.commit_span_batch("fault-stale", base_frames, cutoff_ms, 1)
        except (OptimisticConcurrencyError, StaleCalibrationGenError):
            stale_rejected = True

        ret = pipeline.retract_committed_batch("fault-b2", "late_coil_drift")
        retract_ok = ret["retract"]["active_count"] == res1["receipt"]["active_count"]

        rb = pipeline.rollback_calibration(gen_b1, "verify_fence")
        fence_gen = int(rb["rollback"]["new_fence_gen"])
        post_rb_rejected = False
        try:
            pipeline.commit_span_batch("fault-post-rb-stale", frames_g2, cutoff_ms, gen_b2)
        except (OptimisticConcurrencyError, StaleCalibrationGenError):
            post_rb_rejected = True

        all_ok = (
            parity.parity_passed and memory.within_linear_bound and idempotent_ok
            and stale_rejected and retract_ok and fence_gen > gen_b2 and post_rb_rejected
        )
        return {
            "command": "fault-replay", "all_checks_passed": all_ok,
            "six_topology_parity": parity.to_dict(), "memory_probe": memory.to_dict(),
            "fault_checks": {
                "idempotent_dedupe_ok": idempotent_ok, "stale_worker_rejected": stale_rejected,
                "late_retraction_exact": retract_ok, "rollback_monotonic_fence_gen": fence_gen,
                "post_rollback_stale_rejected": post_rb_rejected,
            },
        }
    finally:
        pipeline.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stay-cable-flux", description="Stay-cable flux alignment CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run sample bridge span commit and parity diagnostics")
    bp = sub.add_parser("bench", help="Benchmark micro-batch throughput and peak memory")
    bp.add_argument("--items", type=int, default=360)
    bp.add_argument("--batches", type=int, default=12)
    sub.add_parser("fault-replay", help="Verify six-topology parity and fault-isolation scenarios")
    sp = sub.add_parser("serve", help="Start pure-stdlib ThreadingHTTPServer JSON API")
    sp.add_argument("--host", default="0.0.0.0")
    sp.add_argument("--port", type=int, default=8080)
    sp.add_argument("--db", default=os.environ.get("STAY_CABLE_DB_PATH", ":memory:"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        print(json.dumps(run_demo(), indent=2, ensure_ascii=False))
        return 0
    if args.command == "bench":
        print(json.dumps(run_bench(args.items, args.batches), indent=2, ensure_ascii=False))
        return 0
    if args.command == "fault-replay":
        res = run_fault_replay()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["all_checks_passed"] else 1
    if args.command == "serve":
        pipeline = StayCablePipeline(db_path=args.db)
        server = create_http_server(host=args.host, port=args.port, pipeline=pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
