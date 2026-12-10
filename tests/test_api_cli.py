"""Unit tests for HTTP JSON API router, ephemeral server smoke test, and CLI subcommands."""

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import urlopen

from stay_cable_flux.cli import main as cli_main
from stay_cable_flux.http_api import BridgeApiRouter, create_http_server
from stay_cable_flux.pipeline import StayCablePipeline
from stay_cable_flux.span_invariance.service import generate_synthetic_span_frames


class TestApiAndCli(unittest.TestCase):
    def test_router_healthz_routes_and_calibrations(self) -> None:
        pipeline = StayCablePipeline(":memory:")
        try:
            router = BridgeApiRouter(pipeline)
            status_h, health = router.dispatch("GET", "/healthz")
            self.assertEqual(status_h, 200)
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["active_gen"], 1)

            status_r, routes = router.dispatch("GET", "/routes")
            self.assertEqual(status_r, 200)
            paths = {item["path"] for item in routes["routes"]}
            self.assertIn("/api/v1/cables/commit", paths)
            self.assertIn("/api/v1/cables/rollback", paths)
            self.assertIn("/api/v1/cables/retract", paths)

            status_c, cals = router.dispatch("GET", "/api/v1/cables/calibrations?limit=5")
            self.assertEqual(status_c, 200)
            self.assertEqual(cals["active_gen"], 1)
        finally:
            pipeline.close()

    def test_router_commit_retract_rollback_lifecycle(self) -> None:
        pipeline = StayCablePipeline(":memory:")
        try:
            router = BridgeApiRouter(pipeline)
            cutoff = 1733745600000
            frames = [
                f.to_dict()
                for f in generate_synthetic_span_frames(count=6, window_cutoff_ms=cutoff, calibration_gen=1, seed=7)
            ]
            body = json.dumps(
                {
                    "batch_key": "api-batch-01",
                    "window_cutoff_ms": cutoff,
                    "expected_gen": 1,
                    "pylon_id": "N-PYLON-01",
                    "frames": frames,
                }
            ).encode("utf-8")

            status_ok, commit_data = router.dispatch("POST", "/api/v1/cables/commit", body)
            self.assertEqual(status_ok, 200)
            self.assertEqual(commit_data["receipt"]["gen_version"], 2)

            # Stale expected_gen returns 409 Conflict
            stale_body = json.dumps(
                {
                    "batch_key": "api-batch-stale",
                    "window_cutoff_ms": cutoff,
                    "expected_gen": 1,
                    "frames": frames,
                }
            ).encode("utf-8")
            status_conflict, _ = router.dispatch("POST", "/api/v1/cables/commit", stale_body)
            self.assertEqual(status_conflict, 409)

            # Retract batch returns 200
            ret_body = json.dumps({"batch_key": "api-batch-01", "reason": "sensor_drift"}).encode("utf-8")
            status_ret, ret_data = router.dispatch("POST", "/api/v1/cables/retract", ret_body)
            self.assertEqual(status_ret, 200)
            self.assertEqual(ret_data["retract"]["active_count"], 0)

            # Roll back to gen 1 returns 200 with monotonic fence gen 4
            rb_body = json.dumps({"target_gen": 1, "reason": "reset_baseline"}).encode("utf-8")
            status_rb, rb_data = router.dispatch("POST", "/api/v1/cables/rollback", rb_body)
            self.assertEqual(status_rb, 200)
            self.assertEqual(rb_data["rollback"]["new_fence_gen"], 4)
        finally:
            pipeline.close()

    def test_router_error_codes_for_bad_requests_and_unknown_routes(self) -> None:
        pipeline = StayCablePipeline(":memory:")
        try:
            router = BridgeApiRouter(pipeline)
            s404, _ = router.dispatch("GET", "/api/v1/unknown")
            self.assertEqual(s404, 404)

            s400, _ = router.dispatch("POST", "/api/v1/cables/commit", b"{not-json")
            self.assertEqual(s400, 400)

            s_missing, _ = router.dispatch(
                "POST",
                "/api/v1/cables/rollback",
                json.dumps({"target_gen": 999}).encode("utf-8"),
            )
            self.assertEqual(s_missing, 404)
        finally:
            pipeline.close()

    def test_ephemeral_localhost_http_server_smoke(self) -> None:
        pipeline = StayCablePipeline(":memory:")
        server = create_http_server(host="127.0.0.1", port=0, pipeline=pipeline)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            pipeline.close()

    def test_cli_demo_command_outputs_valid_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["demo"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["command"], "demo")
        self.assertTrue(parsed["parity_passed"])

    def test_cli_bench_and_fault_replay_commands(self) -> None:
        bench_buf = io.StringIO()
        with redirect_stdout(bench_buf):
            bench_code = cli_main(["bench", "--items", "60", "--batches", "3"])
        self.assertEqual(bench_code, 0)
        bench_json = json.loads(bench_buf.getvalue())
        self.assertEqual(bench_json["command"], "bench")
        self.assertEqual(bench_json["batches"], 3)
        self.assertGreater(bench_json["throughput_items_per_sec"], 0.0)

        fault_buf = io.StringIO()
        with redirect_stdout(fault_buf):
            fault_code = cli_main(["fault-replay"])
        self.assertEqual(fault_code, 0)
        fault_json = json.loads(fault_buf.getvalue())
        self.assertTrue(fault_json["all_checks_passed"])
        self.assertTrue(fault_json["six_topology_parity"]["parity_passed"])


if __name__ == "__main__":
    unittest.main()
