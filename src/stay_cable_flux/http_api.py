"""Pure-stdlib ThreadingHTTPServer JSON API for stay-cable calibration and commits."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from stay_cable_flux.bridge_wal_repo.service import (
    CheckpointNotFoundError, IdempotencyConflictError, OptimisticConcurrencyError,
)
from stay_cable_flux.pipeline import StayCablePipeline
from stay_cable_flux.strand_sensor_in.service import FutureFrameLeakError
from stay_cable_flux.tension_grad_acc.service import StaleCalibrationGenError

ROUTE_CATALOG = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active generation probe"},
    {"method": "GET", "path": "/routes", "summary": "Available HTTP route catalog"},
    {"method": "GET", "path": "/api/v1/cables/calibrations", "summary": "List calibration checkpoints"},
    {"method": "POST", "path": "/api/v1/cables/commit", "summary": "Commit stay-cable micro-batch"},
    {"method": "POST", "path": "/api/v1/cables/rollback", "summary": "Roll back to earlier calibration"},
    {"method": "POST", "path": "/api/v1/cables/retract", "summary": "Retract committed strand batch"},
)


class BridgeApiRouter:
    """Framework-free JSON request dispatcher backed by StayCablePipeline."""

    def __init__(self, pipeline: StayCablePipeline) -> None:
        self._pipeline = pipeline

    @property
    def pipeline(self) -> StayCablePipeline:
        return self._pipeline

    def dispatch(self, method: str, raw_path: str, body_bytes: bytes = b"") -> tuple[int, dict[str, Any]]:
        """Route HTTP method and path to domain operations and return (status, payload)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                head = self._pipeline.active_checkpoint
                return int(HTTPStatus.OK), {
                    "status": "ok", "service": "stay-cable-flux",
                    "active_gen": head.gen_version, "state_digest": head.state_digest,
                }
            if verb == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {"routes": list(ROUTE_CATALOG)}
            if verb == "GET" and path == "/api/v1/cables/calibrations":
                limit = max(1, min(200, int(query.get("limit", ["25"])[0])))
                return int(HTTPStatus.OK), self._pipeline.list_calibrations(limit=limit)
            if verb == "POST" and path == "/api/v1/cables/commit":
                payload = self._decode_json(body_bytes)
                batch_key = str(payload.get("batch_key", "")).strip()
                if not batch_key or "window_cutoff_ms" not in payload or not isinstance(payload.get("frames"), list):
                    raise ValueError("batch_key, window_cutoff_ms, and frames[] are required")
                expected_gen = int(payload["expected_gen"]) if payload.get("expected_gen") is not None else None
                res = self._pipeline.commit_from_dicts(
                    batch_key, payload["frames"], int(payload["window_cutoff_ms"]),
                    expected_gen, str(payload.get("pylon_id", "ALL-PYLONS")),
                )
                return int(HTTPStatus.OK), res
            if verb == "POST" and path == "/api/v1/cables/rollback":
                payload = self._decode_json(body_bytes)
                if "target_gen" not in payload:
                    raise ValueError("target_gen is required")
                res = self._pipeline.rollback_calibration(int(payload["target_gen"]), str(payload.get("reason", "api_rollback")))
                return int(HTTPStatus.OK), res
            if verb == "POST" and path == "/api/v1/cables/retract":
                payload = self._decode_json(body_bytes)
                batch_key = str(payload.get("batch_key", "")).strip()
                if not batch_key:
                    raise ValueError("batch_key is required")
                res = self._pipeline.retract_committed_batch(batch_key, str(payload.get("reason", "api_retract")))
                return int(HTTPStatus.OK), res
            return int(HTTPStatus.NOT_FOUND), {"error": "not_found", "message": f"unsupported route {verb} {path}"}
        except (OptimisticConcurrencyError, IdempotencyConflictError, StaleCalibrationGenError) as exc:
            return int(HTTPStatus.CONFLICT), {"error": type(exc).__name__, "message": str(exc)}
        except CheckpointNotFoundError as exc:
            return int(HTTPStatus.NOT_FOUND), {"error": type(exc).__name__, "message": str(exc)}
        except (ValueError, TypeError, json.JSONDecodeError, FutureFrameLeakError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": type(exc).__name__, "message": str(exc)}

    @staticmethod
    def _decode_json(body_bytes: bytes) -> dict[str, Any]:
        if not body_bytes:
            raise ValueError("request body must be valid JSON object")
        parsed = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("request body must be a JSON object")
        return parsed


class BridgeHttpServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying a shared BridgeApiRouter instance."""

    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], router: BridgeApiRouter) -> None:
        self.router = router
        super().__init__(server_address, _BridgeRequestHandler)


class _BridgeRequestHandler(BaseHTTPRequestHandler):
    """Minimal JSON handler delegating all requests to BridgeApiRouter."""

    server: BridgeHttpServer

    def log_message(self, format: str, *args: object) -> None:
        return

    def _handle(self, method: str) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(length) if length > 0 else b""
        status_code, payload = self.server.router.dispatch(method, self.path, body)
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")


def create_http_server(
    host: str = "127.0.0.1", port: int = 8080, pipeline: StayCablePipeline | None = None,
) -> BridgeHttpServer:
    """Instantiate a ThreadingHTTPServer bound to the stay-cable pipeline."""
    return BridgeHttpServer((host, port), BridgeApiRouter(pipeline or StayCablePipeline()))
