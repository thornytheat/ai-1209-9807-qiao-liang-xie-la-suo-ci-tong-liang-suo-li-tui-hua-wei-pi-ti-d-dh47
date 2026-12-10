# Stay-Cable Flux Data & Interface Specification

## 1. Sensor Frame Contract (`CoilFrame`)

Each incoming JSON record in `frames` must provide:

| Field | Type | Constraints / Semantics |
| --- | --- | --- |
| `pylon_id` | `str` | Non-empty bridge pylon identifier (e.g. `N-PYLON-01`) |
| `cable_id` | `str` | Non-empty stay-cable identifier (e.g. `NC-01`) |
| `frame_ts_ms` | `int` | Event timestamp in epoch milliseconds; must be `<= window_cutoff_ms` |
| `seq_no` | `int` | Monotonic frame sequence number for tie-breaking |
| `coil_mv` | `float` | Magneto-elastic coil voltage in mV; `<= -9000.0` treated as sentinel |
| `steel_temp_c` | `float` | Cable steel temperature in Celsius within `[-60.0, 110.0]` |
| `humidity_pct` | `float` | Ambient relative humidity percentage |
| `age_years` | `float` | Cable service age in years |
| `tension_kn` | `float` | Measured axial tension in kN (`>= 0.0`) |
| `baseline_tension_kn` | `float` | Nominal design tension in kN (`> 0.0`) |
| `viv_rms_mm` | `float` | Vortex-induced vibration RMS amplitude in mm (`>= 0.0`) |
| `confidence_logit` | `float` | Sensor quality log-confidence score |
| `calibration_gen` | `int` | Calibration generation bound to the telemetry producer |
| `masked` | `bool` | Optional padding/mask flag (default `false`) |
| `maintenance_flag` | `bool` | Optional maintenance isolation flag (default `false`) |

## 2. SQLite WAL Schema (`bridge_wal_repo`)

- `cable_calibrations`:
  - `gen_version INTEGER PRIMARY KEY`
  - `parent_version INTEGER NOT NULL`
  - `weights_json TEXT NOT NULL` (serialized `DegradationModelState`)
  - `accumulator_json TEXT NOT NULL` (serialized `PylonAccumulatorState`)
  - `state_digest TEXT NOT NULL`
  - `status TEXT NOT NULL` (`ACTIVE` or `ROLLED_BACK`)
  - `reason TEXT NOT NULL`
  - `created_ts_ms INTEGER NOT NULL`
- `pylon_commits`:
  - `batch_key TEXT PRIMARY KEY`
  - `pylon_id TEXT NOT NULL`
  - `gen_version INTEGER NOT NULL`
  - `active_count INTEGER NOT NULL`
  - `contribution_json TEXT NOT NULL`
  - `grad_ticks_json TEXT NOT NULL`
  - `payload_hash TEXT NOT NULL`
  - `retracted INTEGER NOT NULL DEFAULT 0`
  - `committed_ts_ms INTEGER NOT NULL`
- `retracted_strands`:
  - `retract_id TEXT PRIMARY KEY`
  - `batch_key TEXT NOT NULL`
  - `reason TEXT NOT NULL`
  - `new_gen_version INTEGER NOT NULL`
  - `retracted_ts_ms INTEGER NOT NULL`

## 3. HTTP JSON API Specification

### `GET /healthz`
Returns `200 OK` with `{"status": "ok", "service": "stay-cable-flux", "active_gen": <int>, "state_digest": "<hex>"}`.

### `GET /routes`
Returns `200 OK` with `{"routes": [...]}` listing all HTTP endpoints.

### `GET /api/v1/cables/calibrations?limit=25`
Returns `200 OK` with `active_gen`, `active_digest`, and descending `calibrations` history.

### `POST /api/v1/cables/commit`
Request JSON:
```json
{
  "batch_key": "north-2026-001",
  "window_cutoff_ms": 1733745600000,
  "expected_gen": 1,
  "pylon_id": "N-PYLON-01",
  "frames": []
}
```
Responses:
- `200 OK`: Commit receipt (`gen_version`, `deduplicated`, `state_digest`), ingestion audit, moments, updated model state, and reduced tension summary.
- `400 Bad Request`: Malformed JSON, missing required fields, or invalid frame values.
- `409 Conflict`: Stale `expected_gen`, stale frame `calibration_gen`, or `batch_key` payload-hash conflict.

### `POST /api/v1/cables/retract`
Request JSON: `{"batch_key": "north-2026-001", "reason": "late_coil_fault"}`.
Returns `200 OK` with retraction receipt and updated head, or `404 Not Found` if `batch_key` is unknown.

### `POST /api/v1/cables/rollback`
Request JSON: `{"target_gen": 1, "reason": "operator_reset"}`.
Returns `200 OK` with `new_fence_gen`, `invalidated_versions`, and `restored_digest`, or `404 Not Found` if `target_gen` does not exist.

## 4. CLI Specification (`python3 -m stay_cable_flux.cli`)

- `demo`: Loads `sample_data/` spans, verifies six-topology parity and linear memory profile, commits one batch, and prints JSON diagnostics.
- `bench --items <N> --batches <B>`: Measures micro-batch throughput, median/p95 latency in milliseconds, and `tracemalloc` peak memory in KB.
- `fault-replay`: Replays six-topology parity, idempotent dedupe, stale worker rejection, exact retraction, and post-rollback generation fencing; exits `0` when `all_checks_passed` is `true`.
- `serve --host <HOST> --port <PORT> [--db <PATH>]`: Runs `ThreadingHTTPServer`.

## 5. Deferred Phase-2 Contract Extensions

1. **Streaming NDJSON Batch Ingest**: Add chunked newline-delimited frame ingestion for edge PLC gateways.
2. **Signed Telemetry Digests**: Add optional HMAC-SHA256 verification headers on `/api/v1/cables/commit` payloads.
