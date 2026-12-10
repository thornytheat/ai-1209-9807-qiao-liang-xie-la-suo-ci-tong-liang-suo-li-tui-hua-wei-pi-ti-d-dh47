> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Stay-Cable Flux Tension Degradation Engine (`stay_cable_flux`)

Python 3.11 standard-library engine for cable-stayed bridge magneto-elastic coil telemetry, micro-batch tension-degradation gradient accumulation, and schedule-invariant state alignment across bridge pylons.

## Quickstart & Local Verification

This repository requires only Python 3.11+ with zero third-party packages.

Run the full unit test suite locally:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

Or with `pytest` when available in your environment:

```bash
pytest -q
```

Run built-in CLI diagnostics, throughput benchmark, and fault-isolation replay:

```bash
PYTHONPATH=src python3 -m stay_cable_flux.cli demo
PYTHONPATH=src python3 -m stay_cable_flux.cli bench --items 360 --batches 12
PYTHONPATH=src python3 -m stay_cable_flux.cli fault-replay
```

Start the local JSON HTTP server directly with Python:

```bash
PYTHONPATH=src python3 -m stay_cable_flux.cli serve --host 127.0.0.1 --port 8080
```

## Architecture & Subpackages

The package `src/stay_cable_flux/` is organized into seven physically isolated subpackages forming a strict acyclic dependency graph:

- `strand_sensor_in`: Magneto-elastic coil frame ingestion, causal monitoring window cutoff, maintenance/padding/sentinel zero-contribution isolation, and canonical pylon-cable ordering.
- `magneto_cal_norm`: Thermal permeability compensation, shifted fixed-point centered-moment normalization resistant to large-offset cancellation, zero-variance and empty-bucket guards, and overflow-safe gust weighting.
- `pylon_shard_sum`: Integer nanonewton-scaled (`1e9`) commutative pylon accumulator providing exact digest parity across arbitrary batch sizes/shuffles/shards and exact zero-residual retraction subtraction.
- `gust_cable_fence`: Vortex-induced vibration (VIV) outlier attenuation and quarantine gate, associative max-shifted extreme confidence weight normalization, and stale calibration generation rejection.
- `tension_grad_acc`: Micro-batch tension-loss model gradient accumulation in exact integer ticks, global step-end L2 norm clipping, fatigue decay learning-rate schedule, and calibration-generation fencing.
- `bridge_wal_repo`: SQLite WAL checkpoint ledger (`cable_calibrations`, `pylon_commits`, `retracted_strands`) with `BEGIN IMMEDIATE` optimistic concurrency, idempotent commit keys, late-strand retraction, and monotonic rollback fencing.
- `span_invariance`: Six-topology parity verifier (`full`, `single`, `micro`, `shuffled`, `multi_pylon`, `padded`) and `tracemalloc` streaming linear-memory probe.

See [docs/DESIGN.md](docs/DESIGN.md) and [docs/SPEC.md](docs/SPEC.md) for detailed architecture and contract specifications.

## HTTP API Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/healthz` | Service liveness and active calibration generation digest |
| `GET` | `/routes` | JSON catalog of supported endpoints |
| `GET` | `/api/v1/cables/calibrations` | Query active head and calibration history (`?limit=25`) |
| `POST` | `/api/v1/cables/commit` | Run causal ingestion, normalization, fencing, gradients, and WAL commit |
| `POST` | `/api/v1/cables/retract` | Retract a committed batch exactly and advance the fence generation |
| `POST` | `/api/v1/cables/rollback` | Restore an earlier calibration generation under a fresh monotonic fence |

## Phase-2 Extension Points

1. **Seasonal Nonlinear Thermal Curves**: Extend `magneto_cal_norm` from linear steel-temperature compensation to piecewise spline permeability curves fitted per cable alloy lot.
2. **Multi-Span Coupled Wind Correlation**: Add cross-pylon gust coherence features in `gust_cable_fence` to distinguish localized vortex resonance from bridge-wide typhoon loading.
3. **Checkpoint Log Compaction**: Add background WAL checkpoint pruning and archival snapshots in `bridge_wal_repo` for multi-year monitoring deployments.

## Optional Docker Deployment

If you prefer running the HTTP API inside a container on host port `18426`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18426/healthz
docker compose down
```
