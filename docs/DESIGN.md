# Stay-Cable Flux Engineering Design

## 1. Problem Context

Long-span cable-stayed bridges monitor strand tension using magneto-elastic (EM) coil sensors distributed across multiple pylons. Field telemetry arrives in irregular bursts across network shards, interleaved with maintenance-mode zeroed channels, padding rows, extreme vortex-induced vibration (VIV) gust bursts, and occasional late or faulty pylon deliveries.

A naive floating-point training and aggregation pipeline drifts whenever micro-batch sizes change, frames arrive out of order, pylons are sharded differently, or baseline voltage offsets are large relative to micro-strain variations. This project aligns every reduction stage so that single-item, micro-batch, full-batch, shuffled, multi-pylon, and padded execution schedules yield identical calibration digests and model updates.

## 2. Subpackage Dependency Graph

All seven subpackages under `src/stay_cable_flux/` communicate strictly through public facades (`__init__.py`, `contracts.py`, `service.py`) in an acyclic graph:

```text
strand_sensor_in
    ├──> magneto_cal_norm
    │       ├──> pylon_shard_sum ──────────────┐
    │       └──> gust_cable_fence ─────────────┤
    │                                          ▼
    └──────────────────────────────────> tension_grad_acc
                                               │
                                               ▼
                                         bridge_wal_repo

span_invariance ──> (strand_sensor_in, magneto_cal_norm, pylon_shard_sum, gust_cable_fence, tension_grad_acc)
pipeline.py     ──> coordinates all seven subpackages
```

## 3. Core Numerical & Concurrency Guarantees

### 3.1 Causal Window Cutoff & Zero-Contribution Masking
- `StrandSensorIngestor` enforces `frame_ts_ms <= window_cutoff_ms` (plus optional lookback lower bound) so future telemetry never leaks into an active calibration window.
- Rows flagged with `masked=True`, `maintenance_flag=True`, non-finite channels, or coil sentinel floor values are isolated into an audit list and contribute zero active count, zero moment weight, zero nanonewton ticks, and zero gradient terms.
- Active frames are deduplicated and ordered by canonical tuple `(pylon_id, cable_id, frame_ts_ms, seq_no)`.

### 3.2 Shift-Safe Exact Moments & Overflow-Safe Weighting
- `MagnetoCalNormalizer` quantizes thermally compensated coil voltage, steel temperature, humidity, and relative tension loss into arbitrary-precision integer ticks (`1e9` scale).
- Exact integer sums `N * sum(x^2) - (sum(x))^2` eliminate catastrophic cancellation even when baseline channels carry offsets near `1e9`, while remaining strictly associative and commutative across arbitrary shard merges.
- Empty buckets and constant channels (`variance <= 1e-12`) are flagged `degenerate=True` and standardize safely to `0.0`.
- `GustCableFence` and `MagnetoCalNormalizer` shift confidence logits by the global shard maximum prior to exponentiation, using an associative `(count, max_logit, scaled_exp_sum)` normalizer state so extreme positive or negative logits (`±1e4`) never overflow or underflow.

### 3.3 Exact Nanonewton Accumulation & Micro-Batch Gradient Parity
- `PylonShardAccumulator` represents tension, baseline tension, flux, and weighted loss sums in integer nanonewton ticks (`1e9`). Merging shards in any order yields identical ticks and identical SHA-256 `state_digest`. Retracting a committed `ShardContribution` subtracts exact integer ticks with zero floating-point residual.
- `TensionGradientAccumulator` accumulates per-sample weighted squared-error gradients in exact integer ticks (`1e9`) across micro-batches. Global L2 norm clipping (`max_grad_norm`) and fatigue-decay learning-rate updates occur strictly once during `finalize_step()`, preserving exact micro-batch versus full-batch equivalence.

### 3.4 SQLite WAL Optimistic Concurrency & Rollback Fencing
- `BridgeWalRepository` initializes SQLite in WAL mode (`PRAGMA journal_mode=WAL`) and wraps mutations in explicit `BEGIN IMMEDIATE` transactions.
- Commits enforce idempotency on `batch_key` (returning `deduplicated=True` on matching `payload_hash`, raising conflict on hash mismatch) and verify `expected_gen == active_gen`.
- Retractions and rollbacks advance `gen_version` monotonically (`max_gen + 1`). Downstream `PylonShardAccumulator` and `TensionGradientAccumulator` instances reset from the new fence generation, isolating any stale workers holding pre-rollback generation identifiers.

## 4. Phase-2 Roadmap Gaps

1. **Per-Cable Hysteresis State**: Current normalization assumes memoryless thermal permeability compensation; phase-2 can add per-cable loading/unloading hysteresis tracking in `magneto_cal_norm`.
2. **Adaptive VIV Spectral Filtering**: Current `gust_cable_fence` screens scalar RMS displacement; phase-2 can incorporate modal frequency bands from high-rate accelerometers.
3. **Multi-Bridge Partitioned WAL Shards**: Current `bridge_wal_repo` stores one bridge span per SQLite file; phase-2 can add bridge-id partitioning and periodic snapshot export.
