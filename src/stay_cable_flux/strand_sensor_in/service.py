"""Causal ingestion, mask isolation, and canonical ordering for stay-cable coils."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from stay_cable_flux.strand_sensor_in.contracts import (
    CanonicalBatch, CoilFrame, IngestionAudit, WindowPolicy,
)

REQUIRED_FRAME_KEYS = (
    "pylon_id", "cable_id", "frame_ts_ms", "seq_no", "coil_mv", "steel_temp_c",
    "humidity_pct", "age_years", "tension_kn", "baseline_tension_kn",
    "viv_rms_mm", "confidence_logit", "calibration_gen",
)


class FutureFrameLeakError(ValueError):
    """Raised in strict causal mode when a frame timestamp exceeds window cutoff."""


def build_frame_from_dict(record: Mapping[str, object]) -> CoilFrame:
    """Parse a raw dictionary payload into an immutable CoilFrame."""
    missing = [key for key in REQUIRED_FRAME_KEYS if key not in record]
    if missing:
        raise ValueError(f"missing sensor fields: {', '.join(missing)}")
    pylon_id = str(record["pylon_id"]).strip()
    cable_id = str(record["cable_id"]).strip()
    if not pylon_id or not cable_id:
        raise ValueError("pylon_id and cable_id must be non-empty strings")
    return CoilFrame(
        pylon_id=pylon_id, cable_id=cable_id,
        frame_ts_ms=int(record["frame_ts_ms"]), seq_no=int(record["seq_no"]),
        coil_mv=float(record["coil_mv"]), steel_temp_c=float(record["steel_temp_c"]),
        humidity_pct=float(record["humidity_pct"]), age_years=float(record["age_years"]),
        tension_kn=float(record["tension_kn"]), baseline_tension_kn=float(record["baseline_tension_kn"]),
        viv_rms_mm=float(record["viv_rms_mm"]), confidence_logit=float(record["confidence_logit"]),
        calibration_gen=int(record["calibration_gen"]),
        masked=bool(record.get("masked", False)), maintenance_flag=bool(record.get("maintenance_flag", False)),
    )


def load_span_payload(path: str | Path) -> tuple[int, int, list[CoilFrame]]:
    """Load sample span JSON file into (window_cutoff_ms, calibration_gen, frames)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    frames = [build_frame_from_dict(item) for item in raw.get("frames", [])]
    return int(raw["window_cutoff_ms"]), int(raw.get("calibration_gen", 1)), frames


def compute_canonical_digest(frames: Sequence[CoilFrame]) -> str:
    """Compute order-independent digest over canonically sorted active frames."""
    hasher = hashlib.sha256()
    for f in sorted(frames, key=lambda item: item.canonical_key()):
        payload = (
            f"{f.pylon_id}|{f.cable_id}|{f.frame_ts_ms}|{f.seq_no}|"
            f"{round(f.coil_mv * 1_000_000)}|{round(f.steel_temp_c * 1_000_000)}|"
            f"{round(f.humidity_pct * 1_000_000)}|{round(f.age_years * 1_000_000)}|"
            f"{round(f.tension_kn * 1_000_000)}|{round(f.baseline_tension_kn * 1_000_000)}|"
            f"{round(f.viv_rms_mm * 1_000_000)}|{round(f.confidence_logit * 1_000_000)}|"
            f"{f.calibration_gen}\n"
        )
        hasher.update(payload.encode("utf-8"))
    return hasher.hexdigest()


def partition_by_pylon(frames: Iterable[CoilFrame]) -> dict[str, list[CoilFrame]]:
    """Split frames into pylon-keyed shards sorted by pylon identifier."""
    buckets: dict[str, list[CoilFrame]] = {}
    for frame in frames:
        buckets.setdefault(frame.pylon_id, []).append(frame)
    return {
        pid: sorted(items, key=lambda item: item.canonical_key())
        for pid, items in sorted(buckets.items())
    }


def slice_micro_batches(frames: Sequence[CoilFrame], batch_size: int) -> list[list[CoilFrame]]:
    """Slice a sequence of frames into contiguous micro-batches of size batch_size."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return [list(frames[i : i + batch_size]) for i in range(0, len(frames), batch_size)]


class StrandSensorIngestor:
    """Validates causal monitoring cutoffs, isolates masked rows, and orders frames."""

    def __init__(self, policy: WindowPolicy) -> None:
        policy.validate()
        self._policy = policy

    @property
    def policy(self) -> WindowPolicy:
        return self._policy

    def classify_isolation_reason(self, frame: CoilFrame) -> str | None:
        """Return isolation reason if frame should contribute zero weight, else None."""
        if frame.masked:
            return "masked"
        if frame.maintenance_flag:
            return "maintenance"
        if not frame.has_finite_channels() or frame.coil_mv <= self._policy.sentinel_coil_floor_mv:
            return "sentinel"
        if frame.baseline_tension_kn <= 0.0 or frame.tension_kn < 0.0 or frame.viv_rms_mm < 0.0:
            return "sentinel"
        if not (self._policy.min_steel_temp_c <= frame.steel_temp_c <= self._policy.max_steel_temp_c):
            return "sentinel"
        return None

    def is_within_causal_window(self, frame: CoilFrame) -> tuple[bool, str | None]:
        """Check whether frame timestamp obeys causal cutoff and optional lookback."""
        if frame.frame_ts_ms > self._policy.window_cutoff_ms:
            return False, "future"
        if self._policy.window_lookback_ms is not None:
            if frame.frame_ts_ms < self._policy.window_cutoff_ms - self._policy.window_lookback_ms:
                return False, "expired"
        return True, None

    def ingest(self, frames: Iterable[CoilFrame]) -> CanonicalBatch:
        """Filter, deduplicate, isolate, and canonically order incoming coil frames."""
        raw_list = list(frames)
        active: list[CoilFrame] = []
        isolated: list[CoilFrame] = []
        future_list: list[CoilFrame] = []
        seen_keys: set[tuple[str, str, int, int]] = set()
        counts = {"future": 0, "expired": 0, "masked": 0, "maintenance": 0, "sentinel": 0, "dup": 0}

        for frame in sorted(raw_list, key=lambda item: item.canonical_key()):
            key = frame.canonical_key()
            if key in seen_keys:
                counts["dup"] += 1
                continue
            seen_keys.add(key)

            within, window_reason = self.is_within_causal_window(frame)
            if not within:
                if window_reason == "future":
                    counts["future"] += 1
                    future_list.append(frame)
                    if self._policy.strict_reject_future:
                        raise FutureFrameLeakError(
                            f"frame {frame.pylon_id}/{frame.cable_id} at {frame.frame_ts_ms} "
                            f"exceeds cutoff {self._policy.window_cutoff_ms}"
                        )
                else:
                    counts["expired"] += 1
                continue

            iso_reason = self.classify_isolation_reason(frame)
            if iso_reason is not None:
                isolated.append(frame)
                counts[iso_reason] += 1
                continue
            active.append(frame)

        audit = IngestionAudit(
            len(raw_list), len(active), counts["future"], counts["expired"],
            counts["masked"], counts["maintenance"], counts["sentinel"], counts["dup"],
        )
        return CanonicalBatch(
            self._policy.window_cutoff_ms, tuple(active), tuple(isolated),
            tuple(future_list), audit, compute_canonical_digest(active),
        )

    def inject_padding_frames(
        self, frames: Sequence[CoilFrame], padding_count: int = 3, include_future: bool = True,
    ) -> list[CoilFrame]:
        """Build a padded copy containing masked, maintenance, sentinel, and future rows."""
        result = list(frames)
        base_ts = self._policy.window_cutoff_ms - 1000
        for idx in range(padding_count):
            result.append(
                CoilFrame(
                    "PAD-PYLON", f"PAD-{idx:02d}", base_ts + idx, 9000 + idx,
                    -9999.0 if idx % 3 == 2 else 0.0, 20.0, 50.0, 0.0, 0.0, 5400.0,
                    0.0, 50.0, 1, masked=(idx % 3 == 0), maintenance_flag=(idx % 3 == 1),
                )
            )
        if include_future:
            result.append(
                CoilFrame(
                    "FUTURE-PYLON", "FUT-01", self._policy.window_cutoff_ms + 5000, 9999,
                    9999.0, 40.0, 90.0, 15.0, 1200.0, 5400.0, 2.0, 10.0, 1,
                )
            )
        return result
