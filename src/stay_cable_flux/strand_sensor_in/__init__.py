"""Stay-cable magneto-elastic coil frame ingestion and causal window filtering."""

from stay_cable_flux.strand_sensor_in.contracts import (
    SENTINEL_COIL_FLOOR_MV, CanonicalBatch, CoilFrame, IngestionAudit, WindowPolicy,
)
from stay_cable_flux.strand_sensor_in.service import (
    FutureFrameLeakError, StrandSensorIngestor, build_frame_from_dict,
    load_span_payload, partition_by_pylon, slice_micro_batches,
)

__all__ = [
    "SENTINEL_COIL_FLOOR_MV", "CanonicalBatch", "CoilFrame", "FutureFrameLeakError",
    "IngestionAudit", "StrandSensorIngestor", "WindowPolicy",
    "build_frame_from_dict", "load_span_payload", "partition_by_pylon", "slice_micro_batches",
]
