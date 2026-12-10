"""Multi-topology batch invariance probe and tracemalloc linear memory baseline."""

from stay_cable_flux.span_invariance.contracts import (
    MemoryProbeReport, TopologyOutcome, TopologyParityReport,
)
from stay_cable_flux.span_invariance.service import (
    SpanInvarianceProbe, generate_synthetic_span_frames,
)

__all__ = [
    "MemoryProbeReport", "SpanInvarianceProbe", "TopologyOutcome",
    "TopologyParityReport", "generate_synthetic_span_frames",
]
