"""
Domain models for Traffic1 educational road networks.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class Intersection:
    """Represents a junction or boundary terminal in a directed road network."""

    id: str
    label: str
    x: float
    y: float
    is_external: bool = False
    description: str = ""


@dataclass(frozen=True)
class RoadSegment:
    """Represents a directed road segment carrying either a known or unknown flow."""

    id: str
    name: str
    source: str
    target: str
    is_known: bool
    flow_variable: Optional[str] = None  # e.g., "x1", "x2" when unknown
    measured_flow: Optional[float] = None  # veh/hr when known
    unit: str = "veh/hr"


@dataclass(frozen=True)
class TrafficNetwork:
    """
    Container for a predefined educational traffic flow network.

    All dashboard and network statistics are computed dynamically from the
    intersections and road segments defined in this model.
    """

    id: str
    name: str
    subtitle: str
    description: str
    intersections: List[Intersection]
    road_segments: List[RoadSegment]
    educational_note: str = (
        "Predefined educational model based on flow conservation (inflow = outflow "
        "at each intersection). Not live sensor or real-time traffic data."
    )

    @property
    def internal_intersections(self) -> List[Intersection]:
        """Return actual road intersections (excluding external boundary terminals)."""
        return [node for node in self.intersections if not node.is_external]

    @property
    def num_intersections(self) -> int:
        return len(self.internal_intersections)

    @property
    def num_road_segments(self) -> int:
        return len(self.road_segments)

    @property
    def unknown_segments(self) -> List[RoadSegment]:
        return [seg for seg in self.road_segments if not seg.is_known]

    @property
    def known_segments(self) -> List[RoadSegment]:
        return [seg for seg in self.road_segments if seg.is_known]

    @property
    def num_unknown_flows(self) -> int:
        return len(self.unknown_segments)

    @property
    def num_measurements(self) -> int:
        return len(self.known_segments)

    def node_lookup(self) -> Dict[str, Intersection]:
        return {node.id: node for node in self.intersections}

    def unknown_variables(self) -> List[str]:
        return [
            seg.flow_variable
            for seg in self.unknown_segments
            if seg.flow_variable is not None
        ]

