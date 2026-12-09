"""
Matrix construction and formatting utilities for AX = B traffic models.
"""

from dataclasses import dataclass
from typing import List, Optional
import numpy as np

from core.traffic_model import TrafficNetwork


def matrix_to_text(matrix: np.ndarray) -> str:
    """Format a 2D NumPy matrix into clean multiline editable text."""
    return "\n".join(
        " ".join(f"{int(round(v))}" if np.isclose(v, round(v)) else f"{v:g}" for v in row)
        for row in matrix
    )


def vector_to_text(vec: np.ndarray) -> str:
    """Format a 1D NumPy vector into clean newline-separated editable text."""
    return "\n".join(
        f"{int(round(v))}" if np.isclose(v, round(v)) else f"{v:g}"
        for v in vec
    )


@dataclass
class LinearSystemModel:
    """Represents a formulated linear system AX = B with academic metadata."""

    title: str
    subtitle: str
    source_label: str
    matrix_a: np.ndarray
    vector_b: np.ndarray
    variables: List[str]
    equation_labels: List[str]
    is_homogeneous: bool
    notes: str = ""
    expected_reference_note: Optional[str] = None

    @property
    def num_equations(self) -> int:
        return int(self.matrix_a.shape[0])

    @property
    def num_unknowns(self) -> int:
        return int(self.matrix_a.shape[1])

    @property
    def system_type_label(self) -> str:
        return "Homogeneous (AX = 0)" if self.is_homogeneous else "Non-Homogeneous (AX = B)"

    def format_equations(self) -> List[str]:
        """Generate human-readable linear equations for each row of AX = B."""
        equations: List[str] = []
        for row_idx in range(self.num_equations):
            terms: List[str] = []
            for col_idx in range(self.num_unknowns):
                coeff = float(self.matrix_a[row_idx, col_idx])
                var = self.variables[col_idx] if col_idx < len(self.variables) else f"x{col_idx + 1}"
                if np.isclose(coeff, 0.0):
                    continue
                abs_coeff = abs(coeff)
                coeff_str = "" if np.isclose(abs_coeff, 1.0) else f"{abs_coeff:g}*"
                if not terms:
                    sign = "-" if coeff < 0 else ""
                    terms.append(f"{sign}{coeff_str}{var}")
                else:
                    sign = " - " if coeff < 0 else " + "
                    terms.append(f"{sign}{coeff_str}{var}")

            lhs = "".join(terms) if terms else "0"
            rhs = f"{float(self.vector_b[row_idx]):g}"
            equations.append(f"{lhs} = {rhs}")
        return equations


def build_linear_system(
    matrix_a: np.ndarray,
    vector_b: np.ndarray,
    variables: Optional[List[str]] = None,
    title: str = "Custom Linear System Model",
    subtitle: str = "User-defined AX = B constraint system",
    source_label: str = "Custom Matrix Input",
    equation_labels: Optional[List[str]] = None,
    notes: str = "",
    expected_reference_note: Optional[str] = None,
) -> LinearSystemModel:
    """Build a LinearSystemModel from validated NumPy arrays."""
    m, n = matrix_a.shape
    resolved_vars = variables if variables and len(variables) == n else [f"x{i + 1}" for i in range(n)]
    resolved_eqs = (
        equation_labels
        if equation_labels and len(equation_labels) == m
        else [f"Eq {i + 1}" for i in range(m)]
    )
    is_homogeneous = bool(np.allclose(vector_b, 0.0))

    return LinearSystemModel(
        title=title,
        subtitle=subtitle,
        source_label=source_label,
        matrix_a=matrix_a.astype(float),
        vector_b=vector_b.astype(float),
        variables=resolved_vars,
        equation_labels=resolved_eqs,
        is_homogeneous=is_homogeneous,
        notes=notes,
        expected_reference_note=expected_reference_note,
    )


def build_network_conservation_system(network: TrafficNetwork) -> LinearSystemModel:
    """
    Construct the node flow-conservation system (Inflow - Outflow = 0)
    directly from a TrafficNetwork's directed edges and known measurements.

    For each internal intersection i:
        sum(unknown inflows) - sum(unknown outflows)
            = sum(known outflows) - sum(known inflows)
    """
    intersections = network.internal_intersections
    unknown_segs = network.unknown_segments
    variables = [
        seg.flow_variable if seg.flow_variable else seg.id
        for seg in unknown_segs
    ]
    var_index = {seg.id: idx for idx, seg in enumerate(unknown_segs)}

    m = len(intersections)
    n = len(unknown_segs)
    matrix_a = np.zeros((m, n), dtype=float)
    vector_b = np.zeros(m, dtype=float)
    eq_labels: List[str] = []

    for row_idx, node in enumerate(intersections):
        eq_labels.append(f"Node {node.id} ({node.label})")
        known_in = 0.0
        known_out = 0.0

        for seg in network.road_segments:
            if seg.is_known:
                flow = float(seg.measured_flow or 0.0)
                if seg.target == node.id:
                    known_in += flow
                if seg.source == node.id:
                    known_out += flow
            else:
                col_idx = var_index[seg.id]
                # Rewrite: sum(unknown_out) - sum(unknown_in) = known_in - known_out
                if seg.source == node.id:
                    matrix_a[row_idx, col_idx] += 1.0
                if seg.target == node.id:
                    matrix_a[row_idx, col_idx] -= 1.0

        vector_b[row_idx] = known_in - known_out

    return build_linear_system(
        matrix_a=matrix_a,
        vector_b=vector_b,
        variables=variables,
        title=f"Flow Conservation Model: {network.name}",
        subtitle="Derived from Kirchhoff flow balance (Outflow - Inflow = 0 at each intersection)",
        source_label=f"Network: {network.name}",
        equation_labels=eq_labels,
        notes=(
            "Each row represents conservation of traffic volume at one internal intersection: "
            "total vehicles entering per hour equal total vehicles exiting per hour."
        ),
    )

