"""
Traffic1 - Core Business Logic & Mathematical Modelling Package.
"""

from core.diagnostics import (
    ConditionNumberResult,
    DiagonalDominanceResult,
    PhysicalFeasibilityResult,
    RoucheCapelliResult,
    analyze_condition_number,
    analyze_diagonal_dominance,
    analyze_physical_feasibility,
    analyze_rouche_capelli,
)
from core.traffic_model import Intersection, RoadSegment, TrafficNetwork
from core.matrix_builder import LinearSystemModel, build_linear_system, build_network_conservation_system
from core.validation import (
    SystemClassification,
    ValidationResult,
    check_strict_diagonal_dominance,
    classify_linear_system,
    compute_residual,
    parse_matrix_text,
    parse_vector_text,
    validate_linear_system,
)

__all__ = [
    "Intersection",
    "RoadSegment",
    "TrafficNetwork",
    "LinearSystemModel",
    "build_linear_system",
    "build_network_conservation_system",
    "SystemClassification",
    "ValidationResult",
    "check_strict_diagonal_dominance",
    "classify_linear_system",
    "compute_residual",
    "parse_matrix_text",
    "parse_vector_text",
    "validate_linear_system",
    "ConditionNumberResult",
    "DiagonalDominanceResult",
    "PhysicalFeasibilityResult",
    "RoucheCapelliResult",
    "analyze_condition_number",
    "analyze_diagonal_dominance",
    "analyze_physical_feasibility",
    "analyze_rouche_capelli",
]
