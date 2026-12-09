"""
Traffic1 - Algorithms Package (Numerical Solvers & Comparison Engine).
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from core.validation import SystemClassification


@dataclass(frozen=True)
class AlgorithmSpec:
    """Metadata and solver contract specification for a linear system solver."""

    key: str
    name: str
    category: str  # "Direct" or "Iterative"
    complexity: str
    requirements: str
    description: str
    supports_steps: bool = True
    requires_initial_guess: bool = False
    requires_tolerance: bool = False


@dataclass
class SolverResult:
    """Standardized result structure returned by all five numerical solvers."""

    algorithm_key: str
    algorithm_name: str
    success: bool = False
    status: str = "ERROR"  # "SOLVED", "INCONSISTENT", "INFINITE_SOLUTIONS", "SINGULAR", "DIVERGED", "NOT_APPLICABLE", "ERROR"
    message: str = ""
    classification: Optional[SystemClassification] = None
    solution: Optional[List[float]] = None
    residual_vector: Optional[List[float]] = None
    residual_norm: Optional[float] = None
    residual_inf_norm: Optional[float] = None
    iterations: Optional[int] = None
    converged: Optional[bool] = None
    convergence_reason: Optional[str] = None
    execution_time_ms: Optional[float] = None
    steps: List[Dict[str, Any]] = field(default_factory=list)
    iteration_history: List[Dict[str, Any]] = field(default_factory=list)
    lu_factors: Optional[Dict[str, Any]] = None
    back_substitution_steps: List[str] = field(default_factory=list)
    initial_augmented: Optional[List[List[float]]] = None
    final_augmented: Optional[List[List[float]]] = None


ALGORITHM_SPECS: Dict[str, AlgorithmSpec] = {
    "gaussian": AlgorithmSpec(
        key="gaussian",
        name="Gaussian Elimination",
        category="Direct",
        complexity="O(n³)",
        requirements="Square non-singular matrix A (partial pivoting included)",
        description=(
            "Transforms the augmented matrix [A | B] into upper-triangular row "
            "echelon form via partial pivoting and forward elimination, then recovers X "
            "through back-substitution."
        ),
    ),
    "gauss_jordan": AlgorithmSpec(
        key="gauss_jordan",
        name="Gauss-Jordan Elimination",
        category="Direct",
        complexity="O(n³)",
        requirements="Any m × n linear system; detects inconsistent and underdetermined systems",
        description=(
            "Reduces the augmented matrix [A | B] to Reduced Row Echelon Form (RREF) "
            "via partial pivoting, normalizing pivots to 1 and eliminating entries both below and above."
        ),
    ),
    "lu_decomposition": AlgorithmSpec(
        key="lu_decomposition",
        name="LU Decomposition",
        category="Direct",
        complexity="O(n³) factorization, O(n²) per RHS",
        requirements="Square non-singular matrix A admitting PA = LU factorization",
        description=(
            "Factors A with partial pivoting into PA = LU, then solves LY = PB via "
            "forward substitution followed by UX = Y via backward substitution."
        ),
    ),
    "jacobi": AlgorithmSpec(
        key="jacobi",
        name="Jacobi Iterative Method",
        category="Iterative",
        complexity="O(k · n²) for k iterations",
        requirements="Square matrix with non-zero diagonal; guaranteed convergence when strictly diagonally dominant",
        description=(
            "Updates each unknown x_i^(k+1) simultaneously using values exclusively from the "
            "previous iteration x^(k) until stopping tolerance or max iterations is reached."
        ),
        requires_initial_guess=True,
        requires_tolerance=True,
    ),
    "gauss_seidel": AlgorithmSpec(
        key="gauss_seidel",
        name="Gauss-Seidel Iterative Method",
        category="Iterative",
        complexity="O(k · n²) for k iterations",
        requirements="Square matrix with non-zero diagonal; typically converges faster than Jacobi when diagonally dominant",
        description=(
            "Updates unknowns sequentially in-place, immediately substituting newly computed "
            "x_1^(k+1), ..., x_{i-1}^(k+1) within the same sweep."
        ),
        requires_initial_guess=True,
        requires_tolerance=True,
    ),
}


def get_algorithm_specs() -> List[AlgorithmSpec]:
    """Return ordered list of registered algorithm specifications."""
    return list(ALGORITHM_SPECS.values())


def get_algorithm_spec(key: str) -> Optional[AlgorithmSpec]:
    """Look up an algorithm specification by key."""
    return ALGORITHM_SPECS.get(key)
