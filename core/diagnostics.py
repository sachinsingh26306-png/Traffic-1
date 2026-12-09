"""
Pure NumPy Linear Algebra Diagnostic Helpers for Traffic1.

Implements four independent, UI-decoupled mathematical diagnostics:
1. Rouché–Capelli Rank & Solution Classification
2. Matrix Condition Number κ(A) & Stability Indicator
3. Row-by-Row Diagonal Dominance Analysis (for Iterative Methods)
4. Physical Feasibility Check (Negative Traffic Flow Detection)
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class RoucheCapelliResult:
    """Rouché–Capelli rank and solution classification metrics."""

    rank_a: int
    rank_ab: int
    num_unknowns: int
    is_homogeneous: bool
    classification: str  # "unique", "infinite", "inconsistent"
    badge_label: str
    badge_tone: str  # "sage", "peach", "terracotta"
    free_variables: int
    rule_caption: str


@dataclass(frozen=True)
class ConditionNumberResult:
    """Condition number κ(A) and numerical stability classification."""

    value: Optional[float]
    is_infinite: bool
    formatted_value: str
    stability_label: str
    tone: str  # "sage", "peach", "terracotta"
    tooltip: str


@dataclass(frozen=True)
class DiagonalDominanceRow:
    """Row-level diagonal dominance breakdown."""

    row_index: int
    diag_abs: float
    off_diag_sum: float
    status: str  # "Strict (>)", "Weak (=)", "Fails (<)"


@dataclass(frozen=True)
class DiagonalDominanceResult:
    """Overall diagonal dominance classification for square matrices."""

    applicable: bool
    category: str  # "strict", "weak", "none", "non_square"
    badge_label: str
    tone: str  # "sage", "peach", "neutral"
    rows: List[DiagonalDominanceRow] = field(default_factory=list)


@dataclass(frozen=True)
class PhysicalFeasibilityResult:
    """Physical feasibility check for estimated traffic flow vectors."""

    is_feasible: bool
    negative_entries: List[Tuple[str, float]] = field(default_factory=list)
    summary_text: str = ""


def analyze_rouche_capelli(matrix_a: np.ndarray, vector_b: np.ndarray) -> RoucheCapelliResult:
    """Compute Rouché–Capelli rank classification for AX = B."""
    a = np.asarray(matrix_a, dtype=float)
    b = np.asarray(vector_b, dtype=float).reshape(-1)
    n = int(a.shape[1])

    rank_a = int(np.linalg.matrix_rank(a))
    rank_ab = int(np.linalg.matrix_rank(np.column_stack([a, b])))
    is_homogeneous = bool(np.allclose(b, 0.0))

    if rank_a != rank_ab:
        return RoucheCapelliResult(
            rank_a=rank_a,
            rank_ab=rank_ab,
            num_unknowns=n,
            is_homogeneous=is_homogeneous,
            classification="inconsistent",
            badge_label="Inconsistent System (No Solution)",
            badge_tone="terracotta",
            free_variables=0,
            rule_caption=f"Rouché–Capelli Theorem: rank(A) = {rank_a} ≠ rank([A|B]) = {rank_ab} → No solution exists.",
        )

    if rank_a == n:
        return RoucheCapelliResult(
            rank_a=rank_a,
            rank_ab=rank_ab,
            num_unknowns=n,
            is_homogeneous=is_homogeneous,
            classification="unique",
            badge_label="Unique Solution",
            badge_tone="sage",
            free_variables=0,
            rule_caption=f"Rouché–Capelli Theorem: rank(A) = rank([A|B]) = {n} (n) → Unique solution.",
        )

    free_vars = n - rank_a
    return RoucheCapelliResult(
        rank_a=rank_a,
        rank_ab=rank_ab,
        num_unknowns=n,
        is_homogeneous=is_homogeneous,
        classification="infinite",
        badge_label=f"Infinitely Many Solutions ({free_vars} free)",
        badge_tone="peach",
        free_variables=free_vars,
        rule_caption=(
            f"Rouché–Capelli Theorem: rank(A) = rank([A|B]) = {rank_a} < {n} (n) "
            f"→ {free_vars} free variable(s)."
        ),
    )


def _format_cond(val: float) -> str:
    if val >= 1e3:
        exp = int(np.floor(np.log10(val)))
        mant = val / (10 ** exp)
        sup_map = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
        exp_sup = str(exp).translate(sup_map)
        return f"{mant:.2f} × 10{exp_sup}"
    return f"{val:.2f}"


def analyze_condition_number(matrix_a: np.ndarray) -> ConditionNumberResult:
    """Safely compute κ(A) and classify numerical conditioning."""
    a = np.asarray(matrix_a, dtype=float)
    tooltip = (
        "A low condition number κ(A) means small measurement errors in B cause only "
        "small changes in the estimated traffic flows X."
    )

    try:
        m, n = a.shape
        rank_a = int(np.linalg.matrix_rank(a))
        if m == 0 or n == 0 or rank_a < min(m, n):
            return ConditionNumberResult(
                value=None,
                is_infinite=True,
                formatted_value="∞ (Singular / Ill-Conditioned)",
                stability_label="Ill-Conditioned / Singular",
                tone="terracotta",
                tooltip=tooltip,
            )

        cond = float(np.linalg.cond(a))
        if not np.isfinite(cond) or cond > 1e12:
            return ConditionNumberResult(
                value=cond if np.isfinite(cond) else None,
                is_infinite=True,
                formatted_value="∞ (Singular / Ill-Conditioned)",
                stability_label="Ill-Conditioned / Singular",
                tone="terracotta",
                tooltip=tooltip,
            )

        formatted = _format_cond(cond)
        if cond < 100.0:
            label, tone = "Well-Conditioned", "sage"
        elif cond <= 1e4:
            label, tone = "Moderately Conditioned", "peach"
        else:
            label, tone = "Ill-Conditioned", "terracotta"

        return ConditionNumberResult(
            value=cond,
            is_infinite=False,
            formatted_value=formatted,
            stability_label=label,
            tone=tone,
            tooltip=tooltip,
        )
    except Exception:
        return ConditionNumberResult(
            value=None,
            is_infinite=True,
            formatted_value="∞ (Singular / Ill-Conditioned)",
            stability_label="Ill-Conditioned / Singular",
            tone="terracotta",
            tooltip=tooltip,
        )


def analyze_diagonal_dominance(matrix_a: np.ndarray) -> DiagonalDominanceResult:
    """Check strict/weak diagonal dominance row-by-row for square matrices."""
    a = np.asarray(matrix_a, dtype=float)
    m, n = a.shape
    if m != n or m == 0:
        return DiagonalDominanceResult(
            applicable=False,
            category="non_square",
            badge_label="Not Applicable (Non-square matrix)",
            tone="neutral",
            rows=[],
        )

    rows: List[DiagonalDominanceRow] = []
    all_strict = True
    all_weak = True
    any_strict = False

    for i in range(m):
        diag = abs(float(a[i, i]))
        off_sum = float(np.sum(np.abs(a[i, :])) - diag)
        tol = 1e-12 * max(diag, off_sum, 1e-30)

        if diag > off_sum + tol:
            row_status = "Strict (>)"
            any_strict = True
        elif diag >= off_sum - tol:
            row_status = "Weak (=)"
            all_strict = False
        else:
            row_status = "Fails (<)"
            all_strict = False
            all_weak = False

        rows.append(
            DiagonalDominanceRow(
                row_index=i + 1,
                diag_abs=diag,
                off_diag_sum=off_sum,
                status=row_status,
            )
        )

    if all_strict:
        return DiagonalDominanceResult(
            applicable=True,
            category="strict",
            badge_label="Strictly Diagonally Dominant — Convergence guaranteed for Jacobi & Gauss-Seidel",
            tone="sage",
            rows=rows,
        )

    if all_weak and any_strict:
        return DiagonalDominanceResult(
            applicable=True,
            category="weak",
            badge_label="Weakly Diagonally Dominant — Convergence not guaranteed; iterative solvers may diverge",
            tone="peach",
            rows=rows,
        )

    return DiagonalDominanceResult(
        applicable=True,
        category="none",
        badge_label="Not Diagonally Dominant — Convergence not guaranteed; iterative solvers may diverge",
        tone="peach",
        rows=rows,
    )


def analyze_physical_feasibility(
    solution: Optional[List[float]],
    variables: List[str],
    neg_tol: float = -1e-6,
) -> Optional[PhysicalFeasibilityResult]:
    """
    Check whether all estimated traffic flows are physically non-negative.
    Uses -1e-6 tolerance so -0.0 or floating-point noise like -1e-16 does not trigger warnings.
    """
    if solution is None:
        return None

    negatives: List[Tuple[str, float]] = []
    for idx, val in enumerate(solution):
        fval = float(val)
        if fval < neg_tol:
            var_name = variables[idx] if idx < len(variables) else f"x{idx + 1}"
            negatives.append((var_name, fval))

    if not negatives:
        return PhysicalFeasibilityResult(
            is_feasible=True,
            negative_entries=[],
            summary_text="Physically Feasible: All estimated flows are non-negative.",
        )

    listed = ", ".join(f"{name} = {val:.4g} veh/hr" for name, val in negatives)
    return PhysicalFeasibilityResult(
        is_feasible=False,
        negative_entries=negatives,
        summary_text=(
            f"Negative Flow Detected ({listed}): Mathematically valid solution to AX = B, "
            "but physically unrealistic for the assumed one-way road directions. A negative "
            "value indicates traffic must flow in the opposite direction or the boundary "
            "measurements conflict with the network layout."
        ),
    )
