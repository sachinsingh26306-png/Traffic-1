"""
Input parsing, mathematical validation, and linear system classification utilities for AX = B.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np

MAX_MATRIX_DIM = 25


@dataclass
class ValidationResult:
    """Structured validation outcome for user-provided or dataset matrices."""

    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    matrix_a: Optional[np.ndarray] = None
    vector_b: Optional[np.ndarray] = None


@dataclass
class SystemClassification:
    """Algebraic classification and numerical diagnostics for AX = B."""

    num_equations: int
    num_unknowns: int
    is_square: bool
    is_homogeneous: bool
    rank_a: int
    rank_augmented: int
    classification: str  # "unique", "infinite", "inconsistent"
    classification_label: str
    explanation: str
    has_zero_diagonal: bool
    is_strictly_diagonally_dominant: bool
    condition_number: Optional[float] = None


def parse_matrix_text(raw_text: str) -> Tuple[Optional[np.ndarray], List[str]]:
    """
    Parse multiline text into a 2D NumPy float array.
    Supports space-, comma-, or semicolon-separated entries per row.
    """
    errors: List[str] = []
    if not raw_text or not raw_text.strip():
        return None, ["Coefficient matrix A cannot be empty."]

    lines = [line.strip() for line in raw_text.strip().splitlines() if line.strip()]
    rows: List[List[float]] = []

    for idx, line in enumerate(lines, start=1):
        normalized = line.replace(",", " ").replace(";", " ")
        tokens = [tok for tok in normalized.split() if tok]
        if not tokens:
            continue
        parsed_row: List[float] = []
        for tok in tokens:
            try:
                val = float(tok)
            except ValueError:
                errors.append(f"Row {idx} of Matrix A contains non-numeric value: '{tok}'.")
                continue
            if not np.isfinite(val):
                errors.append(f"Row {idx} of Matrix A contains non-finite value: '{tok}'.")
                continue
            parsed_row.append(val)
        rows.append(parsed_row)

    if errors:
        return None, errors

    if not rows:
        return None, ["Coefficient matrix A must contain at least one numeric row."]

    col_counts = {len(r) for r in rows}
    if len(col_counts) > 1:
        return None, [
            f"Matrix A rows have inconsistent column counts: {sorted(col_counts)}. "
            "Every row must have the same number of entries."
        ]

    return np.array(rows, dtype=float), []


def parse_vector_text(raw_text: str, label: str = "Vector B") -> Tuple[Optional[np.ndarray], List[str]]:
    """
    Parse text into a 1D NumPy float vector.
    Supports newlines, spaces, commas, or semicolons.
    """
    if not raw_text or not raw_text.strip():
        return None, [f"{label} cannot be empty."]

    normalized = raw_text.replace("\n", " ").replace(",", " ").replace(";", " ")
    tokens = [tok for tok in normalized.split() if tok]
    values: List[float] = []
    errors: List[str] = []

    for idx, tok in enumerate(tokens, start=1):
        try:
            val = float(tok)
        except ValueError:
            errors.append(f"Entry {idx} of {label} is not a valid number: '{tok}'.")
            continue
        if not np.isfinite(val):
            errors.append(f"Entry {idx} of {label} is not finite: '{tok}'.")
            continue
        values.append(val)

    if errors:
        return None, errors

    if not values:
        return None, [f"{label} must contain at least one numeric value."]

    return np.array(values, dtype=float), []


def check_strict_diagonal_dominance(matrix_a: np.ndarray, rel_tol: float = 1e-12) -> bool:
    """Return True if square matrix A is strictly diagonally dominant by rows."""
    m, n = matrix_a.shape
    if m != n or m == 0:
        return False
    for i in range(m):
        diag = abs(float(matrix_a[i, i]))
        off_diag_sum = float(np.sum(np.abs(matrix_a[i, :])) - diag)
        if diag <= off_diag_sum + rel_tol * max(diag, 1e-30):
            return False
    return True


def classify_linear_system(
    matrix_a: np.ndarray,
    vector_b: np.ndarray,
    rel_tol: float = 1e-12,
) -> SystemClassification:
    """
    Classify AX = B using scale-aware matrix rank, augmented rank,
    homogeneity, and diagonal properties.
    """
    a = np.asarray(matrix_a, dtype=float)
    b = np.asarray(vector_b, dtype=float).reshape(-1)
    m, n = a.shape
    is_square = m == n

    a_scale = float(np.max(np.abs(a))) if a.size else 0.0
    b_scale = float(np.max(np.abs(b))) if b.size else 0.0
    is_homogeneous = bool(b_scale == 0.0 or (a_scale > 0.0 and b_scale <= rel_tol * a_scale))

    # NumPy matrix_rank with tol=None uses S.max() * max(M, N) * eps (scale-invariant)
    rank_a = int(np.linalg.matrix_rank(a))
    augmented = np.column_stack([a, b])
    rank_aug = int(np.linalg.matrix_rank(augmented))

    diag_tol = rel_tol * max(a_scale, 1e-30)
    has_zero_diag = bool(is_square and np.any(np.abs(np.diag(a)) <= diag_tol))
    is_sdd = check_strict_diagonal_dominance(a, rel_tol=rel_tol)
    cond: Optional[float] = None

    if rank_a < rank_aug:
        classification = "inconsistent"
        label = "Inconsistent System (No Solution)"
        explanation = (
            f"rank(A) = {rank_a} < rank([A | B]) = {rank_aug}. "
            "The equations contradict each other; no vector X satisfies AX = B."
        )
    elif rank_a < n:
        classification = "infinite"
        label = "Infinitely Many Solutions (Underdetermined / Dependent)"
        free_vars = n - rank_a
        if is_homogeneous:
            explanation = (
                f"Homogeneous system with rank(A) = {rank_a} < {n} unknowns "
                f"({free_vars} free variable(s)). It has infinitely many non-trivial solutions "
                "in addition to the trivial solution X = 0."
            )
        else:
            explanation = (
                f"Consistent system with rank(A) = rank([A | B]) = {rank_a} < {n} unknowns "
                f"({free_vars} free variable(s)). Additional road sensors are required to "
                "pin down a unique flow vector."
            )
    else:
        classification = "unique"
        label = "Unique Solution"
        if is_square:
            cond = float(np.linalg.cond(a))
        if is_homogeneous:
            explanation = (
                f"Homogeneous system with full column rank ({rank_a} = {n}). "
                "The unique solution is the trivial solution X = 0."
            )
        else:
            explanation = (
                f"Consistent system with full rank (rank(A) = rank([A | B]) = {n}). "
                "A unique traffic flow vector X exists."
            )

    return SystemClassification(
        num_equations=m,
        num_unknowns=n,
        is_square=is_square,
        is_homogeneous=is_homogeneous,
        rank_a=rank_a,
        rank_augmented=rank_aug,
        classification=classification,
        classification_label=label,
        explanation=explanation,
        has_zero_diagonal=has_zero_diag,
        is_strictly_diagonally_dominant=is_sdd,
        condition_number=cond,
    )


def compute_residual(
    matrix_a: np.ndarray,
    solution_x: np.ndarray,
    vector_b: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """Compute residual vector r = AX - B along with L2 and L-infinity norms."""
    a = np.asarray(matrix_a, dtype=float)
    x = np.asarray(solution_x, dtype=float).reshape(-1)
    b = np.asarray(vector_b, dtype=float).reshape(-1)
    residual = a @ x - b
    norm_l2 = float(np.linalg.norm(residual, ord=2))
    norm_inf = float(np.linalg.norm(residual, ord=np.inf))
    return residual, norm_l2, norm_inf


def validate_linear_system(matrix_a: np.ndarray, vector_b: np.ndarray) -> ValidationResult:
    """
    Validate dimensions, numeric finiteness, educational size limits,
    and algebraic properties of AX = B.
    """
    errors: List[str] = []
    warnings: List[str] = []

    if matrix_a is None or vector_b is None:
        return ValidationResult(is_valid=False, errors=["Matrix A and Vector B are required."])

    if matrix_a.ndim != 2:
        errors.append("Coefficient matrix A must be 2-dimensional.")
    if vector_b.ndim != 1:
        errors.append("Constant vector B must be a 1-dimensional column vector.")

    if errors:
        return ValidationResult(is_valid=False, errors=errors)

    m, n = matrix_a.shape
    if m == 0 or n == 0:
        errors.append("Matrix A cannot have zero rows or zero columns.")

    if m > MAX_MATRIX_DIM or n > MAX_MATRIX_DIM:
        errors.append(
            f"Matrix dimensions ({m} × {n}) exceed the educational display limit of "
            f"{MAX_MATRIX_DIM} × {MAX_MATRIX_DIM}."
        )

    if vector_b.shape[0] != m:
        errors.append(
            f"Dimension mismatch: Matrix A has {m} equation(s) (rows), "
            f"but Vector B has {vector_b.shape[0]} entry/entries."
        )

    if not np.all(np.isfinite(matrix_a)) or not np.all(np.isfinite(vector_b)):
        errors.append("Matrix A and Vector B must contain only finite real numbers.")

    if errors:
        return ValidationResult(is_valid=False, errors=errors)

    diag = classify_linear_system(matrix_a, vector_b)
    if diag.classification in ("inconsistent", "infinite"):
        warnings.append(diag.explanation)

    if diag.has_zero_diagonal:
        warnings.append(
            "Zero diagonal entry detected in A: Jacobi and Gauss-Seidel iterative "
            "methods require row reordering or non-zero diagonals."
        )

    return ValidationResult(
        is_valid=True,
        errors=[],
        warnings=warnings,
        matrix_a=matrix_a,
        vector_b=vector_b,
    )
