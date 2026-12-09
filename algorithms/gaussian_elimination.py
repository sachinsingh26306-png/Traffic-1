"""
Gaussian Elimination with Partial Pivoting and Back-Substitution.
"""

from typing import Any, Dict, List
import numpy as np

from algorithms import SolverResult
from core.validation import classify_linear_system, compute_residual, validate_linear_system


def solve_gaussian_elimination(
    matrix_a: np.ndarray,
    vector_b: np.ndarray,
    tol: float = 1e-10,
) -> SolverResult:
    """
    Solve AX = B using Gaussian Elimination with partial pivoting.
    Records every pivot selection, row swap, elimination operation, and back-substitution step.
    """
    validation = validate_linear_system(matrix_a, vector_b)
    if not validation.is_valid:
        return SolverResult(
            algorithm_key="gaussian",
            algorithm_name="Gaussian Elimination",
            success=False,
            status="ERROR",
            message="; ".join(validation.errors),
        )

    a = np.asarray(matrix_a, dtype=float).copy()
    b = np.asarray(vector_b, dtype=float).reshape(-1).copy()
    a_scale = float(np.max(np.abs(a))) if a.size else 0.0
    eff_tol = tol * a_scale if a_scale > 0.0 else tol
    classification = classify_linear_system(a, b)

    m, n = a.shape
    aug = np.column_stack([a, b])
    initial_aug = aug.copy().tolist()
    steps: List[Dict[str, Any]] = []

    if m != n:
        return SolverResult(
            algorithm_key="gaussian",
            algorithm_name="Gaussian Elimination",
            success=False,
            status="NOT_APPLICABLE",
            message=(
                f"Gaussian Elimination with square back-substitution requires an n × n system "
                f"(received {m} × {n}). {classification.explanation} "
                "Use Gauss-Jordan Elimination to inspect rectangular RREF."
            ),
            classification=classification,
            initial_augmented=initial_aug,
        )

    if classification.classification == "inconsistent":
        return SolverResult(
            algorithm_key="gaussian",
            algorithm_name="Gaussian Elimination",
            success=False,
            status="INCONSISTENT",
            message=classification.explanation,
            classification=classification,
            initial_augmented=initial_aug,
        )

    if classification.classification == "infinite":
        return SolverResult(
            algorithm_key="gaussian",
            algorithm_name="Gaussian Elimination",
            success=False,
            status="INFINITE_SOLUTIONS",
            message=classification.explanation,
            classification=classification,
            initial_augmented=initial_aug,
        )

    # Forward elimination with partial pivoting
    for k in range(n - 1):
        pivot_rel = int(np.argmax(np.abs(aug[k:, k])))
        pivot_row = k + pivot_rel
        pivot_val = float(aug[pivot_row, k])

        if abs(pivot_val) <= eff_tol:
            return SolverResult(
                algorithm_key="gaussian",
                algorithm_name="Gaussian Elimination",
                success=False,
                status="SINGULAR",
                message=(
                    f"Zero or nearly singular pivot encountered at column {k + 1} "
                    f"(|pivot| = {abs(pivot_val):.3e} <= {eff_tol:.3e})."
                ),
                classification=classification,
                steps=steps,
                initial_augmented=initial_aug,
                final_augmented=aug.copy().tolist(),
            )

        if pivot_row != k:
            aug[[k, pivot_row]] = aug[[pivot_row, k]]
            steps.append(
                {
                    "title": f"Partial Pivoting at Column {k + 1}",
                    "operation": f"R{k + 1} <-> R{pivot_row + 1}",
                    "pivot_row": k + 1,
                    "pivot_col": k + 1,
                    "pivot_value": float(aug[k, k]),
                    "description": f"Swapped row {k + 1} and row {pivot_row + 1} to place largest magnitude pivot ({aug[k, k]:g}) on the diagonal.",
                    "matrix": aug.copy().tolist(),
                }
            )

        pivot = float(aug[k, k])
        row_ops: List[str] = []
        for i in range(k + 1, n):
            if abs(aug[i, k]) <= eff_tol:
                continue
            factor = float(aug[i, k] / pivot)
            aug[i, k:] = aug[i, k:] - factor * aug[k, k:]
            aug[i, k] = 0.0
            row_ops.append(f"R{i + 1} <- R{i + 1} - ({factor:.4g}) * R{k + 1}")

        if row_ops:
            steps.append(
                {
                    "title": f"Forward Elimination — Column {k + 1}",
                    "operation": "; ".join(row_ops),
                    "pivot_row": k + 1,
                    "pivot_col": k + 1,
                    "pivot_value": pivot,
                    "description": f"Eliminated entries below pivot a({k + 1},{k + 1}) = {pivot:g}.",
                    "matrix": aug.copy().tolist(),
                }
            )

    # Check final diagonal entry
    if abs(float(aug[n - 1, n - 1])) <= eff_tol:
        return SolverResult(
            algorithm_key="gaussian",
            algorithm_name="Gaussian Elimination",
            success=False,
            status="SINGULAR",
            message=f"Final diagonal entry U({n},{n}) is zero or nearly singular.",
            classification=classification,
            steps=steps,
            initial_augmented=initial_aug,
            final_augmented=aug.copy().tolist(),
        )

    # Back-substitution
    x = np.zeros(n, dtype=float)
    back_steps: List[str] = []
    for i in range(n - 1, -1, -1):
        rhs = float(aug[i, n])
        known_sum = float(np.dot(aug[i, i + 1 : n], x[i + 1 : n])) if i < n - 1 else 0.0
        diag = float(aug[i, i])
        x[i] = (rhs - known_sum) / diag
        if i == n - 1:
            back_steps.append(f"x{i + 1} = {rhs:g} / {diag:g} = {x[i]:.6g}")
        else:
            back_steps.append(
                f"x{i + 1} = ({rhs:g} - ({known_sum:.6g})) / {diag:g} = {x[i]:.6g}"
            )

    res_vec, res_l2, res_inf = compute_residual(matrix_a, x, vector_b)

    return SolverResult(
        algorithm_key="gaussian",
        algorithm_name="Gaussian Elimination",
        success=True,
        status="SOLVED",
        message="System solved via Gaussian Elimination with partial pivoting and back-substitution.",
        classification=classification,
        solution=[float(v) for v in x],
        residual_vector=[float(v) for v in res_vec],
        residual_norm=res_l2,
        residual_inf_norm=res_inf,
        steps=steps,
        back_substitution_steps=back_steps,
        initial_augmented=initial_aug,
        final_augmented=aug.copy().tolist(),
    )

