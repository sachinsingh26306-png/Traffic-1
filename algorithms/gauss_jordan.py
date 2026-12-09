"""
Gauss-Jordan Elimination (Reduced Row Echelon Form) with Partial Pivoting.
"""

from typing import Any, Dict, List
import numpy as np

from algorithms import SolverResult
from core.validation import classify_linear_system, compute_residual, validate_linear_system


def solve_gauss_jordan(
    matrix_a: np.ndarray,
    vector_b: np.ndarray,
    tol: float = 1e-10,
) -> SolverResult:
    """
    Reduce [A | B] to Reduced Row Echelon Form (RREF) via Gauss-Jordan elimination.
    Handles general m x n systems and detects inconsistent or underdetermined systems.
    """
    validation = validate_linear_system(matrix_a, vector_b)
    if not validation.is_valid:
        return SolverResult(
            algorithm_key="gauss_jordan",
            algorithm_name="Gauss-Jordan Elimination",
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

    pivot_row = 0
    pivot_cols: List[int] = []

    for col in range(n):
        if pivot_row >= m:
            break

        # Partial pivoting within rows [pivot_row .. m-1]
        best_rel = int(np.argmax(np.abs(aug[pivot_row:, col])))
        best_row = pivot_row + best_rel
        best_val = float(aug[best_row, col])

        if abs(best_val) <= eff_tol:
            continue

        if best_row != pivot_row:
            aug[[pivot_row, best_row]] = aug[[best_row, pivot_row]]
            steps.append(
                {
                    "title": f"Row Swap for Column {col + 1}",
                    "operation": f"R{pivot_row + 1} <-> R{best_row + 1}",
                    "pivot_row": pivot_row + 1,
                    "pivot_col": col + 1,
                    "pivot_value": float(aug[pivot_row, col]),
                    "description": f"Selected largest magnitude pivot ({aug[pivot_row, col]:g}) in column {col + 1}.",
                    "matrix": aug.copy().tolist(),
                }
            )

        # Normalize pivot row so pivot becomes 1
        pivot_val = float(aug[pivot_row, col])
        if not np.isclose(pivot_val, 1.0, atol=1e-12):
            aug[pivot_row, :] = aug[pivot_row, :] / pivot_val
            aug[pivot_row, col] = 1.0
            steps.append(
                {
                    "title": f"Normalize Pivot Row {pivot_row + 1}",
                    "operation": f"R{pivot_row + 1} <- R{pivot_row + 1} / ({pivot_val:.4g})",
                    "pivot_row": pivot_row + 1,
                    "pivot_col": col + 1,
                    "pivot_value": 1.0,
                    "description": f"Scaled row {pivot_row + 1} so leading entry at ({pivot_row + 1},{col + 1}) equals 1.",
                    "matrix": aug.copy().tolist(),
                }
            )

        # Eliminate both above and below pivot
        row_ops: List[str] = []
        for r in range(m):
            if r == pivot_row:
                continue
            row_scale = float(np.max(np.abs(aug[r, :n]))) if n > 0 else 1.0
            if abs(aug[r, col]) <= 1e-14 * max(row_scale, 1e-30):
                continue
            factor = float(aug[r, col])
            aug[r, :] = aug[r, :] - factor * aug[pivot_row, :]
            aug[r, col] = 0.0
            row_ops.append(f"R{r + 1} <- R{r + 1} - ({factor:.4g}) * R{pivot_row + 1}")

        if row_ops:
            steps.append(
                {
                    "title": f"Gauss-Jordan Elimination — Column {col + 1}",
                    "operation": "; ".join(row_ops),
                    "pivot_row": pivot_row + 1,
                    "pivot_col": col + 1,
                    "pivot_value": 1.0,
                    "description": f"Eliminated all non-zero entries above and below pivot ({pivot_row + 1},{col + 1}).",
                    "matrix": aug.copy().tolist(),
                }
            )

        pivot_cols.append(col)
        pivot_row += 1

    # Clean tiny floating-point noise relative to RREF scale
    aug_scale = float(np.max(np.abs(aug))) if aug.size else 0.0
    noise_tol = 1e-12 * max(aug_scale, 1e-30)
    aug[np.abs(aug) <= noise_tol] = 0.0

    # Check RREF for inconsistency: row of zeros in normalized A with non-zero RHS
    for r in range(m):
        if np.all(np.abs(aug[r, :n]) <= 1e-10) and abs(float(aug[r, n])) > 1e-10 * max(1.0, aug_scale):
            return SolverResult(
                algorithm_key="gauss_jordan",
                algorithm_name="Gauss-Jordan Elimination",
                success=False,
                status="INCONSISTENT",
                message=(
                    f"Inconsistent row detected in RREF (row {r + 1}: 0 = {aug[r, n]:g}). "
                    + classification.explanation
                ),
                classification=classification,
                steps=steps,
                initial_augmented=initial_aug,
                final_augmented=aug.copy().tolist(),
            )

    if len(pivot_cols) < n:
        free_indices = [f"x{idx + 1}" for idx in range(n) if idx not in pivot_cols]
        return SolverResult(
            algorithm_key="gauss_jordan",
            algorithm_name="Gauss-Jordan Elimination",
            success=False,
            status="INFINITE_SOLUTIONS",
            message=(
                f"RREF has {len(pivot_cols)} pivot(s) for {n} unknowns; "
                f"free variable(s): {', '.join(free_indices)}. " + classification.explanation
            ),
            classification=classification,
            steps=steps,
            initial_augmented=initial_aug,
            final_augmented=aug.copy().tolist(),
        )

    # Extract unique solution from first n rows of RREF
    x = np.array([float(aug[idx, n]) for idx in range(n)], dtype=float)
    extraction_steps = [f"x{idx + 1} = {x[idx]:.6g} (from RREF row {idx + 1})" for idx in range(n)]
    res_vec, res_l2, res_inf = compute_residual(matrix_a, x, vector_b)

    return SolverResult(
        algorithm_key="gauss_jordan",
        algorithm_name="Gauss-Jordan Elimination",
        success=True,
        status="SOLVED",
        message="System reduced to RREF [I | X] via Gauss-Jordan Elimination.",
        classification=classification,
        solution=[float(v) for v in x],
        residual_vector=[float(v) for v in res_vec],
        residual_norm=res_l2,
        residual_inf_norm=res_inf,
        steps=steps,
        back_substitution_steps=extraction_steps,
        initial_augmented=initial_aug,
        final_augmented=aug.copy().tolist(),
    )

