"""
LU Decomposition (PA = LU) with Partial Pivoting, Forward & Backward Substitution.
"""

from typing import Any, Dict, List
import numpy as np

from algorithms import SolverResult
from core.validation import classify_linear_system, compute_residual, validate_linear_system


def solve_lu_decomposition(
    matrix_a: np.ndarray,
    vector_b: np.ndarray,
    tol: float = 1e-10,
) -> SolverResult:
    """
    Factorize PA = LU using partial pivoting, validate ||PA - LU||_inf,
    and solve LY = PB (forward substitution) then UX = Y (backward substitution).
    """
    validation = validate_linear_system(matrix_a, vector_b)
    if not validation.is_valid:
        return SolverResult(
            algorithm_key="lu_decomposition",
            algorithm_name="LU Decomposition",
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
    initial_aug = np.column_stack([a, b]).tolist()

    if m != n:
        return SolverResult(
            algorithm_key="lu_decomposition",
            algorithm_name="LU Decomposition",
            success=False,
            status="NOT_APPLICABLE",
            message=(
                f"PA = LU Decomposition requires a square n × n coefficient matrix "
                f"(received {m} × {n}). {classification.explanation}"
            ),
            classification=classification,
            initial_augmented=initial_aug,
        )

    if classification.classification == "inconsistent":
        return SolverResult(
            algorithm_key="lu_decomposition",
            algorithm_name="LU Decomposition",
            success=False,
            status="INCONSISTENT",
            message=classification.explanation,
            classification=classification,
            initial_augmented=initial_aug,
        )

    if classification.classification == "infinite":
        return SolverResult(
            algorithm_key="lu_decomposition",
            algorithm_name="LU Decomposition",
            success=False,
            status="SINGULAR",
            message="Coefficient matrix A is singular; LU factorization cannot produce a unique solution. " + classification.explanation,
            classification=classification,
            initial_augmented=initial_aug,
        )

    u = a.copy()
    l = np.eye(n, dtype=float)
    p = np.eye(n, dtype=float)
    steps: List[Dict[str, Any]] = []

    for k in range(n - 1):
        pivot_rel = int(np.argmax(np.abs(u[k:, k])))
        pivot_row = k + pivot_rel
        pivot_val = float(u[pivot_row, k])

        if abs(pivot_val) <= eff_tol:
            return SolverResult(
                algorithm_key="lu_decomposition",
                algorithm_name="LU Decomposition",
                success=False,
                status="SINGULAR",
                message=f"Zero pivot encountered at column {k + 1}; matrix A is singular.",
                classification=classification,
                steps=steps,
                initial_augmented=initial_aug,
            )

        if pivot_row != k:
            u[[k, pivot_row], :] = u[[pivot_row, k], :]
            p[[k, pivot_row], :] = p[[pivot_row, k], :]
            if k > 0:
                l[[k, pivot_row], :k] = l[[pivot_row, k], :k]
            steps.append(
                {
                    "title": f"Permutation Swap at Column {k + 1}",
                    "operation": f"P: R{k + 1} <-> R{pivot_row + 1}",
                    "pivot_row": k + 1,
                    "pivot_col": k + 1,
                    "pivot_value": float(u[k, k]),
                    "description": f"Updated permutation P and swapped rows {k + 1} and {pivot_row + 1}.",
                    "matrix": u.copy().tolist(),
                }
            )

        pivot = float(u[k, k])
        multipliers: List[str] = []
        for i in range(k + 1, n):
            factor = float(u[i, k] / pivot)
            l[i, k] = factor
            u[i, k:] = u[i, k:] - factor * u[k, k:]
            u[i, k] = 0.0
            multipliers.append(f"L({i + 1},{k + 1}) = {factor:.4g}")

        steps.append(
            {
                "title": f"Factorization Step — Column {k + 1}",
                "operation": "; ".join(multipliers),
                "pivot_row": k + 1,
                "pivot_col": k + 1,
                "pivot_value": pivot,
                "description": f"Stored elimination multipliers in L and updated upper-triangular U.",
                "matrix": u.copy().tolist(),
            }
        )

    if abs(float(u[n - 1, n - 1])) <= eff_tol:
        return SolverResult(
            algorithm_key="lu_decomposition",
            algorithm_name="LU Decomposition",
            success=False,
            status="SINGULAR",
            message=f"Final diagonal entry U({n},{n}) is zero; matrix A is singular.",
            classification=classification,
            steps=steps,
            initial_augmented=initial_aug,
        )

    # Validate PA = LU numerically
    factorization_error = float(np.linalg.norm(p @ a - l @ u, ord=np.inf))

    # Forward substitution: L Y = P B
    pb = p @ b
    y = np.zeros(n, dtype=float)
    subst_steps: List[str] = []
    for i in range(n):
        known_sum = float(np.dot(l[i, :i], y[:i])) if i > 0 else 0.0
        y[i] = float(pb[i] - known_sum)
        subst_steps.append(f"Forward: y{i + 1} = {pb[i]:g} - ({known_sum:.6g}) = {y[i]:.6g}")

    # Backward substitution: U X = Y
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        known_sum = float(np.dot(u[i, i + 1 : n], x[i + 1 : n])) if i < n - 1 else 0.0
        diag = float(u[i, i])
        x[i] = (y[i] - known_sum) / diag
        subst_steps.append(f"Backward: x{i + 1} = ({y[i]:.6g} - ({known_sum:.6g})) / {diag:g} = {x[i]:.6g}")

    res_vec, res_l2, res_inf = compute_residual(matrix_a, x, vector_b)

    return SolverResult(
        algorithm_key="lu_decomposition",
        algorithm_name="LU Decomposition",
        success=True,
        status="SOLVED",
        message="System solved via PA = LU factorization with forward and backward substitution.",
        classification=classification,
        solution=[float(v) for v in x],
        residual_vector=[float(v) for v in res_vec],
        residual_norm=res_l2,
        residual_inf_norm=res_inf,
        steps=steps,
        back_substitution_steps=subst_steps,
        initial_augmented=initial_aug,
        final_augmented=u.copy().tolist(),
        lu_factors={
            "P": p.tolist(),
            "L": l.tolist(),
            "U": u.tolist(),
            "Y": y.tolist(),
            "PB": pb.tolist(),
            "factorization_error_inf": factorization_error,
        },
    )

