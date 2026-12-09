"""
Jacobi Iterative Method for Linear Systems AX = B.
"""

from typing import Any, Dict, List, Optional
import numpy as np

from algorithms import SolverResult
from core.validation import (
    classify_linear_system,
    compute_residual,
    validate_linear_system,
)


def _jacobi_spectral_radius(a: np.ndarray) -> Optional[float]:
    """Compute spectral radius of Jacobi iteration matrix D^-1 (L + U) for diagnostic explanation."""
    try:
        d = np.diag(np.diag(a))
        r = a - d
        t_j = -np.linalg.solve(d, r)
        eigvals = np.linalg.eigvals(t_j)
        return float(np.max(np.abs(eigvals)))
    except Exception:
        return None


def solve_jacobi(
    matrix_a: np.ndarray,
    vector_b: np.ndarray,
    initial_guess: Optional[np.ndarray] = None,
    tol: float = 1e-6,
    max_iterations: int = 100,
) -> SolverResult:
    """
    Solve AX = B using the Jacobi Iterative Method.
    Records full iteration history, step error, residual norm, and convergence diagnostics.
    """
    validation = validate_linear_system(matrix_a, vector_b)
    if not validation.is_valid:
        return SolverResult(
            algorithm_key="jacobi",
            algorithm_name="Jacobi Iterative Method",
            success=False,
            status="ERROR",
            message="; ".join(validation.errors),
        )

    a = np.asarray(matrix_a, dtype=float)
    b = np.asarray(vector_b, dtype=float).reshape(-1)
    classification = classify_linear_system(a, b)
    m, n = a.shape
    initial_aug = np.column_stack([a, b]).tolist()

    if m != n:
        return SolverResult(
            algorithm_key="jacobi",
            algorithm_name="Jacobi Iterative Method",
            success=False,
            status="NOT_APPLICABLE",
            message=f"Jacobi Iterative Method requires a square n × n system (received {m} × {n}).",
            classification=classification,
            initial_augmented=initial_aug,
        )

    if classification.classification == "inconsistent":
        return SolverResult(
            algorithm_key="jacobi",
            algorithm_name="Jacobi Iterative Method",
            success=False,
            status="INCONSISTENT",
            message="System is inconsistent; iterative methods cannot converge to a solution. " + classification.explanation,
            classification=classification,
            initial_augmented=initial_aug,
        )

    if classification.classification == "infinite":
        return SolverResult(
            algorithm_key="jacobi",
            algorithm_name="Jacobi Iterative Method",
            success=False,
            status="SINGULAR",
            message="Coefficient matrix A is singular; Jacobi cannot guarantee a unique solution. " + classification.explanation,
            classification=classification,
            initial_augmented=initial_aug,
        )

    if classification.has_zero_diagonal:
        return SolverResult(
            algorithm_key="jacobi",
            algorithm_name="Jacobi Iterative Method",
            success=False,
            status="NOT_APPLICABLE",
            message=(
                "Zero diagonal entry detected in A (a_ii = 0). Jacobi requires dividing by "
                "each diagonal element; reorder equations or use a direct solver with pivoting."
            ),
            classification=classification,
            initial_augmented=initial_aug,
        )

    if initial_guess is None:
        x_old = np.zeros(n, dtype=float)
    else:
        x_old = np.asarray(initial_guess, dtype=float).reshape(-1).copy()
        if x_old.shape[0] != n or not np.all(np.isfinite(x_old)):
            return SolverResult(
                algorithm_key="jacobi",
                algorithm_name="Jacobi Iterative Method",
                success=False,
                status="ERROR",
                message=f"Initial guess must be a finite vector of length {n}.",
                classification=classification,
            )

    history: List[Dict[str, Any]] = []
    _, init_res_l2, _ = compute_residual(a, x_old, b)
    history.append(
        {
            "iteration": 0,
            "x": x_old.tolist(),
            "step_error": None,
            "residual_norm": init_res_l2,
        }
    )

    rho = _jacobi_spectral_radius(a)
    dom_note = (
        "Matrix A is strictly diagonally dominant (convergence guaranteed)."
        if classification.is_strictly_diagonally_dominant
        else "Matrix A is NOT strictly diagonally dominant (convergence is not guaranteed)."
    )

    diag = np.diag(a)
    off_diag = a - np.diag(diag)

    for k in range(1, max_iterations + 1):
        x_new = (b - off_diag @ x_old) / diag

        if not np.all(np.isfinite(x_new)):
            reason = (
                f"Numerical overflow/non-finite values encountered at iteration {k}. {dom_note}"
                + (f" Spectral radius ρ(T_J) = {rho:.4f}." if rho is not None else "")
            )
            return SolverResult(
                algorithm_key="jacobi",
                algorithm_name="Jacobi Iterative Method",
                success=False,
                status="DIVERGED",
                message=reason,
                classification=classification,
                iterations=k,
                converged=False,
                convergence_reason=reason,
                iteration_history=history,
                initial_augmented=initial_aug,
            )

        step_error = float(np.linalg.norm(x_new - x_old, ord=np.inf))
        res_vec, res_l2, res_inf = compute_residual(a, x_new, b)

        history.append(
            {
                "iteration": k,
                "x": x_new.tolist(),
                "step_error": step_error,
                "residual_norm": res_l2,
            }
        )

        if step_error > 1e12:
            reason = (
                f"Divergence detected at iteration {k} (step error = {step_error:.3e} > 1e12). {dom_note}"
                + (f" Spectral radius ρ(T_J) = {rho:.4f} >= 1." if rho is not None and rho >= 1.0 else "")
            )
            return SolverResult(
                algorithm_key="jacobi",
                algorithm_name="Jacobi Iterative Method",
                success=False,
                status="DIVERGED",
                message=reason,
                classification=classification,
                iterations=k,
                converged=False,
                convergence_reason=reason,
                iteration_history=history,
                initial_augmented=initial_aug,
            )

        if step_error <= tol:
            reason = (
                f"Converged in {k} iteration(s) (||x^(k) - x^(k-1)||_∞ = {step_error:.3e} <= {tol:.1e}). "
                + dom_note
                + (f" Spectral radius ρ(T_J) = {rho:.4f}." if rho is not None else "")
            )
            return SolverResult(
                algorithm_key="jacobi",
                algorithm_name="Jacobi Iterative Method",
                success=True,
                status="SOLVED",
                message=reason,
                classification=classification,
                solution=[float(v) for v in x_new],
                residual_vector=[float(v) for v in res_vec],
                residual_norm=res_l2,
                residual_inf_norm=res_inf,
                iterations=k,
                converged=True,
                convergence_reason=reason,
                iteration_history=history,
                initial_augmented=initial_aug,
            )

        x_old = x_new

    # Max iterations reached without meeting tolerance
    res_vec, res_l2, res_inf = compute_residual(a, x_old, b)
    rho_text = f" Spectral radius ρ(T_J) = {rho:.4f}." if rho is not None else ""
    reason = (
        f"Did not converge within {max_iterations} iterations "
        f"(final step error = {history[-1]['step_error']:.3e} > {tol:.1e}). {dom_note}{rho_text}"
    )
    return SolverResult(
        algorithm_key="jacobi",
        algorithm_name="Jacobi Iterative Method",
        success=False,
        status="DIVERGED",
        message=reason,
        classification=classification,
        solution=[float(v) for v in x_old],
        residual_vector=[float(v) for v in res_vec],
        residual_norm=res_l2,
        residual_inf_norm=res_inf,
        iterations=max_iterations,
        converged=False,
        convergence_reason=reason,
        iteration_history=history,
        initial_augmented=initial_aug,
    )

