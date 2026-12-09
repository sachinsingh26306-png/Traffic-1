"""
Unified Solver Engine & Multi-Algorithm Comparison Orchestrator for Traffic1.
"""

import time
from typing import Dict, List, Optional
import numpy as np

from algorithms import ALGORITHM_SPECS, SolverResult
from algorithms.gauss_jordan import solve_gauss_jordan
from algorithms.gauss_seidel import solve_gauss_seidel
from algorithms.gaussian_elimination import solve_gaussian_elimination
from algorithms.jacobi import solve_jacobi
from algorithms.lu_decomposition import solve_lu_decomposition


def solve_system(
    algorithm_key: str,
    matrix_a: np.ndarray,
    vector_b: np.ndarray,
    initial_guess: Optional[np.ndarray] = None,
    tol: float = 1e-6,
    max_iterations: int = 100,
) -> SolverResult:
    """Execute the requested numerical solver and record reliable wall-clock timing."""
    start = time.perf_counter()

    if algorithm_key == "gaussian":
        result = solve_gaussian_elimination(matrix_a, vector_b)
    elif algorithm_key == "gauss_jordan":
        result = solve_gauss_jordan(matrix_a, vector_b)
    elif algorithm_key == "lu_decomposition":
        result = solve_lu_decomposition(matrix_a, vector_b)
    elif algorithm_key == "jacobi":
        result = solve_jacobi(
            matrix_a,
            vector_b,
            initial_guess=initial_guess,
            tol=tol,
            max_iterations=max_iterations,
        )
    elif algorithm_key == "gauss_seidel":
        result = solve_gauss_seidel(
            matrix_a,
            vector_b,
            initial_guess=initial_guess,
            tol=tol,
            max_iterations=max_iterations,
        )
    else:
        return SolverResult(
            algorithm_key=algorithm_key,
            algorithm_name=algorithm_key,
            success=False,
            status="ERROR",
            message=f"Unknown algorithm key: '{algorithm_key}'.",
        )

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    result.execution_time_ms = elapsed_ms
    return result


def compare_algorithms(
    algorithm_keys: Optional[List[str]],
    matrix_a: np.ndarray,
    vector_b: np.ndarray,
    initial_guess: Optional[np.ndarray] = None,
    tol: float = 1e-6,
    max_iterations: int = 100,
) -> Dict[str, SolverResult]:
    """Run multiple selected algorithms on the same AX = B system and return keyed results."""
    keys = algorithm_keys if algorithm_keys else list(ALGORITHM_SPECS.keys())
    results: Dict[str, SolverResult] = {}
    for key in keys:
        results[key] = solve_system(
            algorithm_key=key,
            matrix_a=matrix_a,
            vector_b=vector_b,
            initial_guess=initial_guess,
            tol=tol,
            max_iterations=max_iterations,
        )
    return results

