"""
Export utilities for Traffic1 reports (.md) and numerical tables (.csv).
"""

import io
from datetime import datetime
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from algorithms import SolverResult
from core.matrix_builder import LinearSystemModel


def _format_matrix_text(matrix: np.ndarray) -> str:
    rows = []
    for row in matrix:
        rows.append("  [" + ", ".join(f"{v:g}" for v in row) + "]")
    return "[\n" + "\n".join(rows) + "\n]"


def build_markdown_report(
    model: LinearSystemModel,
    solver_result: Optional[SolverResult] = None,
    comparison_results: Optional[Dict[str, SolverResult]] = None,
) -> str:
    """Generate a clean Markdown report matching the currently displayed computation."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: List[str] = [
        "# Traffic1 — Smart Traffic Flow Estimation Report",
        "",
        f"- **Generated:** {timestamp}",
        f"- **Scenario / Source:** {model.source_label}",
        f"- **System Title:** {model.title}",
        f"- **Dimensions:** {model.num_equations} equations × {model.num_unknowns} unknowns ({model.system_type_label})",
        "",
        "## 1. Linear System Formulation (AX = B)",
        "",
        f"**Unknown Vector X:** `[{', '.join(model.variables)}]^T`",
        "",
        "**Coefficient Matrix A:**",
        "```text",
        _format_matrix_text(model.matrix_a),
        "```",
        "",
        "**Measurement / Constraint Vector B:**",
        f"`[{', '.join(f'{v:g}' for v in model.vector_b)}]^T`",
        "",
        "**Linear Equations:**",
    ]
    for idx, eq in enumerate(model.format_equations(), start=1):
        lines.append(f"{idx}. `{eq}`")
    lines.append("")

    if solver_result is not None:
        lines.extend(
            [
                "## 2. Selected Algorithm Result",
                "",
                f"- **Algorithm:** {solver_result.algorithm_name}",
                f"- **Status:** {solver_result.status}",
                f"- **Message:** {solver_result.message}",
            ]
        )
        if solver_result.classification is not None:
            cls = solver_result.classification
            lines.extend(
                [
                    f"- **Classification:** {cls.classification_label}",
                    f"- **Matrix Rank:** rank(A) = {cls.rank_a}, rank([A|B]) = {cls.rank_augmented}",
                ]
            )
        if solver_result.execution_time_ms is not None:
            lines.append(f"- **Execution Time:** {solver_result.execution_time_ms:.4f} ms")
        if solver_result.residual_norm is not None:
            lines.append(f"- **Residual Norm ||AX - B||_2:** {solver_result.residual_norm:.4e}")
        if solver_result.residual_inf_norm is not None:
            lines.append(f"- **Residual Norm ||AX - B||_inf:** {solver_result.residual_inf_norm:.4e}")
        if solver_result.iterations is not None:
            lines.append(f"- **Iterations:** {solver_result.iterations}")
            lines.append(f"- **Converged:** {solver_result.converged}")

        if solver_result.solution is not None:
            lines.extend(["", "### Estimated Traffic Flows", "", "| Variable | Estimated Flow | Residual (AX - B)_i |", "| --- | --- | --- |"])
            for idx, val in enumerate(solver_result.solution):
                var = model.variables[idx] if idx < len(model.variables) else f"x{idx + 1}"
                res_i = (
                    f"{solver_result.residual_vector[idx]:.3e}"
                    if solver_result.residual_vector and idx < len(solver_result.residual_vector)
                    else "—"
                )
                lines.append(f"| {var} | {val:.6g} | {res_i} |")
        lines.append("")

        if solver_result.iteration_history:
            lines.extend(["### Iteration History", ""])
            header_vars = " | ".join(model.variables)
            lines.append(f"| k | {header_vars} | Step Error | Residual ||AX-B||_2 |")
            lines.append("| --- | " + " | ".join(["---"] * len(model.variables)) + " | --- | --- |")
            for entry in solver_result.iteration_history:
                vals = " | ".join(f"{float(v):.5g}" for v in entry["x"])
                step_err = f"{entry['step_error']:.3e}" if entry["step_error"] is not None else "Initial"
                lines.append(f"| {entry['iteration']} | {vals} | {step_err} | {entry['residual_norm']:.3e} |")
            lines.append("")

    if comparison_results:
        lines.extend(
            [
                "## 3. Multi-Algorithm Comparison",
                "",
                "| Algorithm | Status | Iterations | Residual ||AX-B||_2 | Time (ms) | Solution |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for res in comparison_results.values():
            iters = str(res.iterations) if res.iterations is not None else "Direct"
            res_str = f"{res.residual_norm:.3e}" if res.residual_norm is not None else "—"
            t_str = f"{res.execution_time_ms:.3f}" if res.execution_time_ms is not None else "—"
            sol_str = ", ".join(f"{v:.4g}" for v in res.solution) if res.solution is not None else "—"
            lines.append(f"| {res.algorithm_name} | {res.status} | {iters} | {res_str} | {t_str} | {sol_str} |")
        lines.append("")

    lines.extend(
        [
            "---",
            "*Note: Traffic1 is an educational linear algebra simulation platform using simulated datasets.*",
        ]
    )
    return "\n".join(lines)


def build_solution_csv(model: LinearSystemModel, solver_result: SolverResult) -> str:
    """Export single-solver solution vector and residuals as CSV."""
    rows = []
    if solver_result.solution is not None:
        for idx, val in enumerate(solver_result.solution):
            var = model.variables[idx] if idx < len(model.variables) else f"x{idx + 1}"
            res_i = (
                solver_result.residual_vector[idx]
                if solver_result.residual_vector and idx < len(solver_result.residual_vector)
                else None
            )
            rows.append(
                {
                    "Algorithm": solver_result.algorithm_name,
                    "Status": solver_result.status,
                    "Variable": var,
                    "Estimated_Value": val,
                    "Equation_Residual": res_i,
                    "Residual_L2_Norm": solver_result.residual_norm,
                    "Execution_Time_ms": solver_result.execution_time_ms,
                }
            )
    else:
        rows.append(
            {
                "Algorithm": solver_result.algorithm_name,
                "Status": solver_result.status,
                "Variable": None,
                "Estimated_Value": None,
                "Equation_Residual": None,
                "Residual_L2_Norm": None,
                "Execution_Time_ms": solver_result.execution_time_ms,
            }
        )
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue()


def build_comparison_csv(
    variables: List[str],
    comparison_results: Dict[str, SolverResult],
) -> str:
    """Export multi-algorithm comparison metrics and estimated flows as CSV."""
    rows = []
    for res in comparison_results.values():
        row = {
            "Algorithm": res.algorithm_name,
            "Status": res.status,
            "Converged": res.converged if res.converged is not None else "N/A",
            "Iterations": res.iterations if res.iterations is not None else "Direct",
            "Residual_L2": res.residual_norm,
            "Residual_Inf": res.residual_inf_norm,
            "Execution_Time_ms": res.execution_time_ms,
        }
        for idx, var in enumerate(variables):
            row[var] = res.solution[idx] if res.solution is not None and idx < len(res.solution) else None
        rows.append(row)
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue()

