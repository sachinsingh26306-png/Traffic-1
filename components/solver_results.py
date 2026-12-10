"""
Reusable Solver Results & Progressive-Disclosure Mathematical Working UI (Peach Atelier).
Shows final answers and accuracy metrics first, with detailed working in expanders.
"""

from typing import List
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from algorithms import SolverResult
from components.ui_components import (
    render_badge,
    render_clean_html,
    render_divider,
    render_info_card,
    render_kpi_card,
)
from core.diagnostics import analyze_physical_feasibility


def _matrix_df(matrix_rows: List[List[float]], variables: List[str], has_rhs: bool = True) -> pd.DataFrame:
    arr = np.asarray(matrix_rows, dtype=float)
    n_cols = arr.shape[1]
    if has_rhs and n_cols == len(variables) + 1:
        cols = list(variables) + ["B (RHS)"]
    elif n_cols == len(variables):
        cols = list(variables)
    else:
        cols = [f"Col {i + 1}" for i in range(n_cols)]
    idx = [f"R{i + 1}" for i in range(arr.shape[0])]
    return pd.DataFrame(np.round(arr, 4), index=idx, columns=cols)


def render_solver_result(result: SolverResult, variables: List[str]) -> None:
    """Render final solver answers first, followed by expandable mathematical working."""
    # 1. Clear Status Banner
    if result.success:
        st.success(f"**{result.algorithm_name} — {result.status}:** {result.message}")
    elif result.status in ("INCONSISTENT", "INFINITE_SOLUTIONS", "SINGULAR", "NOT_APPLICABLE"):
        st.warning(f"**{result.algorithm_name} — {result.status}:** {result.message}")
    else:
        st.error(f"**{result.algorithm_name} — {result.status}:** {result.message}")

    # 2. Final Solution & Summary KPIs First
    if result.solution is not None:
        st.subheader("Estimated Traffic Flows")
        k1, k2 = st.columns(2, gap="medium")
        with k1:
            render_kpi_card(
                label="Solver Status",
                value="Converged" if result.converged is True else ("Solved" if result.success else result.status),
                meta=result.algorithm_name,
                tone="sage" if result.success else "accent",
            )
        with k2:
            res_l2 = f"{result.residual_norm:.3e}" if result.residual_norm is not None else "N/A"
            render_kpi_card(
                label="Residual Accuracy ||AX − B||₂",
                value=res_l2,
                meta="Lower values indicate tighter equation fit",
                tone="default",
            )

        k3, k4 = st.columns(2, gap="medium")
        with k3:
            time_str = f"{result.execution_time_ms:.3f} ms" if result.execution_time_ms is not None else "N/A"
            render_kpi_card(
                label="Execution Time",
                value=time_str,
                meta="Local runtime (depends on hardware & size)",
                tone="default",
            )
        with k4:
            iter_str = str(result.iterations) if result.iterations is not None else "Direct"
            render_kpi_card(
                label="Iterations",
                value=iter_str,
                meta="Iterative sweeps" if result.iterations is not None else "Finite-step direct solver",
                tone="accent" if result.iterations is not None else "default",
            )

        sol_rows = []
        for idx, val in enumerate(result.solution):
            var_name = variables[idx] if idx < len(variables) else f"x{idx + 1}"
            res_i = (
                f"{result.residual_vector[idx]:.3e}"
                if result.residual_vector and idx < len(result.residual_vector)
                else "—"
            )
            if val < -1e-6:
                load_label = "Reverse / Infeasible"
            elif val < 200:
                load_label = "Light Flow"
            elif val <= 350:
                load_label = "Moderate Flow"
            else:
                load_label = "High Volume"
            sol_rows.append(
                {
                    "Road Variable": var_name,
                    "Estimated Flow (veh/hr)": round(val, 2),
                    "Traffic Load": load_label,
                    "Residual (AX − B)_i": res_i,
                }
            )
        st.dataframe(pd.DataFrame(sol_rows), width="stretch", hide_index=True)

        # Feature 4: Physical Feasibility Check (Negative Traffic Flow Warning)
        feasibility = analyze_physical_feasibility(result.solution, variables)
        if feasibility is not None:
            if feasibility.is_feasible:
                render_clean_html(
                    f"<div style='margin-top: 0.45rem;'>{render_badge(feasibility.summary_text, 'sage')}</div>"
                )
            else:
                st.warning(feasibility.summary_text)

    render_divider()

    # 3. Progressive Disclosure: Detailed Diagnostics & Mathematical Working on Demand
    st.subheader("Mathematical Details & Working (Click to Expand)")

    if result.classification is not None:
        cls = result.classification
        sys_kind = "Homogeneous (AX = 0)" if cls.is_homogeneous else "Non-Homogeneous (AX = B)"
        cond_str = f"{cls.condition_number:.3e}" if cls.condition_number is not None else "N/A"
        with st.expander(f"System Classification: {cls.classification_label}", expanded=False):
            render_clean_html(
                f"""
                <div class="t1-status-strip">
                    <span class="t1-status-item">Type: <strong>{sys_kind}</strong></span>
                    <span class="t1-status-item">Shape: <strong>{cls.num_equations} × {cls.num_unknowns}</strong></span>
                    <span class="t1-status-item">Rank: <strong>rank(A) = {cls.rank_a}</strong>, rank([A|B]) = {cls.rank_augmented}</span>
                    <span class="t1-status-item">cond(A): <strong>{cond_str}</strong></span>
                </div>
                """
            )
            st.write(cls.explanation)

    # Iterative methods progressive disclosure
    if result.iteration_history:
        if result.convergence_reason:
            with st.expander("Convergence Diagnostics", expanded=False):
                render_info_card("Iterative Behavior Summary", result.convergence_reason)

        with st.expander(f"Iteration History & Convergence Chart ({len(result.iteration_history) - 1} iterations)", expanded=False):
            hist_rows = []
            for entry in result.iteration_history:
                row = {"k": entry["iteration"]}
                for idx, val in enumerate(entry["x"]):
                    var_name = variables[idx] if idx < len(variables) else f"x{idx + 1}"
                    row[var_name] = round(float(val), 5)
                row["Step Error"] = (
                    f"{entry['step_error']:.3e}" if entry["step_error"] is not None else "Initial"
                )
                row["Residual ||AX−B||₂"] = f"{entry['residual_norm']:.3e}"
                hist_rows.append(row)

            st.dataframe(pd.DataFrame(hist_rows), width="stretch", hide_index=True)

            if len(result.iteration_history) > 1:
                iters = [e["iteration"] for e in result.iteration_history]
                res_vals = [max(float(e["residual_norm"]), 1e-16) for e in result.iteration_history]
                step_iters = [e["iteration"] for e in result.iteration_history if e["step_error"] is not None]
                step_vals = [max(float(e["step_error"]), 1e-16) for e in result.iteration_history if e["step_error"] is not None]

                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=iters,
                        y=res_vals,
                        mode="lines+markers",
                        name="Residual Norm ||AX^(k)−B||₂",
                        line=dict(color="#C9785B", width=2.5),
                        marker=dict(size=6, color="#C9785B"),
                    )
                )
                if step_vals:
                    fig.add_trace(
                        go.Scatter(
                            x=step_iters,
                            y=step_vals,
                            mode="lines+markers",
                            name="Step Error ||x^(k)−x^(k−1)||_∞",
                            line=dict(color="#6E856D", width=2.2, dash="dot"),
                            marker=dict(size=5, color="#6E856D"),
                        )
                    )
                fig.update_layout(
                    title=dict(text="Iterative Convergence Behaviour (Log Scale)", font=dict(color="#49372F", size=14)),
                    paper_bgcolor="rgba(255,255,255,0)",
                    plot_bgcolor="#FFFDFB",
                    height=320,
                    margin=dict(l=54, r=20, t=50, b=46),
                    xaxis=dict(title="Iteration (k)", gridcolor="#EFE3DA", tickfont=dict(color="#755C50")),
                    yaxis=dict(
                        title="Norm (Log Scale)",
                        type="log",
                        gridcolor="#EFE3DA",
                        tickfont=dict(color="#755C50"),
                    ),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
                )
                st.plotly_chart(
                    fig,
                    width="stretch",
                    key=f"conv_{result.algorithm_key}",
                    config={
                        "displayModeBar": True,
                        "displaylogo": False,
                        "modeBarButtonsToRemove": ["lasso2d", "select2d"],
                    },
                )
        return

    # Direct methods progressive disclosure
    if result.initial_augmented is not None or result.steps:
        with st.expander("Step-by-Step Row Operations & Intermediate Matrices", expanded=False):
            if result.initial_augmented is not None:
                st.markdown("**Initial Augmented Matrix $[A \\mid B]$**")
                st.dataframe(_matrix_df(result.initial_augmented, variables, has_rhs=True), width="stretch")

            for idx, step in enumerate(result.steps, start=1):
                render_clean_html(
                    f"""
                    <div class="t1-step-card">
                        <div class="t1-card-title">Step {idx}: {step['title']}</div>
                        <p class="t1-card-text">
                            <strong>Operation:</strong> <code>{step['operation']}</code> &nbsp;|&nbsp;
                            <strong>Pivot:</strong> <span class="t1-pivot-pill">({step['pivot_row']},{step['pivot_col']}) = {step['pivot_value']:g}</span><br/>
                            {step['description']}
                        </p>
                    </div>
                    """
                )
                has_rhs = len(step["matrix"][0]) == len(variables) + 1
                st.dataframe(_matrix_df(step["matrix"], variables, has_rhs=has_rhs), width="stretch")

            if result.final_augmented is not None and result.lu_factors is None:
                st.markdown("**Final Reduced Matrix**")
                st.dataframe(_matrix_df(result.final_augmented, variables, has_rhs=True), width="stretch")

    if result.lu_factors is not None:
        lu = result.lu_factors
        with st.expander("LU Factorization Matrices (PA = LU)", expanded=False):
            st.caption(f"Numerical verification ||PA − LU||_∞ = {lu['factorization_error_inf']:.3e}")
            c_p, c_l, c_u = st.columns(3, gap="medium")
            with c_p:
                st.markdown("**Permutation $P$**")
                st.dataframe(_matrix_df(lu["P"], variables, has_rhs=False), width="stretch")
            with c_l:
                st.markdown("**Lower $L$**")
                st.dataframe(_matrix_df(lu["L"], variables, has_rhs=False), width="stretch")
            with c_u:
                st.markdown("**Upper $U$**")
                st.dataframe(_matrix_df(lu["U"], variables, has_rhs=False), width="stretch")

    if result.back_substitution_steps:
        with st.expander("Substitution & Solution Extraction Steps", expanded=False):
            eq_html = "<br/>".join(result.back_substitution_steps)
            st.markdown(f'<div class="t1-eq-box">{eq_html}</div>', unsafe_allow_html=True)
