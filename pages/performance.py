"""
Page 5: Advanced Analytics & Multi-Algorithm Comparison (Peach Atelier).
Auto-populates real computed metrics on first load and fixes Iterative status labels.
"""

from typing import Dict
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from algorithms import SolverResult, get_algorithm_specs
from algorithms.solver_engine import compare_algorithms
from components.ui_components import (
    render_divider,
    render_info_card,
    render_kpi_card,
    render_page_hero,
)
from core.exporter import build_comparison_csv, build_markdown_report
from core.matrix_builder import build_network_conservation_system
from core.state import clear_computed_results, set_active_model, store_estimated_network_flows
from core.validation import classify_linear_system
from data.sample_data import (
    DEFAULT_NETWORK_ID,
    get_educational_scenarios,
    get_network_by_id,
)


def render() -> None:
    """Render the Performance Analysis & Multi-Algorithm Comparison page."""
    if "active_linear_model" not in st.session_state or st.session_state["active_linear_model"] is None:
        set_active_model(build_network_conservation_system(get_network_by_id(DEFAULT_NETWORK_ID)))

    active_model = st.session_state["active_linear_model"]
    scenarios = get_educational_scenarios()

    render_page_hero(
        eyebrow="STEP 4 · ALGORITHM COMPARISON & ANALYTICS",
        title="Performance Analysis",
        subtitle="Compare Direct and Iterative methods side-by-side on accuracy, residual error, convergence, and runtime.",
        dataset_label=active_model.source_label,
    )

    specs = get_algorithm_specs()
    spec_map = {s.key: s for s in specs}

    def _on_perf_preset_change() -> None:
        chosen_name = st.session_state.get("perf_preset_select", "Active System")
        sc = next((s for s in scenarios.values() if s.name == chosen_name), None)
        if sc is not None:
            set_active_model(sc.model)

    col_src, col_alg = st.columns([1.0, 1.3], gap="large")
    with col_src:
        scenario_names = ["Active System"] + [s.name for s in scenarios.values()]
        st.selectbox(
            "Benchmark Scenario",
            options=scenario_names,
            key="perf_preset_select",
            on_change=_on_perf_preset_change,
        )
        active_model = st.session_state["active_linear_model"]

        p1, p2 = st.columns(2, gap="small")
        with p1:
            tol = float(
                st.number_input(
                    "Tolerance (ε)",
                    min_value=1e-12,
                    max_value=1.0,
                    value=1e-6,
                    format="%.1e",
                    key="perf_tol",
                )
            )
        with p2:
            max_iter = int(
                st.number_input(
                    "Max Iterations",
                    min_value=1,
                    max_value=5000,
                    value=100,
                    step=10,
                    key="perf_max_iter",
                )
            )

    with col_alg:
        selected_keys = st.multiselect(
            "Algorithms to Compare (Direct & Iterative)",
            options=[s.key for s in specs],
            default=[s.key for s in specs],
            format_func=lambda k: f"[{spec_map[k].category}]  {spec_map[k].name}",
            key="perf_alg_multiselect",
        )
        b_run, b_clr = st.columns(2, gap="small")
        with b_run:
            run_cmp = st.button(
                "Run Comparison",
                type="primary",
                width="stretch",
                key="perf_run_btn",
            )
        with b_clr:
            if st.button("Clear Results", width="stretch", key="perf_clear_btn"):
                clear_computed_results()
                st.session_state["perf_cleared_explicitly"] = True
                st.rerun()

    # Auto-run comparison on initial page visit (unless user explicitly cleared)
    should_auto_run = (
        "last_comparison_results" not in st.session_state
        and not st.session_state.get("perf_cleared_explicitly", False)
        and bool(selected_keys)
    )

    if run_cmp or should_auto_run:
        if not selected_keys:
            st.warning("Select at least one algorithm to compare.")
        else:
            st.session_state["perf_cleared_explicitly"] = False
            cmp_results = compare_algorithms(
                algorithm_keys=selected_keys,
                matrix_a=active_model.matrix_a,
                vector_b=active_model.vector_b,
                tol=tol,
                max_iterations=max_iter,
            )
            st.session_state["last_comparison_results"] = cmp_results
            st.session_state["last_comparison_vars"] = active_model.variables
            for res in cmp_results.values():
                if res.success and res.solution is not None:
                    store_estimated_network_flows(active_model.variables, res.solution)
                    break

    results: Dict[str, SolverResult] | None = st.session_state.get("last_comparison_results")
    comp_vars = st.session_state.get("last_comparison_vars", active_model.variables)

    render_divider()

    # System Information Strip (clean 3 + 2 grid)
    cls = classify_linear_system(active_model.matrix_a, active_model.vector_b)
    success_count = sum(1 for r in results.values() if r.success) if results else 0

    st.subheader("System Information")
    s1, s2, s3 = st.columns(3, gap="medium")
    with s1:
        render_kpi_card("Equations (m)", str(cls.num_equations), f"Matrix shape: {cls.num_equations} × {cls.num_unknowns}")
    with s2:
        render_kpi_card("Unknowns (n)", str(cls.num_unknowns), f"Variables: {', '.join(active_model.variables)}")
    with s3:
        render_kpi_card("Matrix Rank", f"{cls.rank_a}", f"rank([A|B]) = {cls.rank_augmented}")

    s4, s5 = st.columns(2, gap="medium")
    with s4:
        render_kpi_card("Classification", cls.classification.title(), cls.classification_label, tone="accent")
    with s5:
        render_kpi_card(
            "Algorithms Solved",
            f"{success_count} / {len(results)}" if results else "0 / 0",
            "Executed successfully" if results else "Click Run Comparison above",
            tone="sage" if success_count > 0 else "default",
        )

    if not results:
        render_divider()
        render_info_card(
            "Ready to Compare Algorithms",
            "Click <strong>Run Comparison</strong> above to compute execution times, solution accuracy, residual norms, and iterative convergence curves.",
        )
        return

    render_divider()

    # Helpful diagnostic banner if no solver could produce a solution (e.g. Inconsistent / Infinite)
    if success_count == 0:
        st.warning(
            f"**No Unique Solution Exists ({cls.classification_label}):** {cls.explanation} "
            "Switch to **0. Downtown Arterial Sector** or **1. Unique Solution** above to compare solved flows and convergence charts."
        )

    # Reference solution for numerical difference check
    ref_solution = None
    ref_name = None
    for key in ["gaussian", "gauss_jordan", "lu_decomposition", "gauss_seidel", "jacobi"]:
        res = results.get(key)
        if res and res.success and res.solution is not None:
            ref_solution = np.asarray(res.solution, dtype=float)
            ref_name = res.algorithm_name
            break

    tab_sum, tab_exec_res, tab_sol, tab_conv, tab_exp = st.tabs(
        [
            "Summary Table",
            "Runtime & Residuals",
            "Solution Comparison",
            "Iterative Convergence",
            "Export Report",
        ]
    )

    with tab_sum:
        summary_rows = []
        for key, res in results.items():
            spec = spec_map[key]
            sol_preview = ", ".join(f"{v:.4g}" for v in res.solution) if res.solution is not None else "—"
            diff_str = "—"
            if res.solution is not None and ref_solution is not None and len(res.solution) == len(ref_solution):
                diff = float(np.linalg.norm(np.asarray(res.solution) - ref_solution, ord=np.inf))
                diff_str = f"{diff:.3e}"

            if spec.category == "Direct":
                iter_cell = "Direct"
            elif res.iterations is not None:
                iter_cell = str(res.iterations)
            else:
                iter_cell = "Skipped"

            summary_rows.append(
                {
                    "Algorithm": res.algorithm_name,
                    "Type": spec.category,
                    "Status": res.status,
                    "Iterations": iter_cell,
                    "Residual ||AX−B||₂": f"{res.residual_norm:.3e}" if res.residual_norm is not None else "—",
                    f"Diff vs {ref_name or 'Ref'}": diff_str,
                    "Time (ms)": f"{res.execution_time_ms:.3f}" if res.execution_time_ms is not None else "—",
                    f"Solution ({', '.join(comp_vars)})": sol_preview,
                }
            )
        st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    with tab_exec_res:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            t_names = [res.algorithm_name.replace(" Iterative Method", "").replace(" Elimination", "") for res in results.values()]
            t_vals = [res.execution_time_ms or 0.0 for res in results.values()]
            t_colors = ["#C9785B" if spec_map[k].category == "Direct" else "#F2BFA7" for k in results.keys()]

            fig_time = go.Figure(
                go.Bar(
                    x=t_names,
                    y=t_vals,
                    marker_color=t_colors,
                    text=[f"{v:.3f} ms" for v in t_vals],
                    textposition="outside",
                )
            )
            fig_time.update_layout(
                title=dict(text="Execution Time Comparison (ms)", font=dict(color="#49372F", size=14)),
                paper_bgcolor="rgba(255,255,255,0)",
                plot_bgcolor="#FFFDFB",
                height=340,
                margin=dict(l=52, r=20, t=54, b=50),
                xaxis=dict(tickfont=dict(color="#49372F", size=11), linecolor="#EFE3DA"),
                yaxis=dict(title="Time (ms)", gridcolor="#EFE3DA", tickfont=dict(color="#755C50")),
            )
            st.plotly_chart(fig_time, width="stretch", key="perf_time_chart", config={"displayModeBar": True, "displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})
            st.caption("Execution times depend on matrix size, Python overhead, and hardware.")

        with c2:
            r_names, r_vals, r_colors = [], [], []
            for key, res in results.items():
                if res.residual_norm is not None:
                    r_names.append(res.algorithm_name.replace(" Iterative Method", "").replace(" Elimination", ""))
                    r_vals.append(res.residual_norm)
                    r_colors.append("#C9785B" if spec_map[key].category == "Direct" else "#6E856D")

            if r_names:
                fig_res = go.Figure(
                    go.Bar(
                        x=r_names,
                        y=r_vals,
                        marker_color=r_colors,
                        text=[f"{r:.2e}" for r in r_vals],
                        textposition="outside",
                    )
                )
                fig_res.update_layout(
                    title=dict(text="Residual Norm ||AX − B||₂ (Lower = Better)", font=dict(color="#49372F", size=14)),
                    paper_bgcolor="rgba(255,255,255,0)",
                    plot_bgcolor="#FFFDFB",
                    height=340,
                    margin=dict(l=52, r=20, t=54, b=50),
                    xaxis=dict(tickfont=dict(color="#49372F", size=11), linecolor="#EFE3DA"),
                    yaxis=dict(title="||AX − B||₂", gridcolor="#EFE3DA", tickfont=dict(color="#755C50")),
                )
                st.plotly_chart(fig_res, width="stretch", key="perf_res_chart", config={"displayModeBar": True, "displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})
                st.caption("Residual accuracy measures equation fit (||AX − B||₂), distinct from iterative convergence.")
            else:
                st.info("No residual norms available because this system has no unique solution.")

    with tab_sol:
        solved_items = [(k, r) for k, r in results.items() if r.success and r.solution is not None]
        if solved_items:
            palette = ["#C9785B", "#6E856D", "#E29D7E", "#755C50", "#49372F"]
            fig_sol = go.Figure()
            for idx, (key, res) in enumerate(solved_items):
                fig_sol.add_trace(
                    go.Bar(
                        name=res.algorithm_name.replace(" Iterative Method", "").replace(" Elimination", ""),
                        x=comp_vars,
                        y=res.solution,
                        marker_color=palette[idx % len(palette)],
                    )
                )
            fig_sol.update_layout(
                barmode="group",
                title=dict(text="Estimated Unknown Flows by Algorithm", font=dict(color="#49372F", size=14)),
                paper_bgcolor="rgba(255,255,255,0)",
                plot_bgcolor="#FFFDFB",
                height=360,
                margin=dict(l=52, r=20, t=56, b=48),
                xaxis=dict(title="Unknown Variable", tickfont=dict(color="#49372F"), linecolor="#EFE3DA"),
                yaxis=dict(title="Estimated Flow (veh/hr)", gridcolor="#EFE3DA", tickfont=dict(color="#755C50")),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
            )
            st.plotly_chart(fig_sol, width="stretch", key="perf_sol_grouped_chart", config={"displayModeBar": True, "displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})
        else:
            st.info("No applicable algorithm produced a unique solution for this system.")

    with tab_conv:
        iter_traces = []
        for key, color in [("jacobi", "#C9785B"), ("gauss_seidel", "#6E856D")]:
            res = results.get(key)
            if res and res.iteration_history:
                iters = [e["iteration"] for e in res.iteration_history]
                res_vals = [max(float(e["residual_norm"]), 1e-16) for e in res.iteration_history]
                iter_traces.append(
                    go.Scatter(
                        x=iters,
                        y=res_vals,
                        mode="lines+markers",
                        name=f"{res.algorithm_name} ({res.status})",
                        line=dict(color=color, width=2.8),
                        marker=dict(size=6, color=color),
                    )
                )

        if iter_traces:
            fig_conv = go.Figure(iter_traces)
            fig_conv.update_layout(
                title=dict(text="Iterative Convergence: Residual Norm Across Iterations", font=dict(color="#49372F", size=14)),
                paper_bgcolor="rgba(255,255,255,0)",
                plot_bgcolor="#FFFDFB",
                height=350,
                margin=dict(l=54, r=20, t=54, b=48),
                xaxis=dict(title="Iteration (k)", gridcolor="#EFE3DA", tickfont=dict(color="#755C50")),
                yaxis=dict(title="Residual Norm (Log Scale)", type="log", gridcolor="#EFE3DA", tickfont=dict(color="#755C50")),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
            )
            st.plotly_chart(fig_conv, width="stretch", key="perf_conv_chart", config={"displayModeBar": True, "displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})

            for key in ["jacobi", "gauss_seidel"]:
                res = results.get(key)
                if res and res.convergence_reason:
                    if res.converged is False:
                        st.warning(f"**{res.algorithm_name} — Did Not Converge:** {res.convergence_reason}")
                    else:
                        render_info_card(f"{res.algorithm_name} Convergence", res.convergence_reason)
        else:
            st.info("Iterative history is unavailable for inconsistent/singular systems or when Jacobi/Gauss-Seidel are unselected.")

    with tab_exp:
        exp1, exp2 = st.columns(2, gap="medium")
        with exp1:
            md_cmp = build_markdown_report(active_model, comparison_results=results)
            st.download_button(
                label="Download Comparison Report (.md)",
                data=md_cmp,
                file_name="traffic1_comparison_report.md",
                mime="text/markdown",
                width="stretch",
                key="perf_download_md",
            )
        with exp2:
            csv_cmp = build_comparison_csv(comp_vars, results)
            st.download_button(
                label="Download Comparison Metrics (.csv)",
                data=csv_cmp,
                file_name="traffic1_comparison_metrics.csv",
                mime="text/csv",
                width="stretch",
                key="perf_download_csv",
            )
