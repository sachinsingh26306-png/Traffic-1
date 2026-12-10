"""
Page 4: Interactive Algorithm Solver Page (Peach Atelier).
Clean Direct vs. Iterative grouping, answers-first display, and expandable working.
"""

import pandas as pd
import streamlit as st

from algorithms import get_algorithm_spec, get_algorithm_specs
from algorithms.solver_engine import solve_system
from components.sidebar import navigate_to
from components.solver_results import render_solver_result
from components.ui_components import (
    render_diagonal_dominance_panel,
    render_divider,
    render_info_card,
    render_page_hero,
)
from core.diagnostics import analyze_diagonal_dominance
from core.exporter import build_markdown_report, build_solution_csv
from core.matrix_builder import (
    build_linear_system,
    build_network_conservation_system,
    matrix_to_text,
    vector_to_text,
)
from core.state import (
    clear_computed_results,
    set_active_model,
    store_estimated_network_flows,
)
from core.validation import parse_matrix_text, parse_vector_text, validate_linear_system
from data.sample_data import (
    DEFAULT_NETWORK_ID,
    get_demo_networks,
    get_educational_matrix_model,
    get_educational_scenarios,
    get_network_by_id,
)


def render() -> None:
    """Render the interactive Algorithm Solver page."""
    if "active_linear_model" not in st.session_state or st.session_state["active_linear_model"] is None:
        set_active_model(build_network_conservation_system(get_network_by_id(DEFAULT_NETWORK_ID)))

    active_model = st.session_state["active_linear_model"]
    scenarios = get_educational_scenarios()
    networks = get_demo_networks()

    render_page_hero(
        eyebrow="STEP 3 · NUMERICAL SOLVER ENGINE",
        title="Algorithm Solver",
        subtitle="Select a scenario, run any Direct or Iterative solver, and inspect answers or step-by-step working.",
        dataset_label=active_model.source_label,
    )

    # 1. Scenario / Preset Loader & Reset Controls
    st.subheader("1. Scenario & System Input")
    scenario_options = ["Keep Active System"] + [s.name for s in scenarios.values()] + [
        f"Network: {net.name}" for net in networks.values()
    ]

    def _on_solver_preset_change() -> None:
        chosen = st.session_state.get("solver_preset_selector", "Keep Active System")
        sc = next((s for s in scenarios.values() if s.name == chosen), None)
        if sc is not None:
            set_active_model(sc.model)
            return
        if chosen.startswith("Network: "):
            net_name = chosen.replace("Network: ", "", 1)
            net = next((n for n in networks.values() if n.name == net_name), None)
            if net is not None:
                set_active_model(build_network_conservation_system(net))

    st.selectbox(
        "Load Educational Scenario or Network",
        options=scenario_options,
        key="solver_preset_selector",
        on_change=_on_solver_preset_change,
    )

    def _on_reset_matrix() -> None:
        set_active_model(build_network_conservation_system(get_network_by_id(DEFAULT_NETWORK_ID)))
        clear_computed_results()
        st.session_state["solver_preset_selector"] = "Keep Active System"

    c_rst, c_clr = st.columns(2, gap="medium")
    with c_rst:
        st.button(
            "Reset Matrix to Default",
            key="solver_reset_btn",
            width="stretch",
            on_click=_on_reset_matrix,
        )
    with c_clr:
        if st.button("Clear Computed Results", key="solver_clear_btn", width="stretch"):
            clear_computed_results()
            st.rerun()

    active_model = st.session_state["active_linear_model"]
    matched_scenario = next(
        (s for s in scenarios.values() if s.model.source_label == active_model.source_label),
        None,
    )
    if matched_scenario is not None:
        render_info_card(
            f"{matched_scenario.name} ({matched_scenario.category})",
            (
                f"<strong>Traffic Context:</strong> {matched_scenario.traffic_context}<br/>"
                f"<strong>What to Observe:</strong> {matched_scenario.what_to_observe}"
            ),
        )

    with st.expander("Edit Coefficient Matrix A & Constant Vector B", expanded=False):
        c_ed_a, c_ed_b = st.columns([1.8, 1.0], gap="medium")
        with c_ed_a:
            raw_a = st.text_area(
                "Coefficient Matrix A",
                value=matrix_to_text(active_model.matrix_a),
                height=130,
                key="solver_edit_a",
            )
        with c_ed_b:
            raw_b = st.text_area(
                "Constant Vector B",
                value=vector_to_text(active_model.vector_b),
                height=130,
                key="solver_edit_b",
            )

        if st.button("Apply Edited Matrix", key="solver_apply_edit_btn"):
            mat_a, err_a = parse_matrix_text(raw_a)
            vec_b, err_b = parse_vector_text(raw_b)
            if err_a or err_b:
                for err in err_a + err_b:
                    st.error(err)
            else:
                val = validate_linear_system(mat_a, vec_b)
                if not val.is_valid:
                    for err in val.errors:
                        st.error(err)
                else:
                    n_cols = val.matrix_a.shape[1]
                    vars_list = (
                        active_model.variables
                        if len(active_model.variables) == n_cols
                        else [f"x{i + 1}" for i in range(n_cols)]
                    )
                    edited_model = build_linear_system(
                        matrix_a=val.matrix_a,
                        vector_b=val.vector_b,
                        variables=vars_list,
                        title="Solver Custom Linear System",
                        subtitle="Edited directly in Algorithm Solver",
                        source_label="Custom Solver Input",
                    )
                    set_active_model(edited_model)
                    active_model = st.session_state["active_linear_model"]
                    st.success("Updated active AX = B system and cleared previous results.")

    render_divider()

    # 2. Method Selection & Active Matrix Summary
    specs = get_algorithm_specs()
    spec_map = {s.key: s for s in specs}

    col_sel, col_summary = st.columns([1.15, 1.0], gap="large")

    with col_sel:
        st.subheader("2. Algorithm Selection")
        selected_key = st.selectbox(
            "Choose Direct or Iterative Method",
            options=[s.key for s in specs],
            format_func=lambda k: f"[{spec_map[k].category}]  {spec_map[k].name}",
            key="solver_method_select",
        )
        spec = get_algorithm_spec(selected_key)

        render_info_card(
            f"{spec.name} · {spec.category} Method",
            (
                f"{spec.description}<br/><br/>"
                f"<strong>Complexity:</strong> {spec.complexity} &nbsp;|&nbsp; "
                f"<strong>Requirement:</strong> {spec.requirements}"
            ),
        )

        initial_guess_arr = None
        tol_val = 1e-6
        max_iter_val = 100

        if spec.requires_initial_guess:
            dom = analyze_diagonal_dominance(active_model.matrix_a)
            render_diagonal_dominance_panel(dom, expanded=False)
            st.markdown("**Iterative Solver Settings**")
            p1, p2 = st.columns(2, gap="small")
            with p1:
                tol_val = float(
                    st.number_input(
                        "Tolerance (ε)",
                        min_value=1e-12,
                        max_value=1.0,
                        value=1e-6,
                        format="%.1e",
                        key="solver_tol_input",
                    )
                )
            with p2:
                max_iter_val = int(
                    st.number_input(
                        "Max Iterations",
                        min_value=1,
                        max_value=10000,
                        value=100,
                        step=10,
                        key="solver_max_iter_input",
                    )
                )

            default_x0 = ", ".join(["0"] * active_model.num_unknowns)
            raw_x0 = st.text_input(
                f"Initial Guess X^(0) ({active_model.num_unknowns} values)",
                value=default_x0,
                key="solver_x0_input",
            )
            parsed_x0, x0_errs = parse_vector_text(raw_x0, label="Initial Guess X^(0)")
            if x0_errs:
                for err in x0_errs:
                    st.error(err)
            elif parsed_x0.shape[0] != active_model.num_unknowns:
                st.error(
                    f"Initial guess must have {active_model.num_unknowns} entries "
                    f"(received {parsed_x0.shape[0]})."
                )
            else:
                initial_guess_arr = parsed_x0

    with col_summary:
        st.subheader("3. Active System [A | B]")
        m_df = pd.DataFrame(
            active_model.matrix_a,
            index=active_model.equation_labels,
            columns=active_model.variables,
        )
        m_df["B (RHS)"] = active_model.vector_b
        st.dataframe(m_df, width="stretch")

        diag_preview = ", ".join(
            f"a({i+1},{i+1}) = {active_model.matrix_a[i, i]:g}"
            for i in range(min(active_model.num_equations, active_model.num_unknowns))
        )
        st.caption(
            f"{active_model.num_equations} × {active_model.num_unknowns} ({active_model.system_type_label}) · "
            f"Diagonal: {diag_preview}"
        )

    render_divider()

    # 4. Solve & Compare Actions
    col_btn, col_cmp = st.columns(2, gap="medium")
    with col_btn:
        solve_clicked = st.button(
            f"Solve with {spec.name}",
            type="primary",
            width="stretch",
            key="solver_execute_btn",
        )
    with col_cmp:
        if st.button("Compare All Algorithms", width="stretch", key="solver_to_perf_btn"):
            navigate_to("performance")
            st.rerun()

    if solve_clicked:
        if spec.requires_initial_guess and initial_guess_arr is None:
            st.error("Please provide a valid finite initial guess vector X^(0) before solving.")
        else:
            with st.spinner(f"Running {spec.name}..."):
                result = solve_system(
                    algorithm_key=spec.key,
                    matrix_a=active_model.matrix_a,
                    vector_b=active_model.vector_b,
                    initial_guess=initial_guess_arr,
                    tol=tol_val,
                    max_iterations=max_iter_val,
                )
            st.session_state["last_solver_result"] = result
            st.session_state["last_solver_vars"] = active_model.variables
            if result.success and result.solution is not None:
                store_estimated_network_flows(active_model.variables, result.solution)
            else:
                store_estimated_network_flows(active_model.variables, None)

    if "last_solver_result" in st.session_state:
        last_res = st.session_state["last_solver_result"]
        last_vars = st.session_state.get("last_solver_vars", active_model.variables)

        render_divider()
        render_solver_result(last_res, last_vars)

        render_divider()
        st.subheader("Export Results")
        exp1, exp2 = st.columns(2, gap="medium")
        with exp1:
            md_report = build_markdown_report(active_model, solver_result=last_res)
            st.download_button(
                label="Download Solution Report (.md)",
                data=md_report,
                file_name="traffic1_solver_report.md",
                mime="text/markdown",
                width="stretch",
                key="solver_download_md",
            )
        with exp2:
            csv_data = build_solution_csv(active_model, last_res)
            st.download_button(
                label="Download Solution Table (.csv)",
                data=csv_data,
                file_name="traffic1_solver_solution.csv",
                mime="text/csv",
                width="stretch",
                key="solver_download_csv",
            )
