"""
Page 3: Matrix Modelling Page (AX = B) for Traffic1 (Peach Atelier).
"""

import streamlit as st

from components.matrix_display import render_ax_equals_b
from components.sidebar import navigate_to
from components.ui_components import render_divider, render_info_card, render_page_hero
from core.matrix_builder import (
    build_linear_system,
    build_network_conservation_system,
    matrix_to_text,
    vector_to_text,
)
from core.state import set_active_model
from core.validation import parse_matrix_text, parse_vector_text, validate_linear_system
from data.sample_data import (
    DEFAULT_NETWORK_ID,
    get_diagonally_dominant_preset,
    get_educational_matrix_model,
    get_network_by_id,
)


def render() -> None:
    """Render the Matrix Modelling page."""
    render_page_hero(
        eyebrow="STEP 2 · LINEAR SYSTEM FORMULATION",
        title="Matrix Modelling (AX = B)",
        subtitle="Translate traffic constraints into AX = B, verify rank and classification, or enter custom matrices.",
    )

    mode = st.radio(
        "Select Linear System Source",
        options=[
            "Simplified Educational Measurement Model (Default 3×3)",
            "Active Traffic Network Conservation System",
            "Diagonally Dominant Educational Preset (3×3)",
            "Custom Matrix Input (User-Defined AX = B)",
        ],
        horizontal=False,
        key="modelling_source_mode",
    )

    active_model = None

    if mode == "Simplified Educational Measurement Model (Default 3×3)":
        active_model = get_educational_matrix_model()
        st.caption(
            "Simplified educational measurement model with unique solution (x = 80, y = 70, z = 60)."
        )

    elif mode == "Active Traffic Network Conservation System":
        network_id = st.session_state.get("selected_network_id", DEFAULT_NETWORK_ID)
        network = get_network_by_id(network_id)
        active_model = build_network_conservation_system(network)
        st.caption(
            f"Derived from flow conservation (Outflow − Inflow = 0) at intersections in {network.name}."
        )

    elif mode == "Diagonally Dominant Educational Preset (3×3)":
        active_model = get_diagonally_dominant_preset()
        st.caption(
            "Strictly diagonally dominant 3×3 preset designed for Jacobi and Gauss-Seidel convergence."
        )

    else:
        st.subheader("Custom Matrix Input")
        st.caption("Enter rows on separate lines and numbers separated by spaces or commas.")

        default_edu = get_educational_matrix_model()
        if "custom_a_text" not in st.session_state:
            st.session_state["custom_a_text"] = matrix_to_text(default_edu.matrix_a)
        if "custom_b_text" not in st.session_state:
            st.session_state["custom_b_text"] = vector_to_text(default_edu.vector_b)
        if "custom_vars_text" not in st.session_state:
            st.session_state["custom_vars_text"] = ", ".join(default_edu.variables)

        if st.button("Reset Custom Matrix to 3×3 Default", key="modelling_reset_custom"):
            st.session_state["custom_a_text"] = matrix_to_text(default_edu.matrix_a)
            st.session_state["custom_b_text"] = vector_to_text(default_edu.vector_b)
            st.session_state["custom_vars_text"] = ", ".join(default_edu.variables)
            st.rerun()

        col_in_a, col_in_b = st.columns([1.8, 1.0], gap="medium")
        with col_in_a:
            raw_a = st.text_area(
                "Coefficient Matrix A (each line = one equation row)",
                value=st.session_state["custom_a_text"],
                height=140,
                key="custom_a_input",
            )
        with col_in_b:
            raw_b = st.text_area(
                "Constant Vector B (one entry per equation)",
                value=st.session_state["custom_b_text"],
                height=140,
                key="custom_b_input",
            )

        raw_vars = st.text_input(
            "Optional Variable Names (comma-separated, e.g. x1, x2, x3)",
            value=st.session_state["custom_vars_text"],
            key="custom_vars_input",
        )

        st.session_state["custom_a_text"] = raw_a
        st.session_state["custom_b_text"] = raw_b
        st.session_state["custom_vars_text"] = raw_vars

        mat_a, err_a = parse_matrix_text(raw_a)
        vec_b, err_b = parse_vector_text(raw_b)

        parse_errors = err_a + err_b
        if parse_errors:
            for err in parse_errors:
                st.error(err)
        else:
            validation = validate_linear_system(mat_a, vec_b)
            if not validation.is_valid:
                for err in validation.errors:
                    st.error(err)
            else:
                for warn in validation.warnings:
                    st.warning(warn)

                parsed_vars = [v.strip() for v in raw_vars.split(",") if v.strip()]
                n_cols = validation.matrix_a.shape[1]
                if len(parsed_vars) != n_cols:
                    if raw_vars.strip():
                        st.info(
                            f"Variable list count ({len(parsed_vars)}) does not match {n_cols} "
                            f"columns in Matrix A; defaulting to x1..x{n_cols}."
                        )
                    parsed_vars = [f"x{i + 1}" for i in range(n_cols)]

                active_model = build_linear_system(
                    matrix_a=validation.matrix_a,
                    vector_b=validation.vector_b,
                    variables=parsed_vars,
                    title="Custom User-Defined Linear System",
                    subtitle="Validated user-entered coefficient matrix A and vector B",
                    source_label="Custom Matrix Input",
                    notes="User-entered linear system validated for dimension and numeric consistency.",
                )

    if active_model is not None:
        set_active_model(active_model)
        render_divider()
        validation_check = validate_linear_system(active_model.matrix_a, active_model.vector_b)
        for warn in validation_check.warnings:
            st.warning(warn)
        render_ax_equals_b(active_model)

        render_divider()
        c_btn, c_txt = st.columns([0.55, 1.45], gap="medium")
        with c_btn:
            if st.button("Send System to Algorithm Solver", type="primary", width="stretch", key="modelling_to_solver"):
                navigate_to("solver")
                st.rerun()
        with c_txt:
            st.caption("Transfers the active validated AX = B system directly to the Algorithm Solver.")
