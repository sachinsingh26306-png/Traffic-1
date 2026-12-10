"""
Matrix and equation display components for Traffic1 (Peach Atelier).
Includes Rouché–Capelli rank strip, condition number κ(A), and diagonal dominance.
"""

import numpy as np
import pandas as pd
import streamlit as st

from components.ui_components import render_badge, render_clean_html, render_diagonal_dominance_panel
from core.diagnostics import (
    analyze_condition_number,
    analyze_diagonal_dominance,
    analyze_rouche_capelli,
)
from core.matrix_builder import LinearSystemModel


def _format_num(val: float) -> str:
    """Format float cleanly without trailing .0 when integral."""
    if np.isclose(val, round(val)):
        return str(int(round(val)))
    return f"{val:.4g}"


def _matrix_to_latex(matrix: np.ndarray) -> str:
    rows = [" & ".join(_format_num(float(v)) for v in row) for row in matrix]
    body = r" \\ ".join(rows)
    return rf"\begin{{bmatrix}} {body} \end{{bmatrix}}"


def _vector_to_latex(items: list[str]) -> str:
    body = r" \\ ".join(items)
    return rf"\begin{{bmatrix}} {body} \end{{bmatrix}}"


def render_ax_equals_b(model: LinearSystemModel) -> None:
    """Render the AX = B formulation with Rouché–Capelli, κ(A), and diagonal dominance diagnostics."""
    rc = analyze_rouche_capelli(model.matrix_a, model.vector_b)
    cond = analyze_condition_number(model.matrix_a)
    dom = analyze_diagonal_dominance(model.matrix_a)
    sys_kind = "Homogeneous (B = 0)" if rc.is_homogeneous else "Non-Homogeneous (B ≠ 0)"

    # Feature 1: Rouché–Capelli 4-item horizontal strip + 1-line rule caption
    rc_badge = render_badge(rc.badge_label, rc.badge_tone)
    render_clean_html(
        f"""
        <div class="t1-status-strip">
            <span class="t1-status-item"><strong>rank(A):</strong> {rc.rank_a}</span>
            <span class="t1-status-item"><strong>rank([A|B]):</strong> {rc.rank_ab}</span>
            <span class="t1-status-item"><strong>Unknowns (n):</strong> {rc.num_unknowns}</span>
            <span class="t1-status-item"><strong>Type:</strong> {sys_kind}</span>
            <span class="t1-status-item">{rc_badge}</span>
        </div>
        """
    )
    st.caption(rc.rule_caption)

    # Features 2 & 3: Balanced 2-column diagnostic cards
    col_cond, col_dom = st.columns(2, gap="medium")
    with col_cond:
        cond_badge = render_badge(f"κ(A) = {cond.formatted_value} · {cond.stability_label}", cond.tone)
        render_clean_html(
            f"""
            <div class="t1-card" style="min-height: 112px;">
                <div class="t1-card-title">Numerical Conditioning</div>
                <div style="margin: 0.3rem 0 0.45rem 0;">{cond_badge}</div>
                <p class="t1-card-text" style="font-size: 0.8rem;">{cond.tooltip}</p>
            </div>
            """
        )

    with col_dom:
        dom_badge = render_badge(dom.badge_label, dom.tone)
        render_clean_html(
            f"""
            <div class="t1-card" style="min-height: 112px;">
                <div class="t1-card-title">Iterative Convergence Check</div>
                <div style="margin: 0.3rem 0 0.45rem 0;">{dom_badge}</div>
                <p class="t1-card-text" style="font-size: 0.8rem;">Applies to Jacobi &amp; Gauss-Seidel iterative methods.</p>
            </div>
            """
        )

    if dom.applicable and dom.rows:
        with st.expander("Inspect Row-by-Row Diagonal Dominance", expanded=False):
            df_dom = pd.DataFrame(
                [
                    {
                        "Row": f"R{r.row_index}",
                        "|a_ii|": round(r.diag_abs, 4),
                        "Sum of Off-Diagonals": round(r.off_diag_sum, 4),
                        "Status": r.status,
                    }
                    for r in dom.rows
                ]
            )
            st.dataframe(df_dom, width="stretch", hide_index=True)

    # Symbolic LaTeX equation AX = B
    st.markdown("#### Matrix Equation  $AX = B$")
    a_tex = _matrix_to_latex(model.matrix_a)
    x_tex = _vector_to_latex(model.variables)
    b_tex = _vector_to_latex([_format_num(float(v)) for v in model.vector_b])
    st.latex(rf"{a_tex} {x_tex} = {b_tex}")

    if model.expected_reference_note:
        st.info(model.expected_reference_note)

    # Distinct styling for A, X, and B with generous spacing
    c_a, c_x, c_b = st.columns([2.0, 0.95, 1.15], gap="medium")

    with c_a:
        st.markdown('<span class="t1-role-badge t1-role-a">A — Coefficient Matrix</span>', unsafe_allow_html=True)
        df_a = pd.DataFrame(
            np.round(model.matrix_a, 4),
            index=model.equation_labels,
            columns=model.variables,
        )
        st.dataframe(df_a, width="stretch")

    with c_x:
        st.markdown('<span class="t1-role-badge t1-role-x">X — Unknown Flows</span>', unsafe_allow_html=True)
        df_x = pd.DataFrame(
            {"Variable": model.variables, "Role": ["Unknown" for _ in model.variables]}
        )
        st.dataframe(df_x, width="stretch", hide_index=True)

    with c_b:
        st.markdown('<span class="t1-role-badge t1-role-b">B — Measurements</span>', unsafe_allow_html=True)
        df_b = pd.DataFrame(
            {"Constraint": model.equation_labels, "Value": np.round(model.vector_b, 4)}
        )
        st.dataframe(df_b, width="stretch", hide_index=True)

    with st.expander("View Expanded Linear Equations", expanded=True):
        eq_lines = model.format_equations()
        rendered_eqs = "<br/>".join(
            f"<span style='color:#755C50;'>({idx})</span> &nbsp; {eq}"
            for idx, eq in enumerate(eq_lines, start=1)
        )
        st.markdown(f'<div class="t1-eq-box">{rendered_eqs}</div>', unsafe_allow_html=True)
