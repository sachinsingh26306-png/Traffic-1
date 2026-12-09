"""
Overview dashboard section components for Traffic1 (Peach Atelier).
Clean 2-column grids for high readability and zero visual crowding.
"""

import streamlit as st

from components.sidebar import navigate_to
from components.ui_components import render_kpi_card
from core.traffic_model import TrafficNetwork


def render_network_kpis(network: TrafficNetwork) -> None:
    """Render the four live statistics cards in a spacious 2x2 grid."""
    r1_c1, r1_c2 = st.columns(2, gap="medium")
    with r1_c1:
        render_kpi_card(
            label="Intersections",
            value=str(network.num_intersections),
            meta="Internal junction nodes",
            tone="default",
        )
    with r1_c2:
        render_kpi_card(
            label="Road Segments",
            value=str(network.num_road_segments),
            meta="Total directed corridors",
            tone="default",
        )

    r2_c1, r2_c2 = st.columns(2, gap="medium")
    with r2_c1:
        render_kpi_card(
            label="Unknown Flows",
            value=str(network.num_unknown_flows),
            meta=f"Variables: {', '.join(network.unknown_variables())}",
            tone="accent",
        )
    with r2_c2:
        render_kpi_card(
            label="Known Measurements",
            value=str(network.num_measurements),
            meta="Boundary sensor readings",
            tone="sage",
        )


def render_quick_access_cards() -> None:
    """Render four quick-navigation cards in a clean 2x2 grid."""
    cards = [
        (
            "1. Explore Traffic Network",
            "Inspect intersections, known measurements, and unknown road variables.",
            "network",
            "Open Traffic Network",
        ),
        (
            "2. Build Matrix Model (AX = B)",
            "Inspect A, X, and B matrices, check rank, or enter custom equations.",
            "modelling",
            "Open Matrix Modelling",
        ),
        (
            "3. Solve Linear System",
            "Run Gaussian, Gauss-Jordan, LU Decomposition, Jacobi, or Gauss-Seidel.",
            "solver",
            "Open Algorithm Solver",
        ),
        (
            "4. Compare Numerical Methods",
            "Compare solution accuracy, residual norms, convergence, and runtime.",
            "performance",
            "Open Performance Analysis",
        ),
    ]

    for row_start in (0, 2):
        cols = st.columns(2, gap="medium")
        for col, (title, desc, target_page, btn_label) in zip(cols, cards[row_start : row_start + 2]):
            with col:
                st.markdown(
                    f"""
                    <div class="t1-card" style="min-height: 112px;">
                        <div class="t1-card-title">{title}</div>
                        <p class="t1-card-text">{desc}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(btn_label, key=f"quick_{target_page}", width="stretch"):
                    navigate_to(target_page)
                    st.rerun()
