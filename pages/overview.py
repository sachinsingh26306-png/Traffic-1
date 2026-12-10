"""
Page 1: Overview Dashboard for Traffic1 (Peach Atelier).
"""

import pandas as pd
import streamlit as st

from components.dashboard import render_network_kpis, render_quick_access_cards
from components.traffic_network import build_network_figure
from components.ui_components import render_divider, render_info_card, render_page_hero
from core.matrix_builder import build_network_conservation_system
from data.sample_data import DEFAULT_NETWORK_ID, get_network_by_id


def render() -> None:
    """Render the Overview Dashboard page."""
    network_id = st.session_state.get("selected_network_id", DEFAULT_NETWORK_ID)
    network = get_network_by_id(network_id)
    conservation_model = build_network_conservation_system(network)

    render_page_hero(
        eyebrow="TRAFFIC1 · SMART TRAFFIC FLOW ANALYTICS",
        title="Overview Dashboard",
        subtitle="Explore a simulated road network, understand its real-world value, and solve AX = B.",
        dataset_label=network.name,
    )

    st.subheader("Network Summary")
    render_network_kpis(network)

    render_divider()

    # Real-World Traffic Relevance Strip
    st.subheader("Why Linear Algebra Matters in Real-World Traffic")
    w1, w2, w3 = st.columns(3, gap="medium")
    with w1:
        render_info_card(
            "1. Reduce Sensor Hardware Cost",
            "Cities cannot install counters on every street. Placing counters on 6 links lets engineers compute the 4 unmonitored roads mathematically.",
            min_height=135,
        )
    with w2:
        render_info_card(
            "2. Estimate Missing Volumes",
            "Conservation at intersections (Cars In = Cars Out) builds AX = B so numerical solvers recover hourly traffic on unmonitored streets & ramps.",
            min_height=135,
        )
    with w3:
        render_info_card(
            "3. Spot Faulty Sensors & Load",
            "An inconsistent system flags broken counters in the field, while high estimated volumes identify bottlenecks for signal timing.",
            min_height=135,
        )

    render_divider()

    # Main Visual Row: Interactive Network + Known/Unknown Flow Summary
    col_preview, col_flows = st.columns([1.35, 1.0], gap="large")

    with col_preview:
        st.subheader("Network Topology Preview")
        all_est = st.session_state.get("estimated_network_flows") or {}
        net_vars = set(network.unknown_variables())
        matching_estimates = {k: v for k, v in all_est.items() if k in net_vars}
        fig = build_network_figure(network, compact=True, estimated_flows=matching_estimates)
        st.plotly_chart(
            fig,
            width="stretch",
            key="overview_network_preview",
            config={
                "scrollZoom": True,
                "displayModeBar": True,
                "displaylogo": False,
                "modeBarButtonsToRemove": ["lasso2d", "select2d"],
            },
        )

    with col_flows:
        st.subheader("Known vs. Unknown Flows")
        flow_rows = []
        for seg in network.road_segments:
            flow_rows.append(
                {
                    "Road": seg.id,
                    "Route": f"{seg.source} → {seg.target}",
                    "Status": "Known" if seg.is_known else "Unknown",
                    "Flow / Var": f"{seg.measured_flow:g} {seg.unit}" if seg.is_known else (seg.flow_variable or "?"),
                }
            )
        st.dataframe(pd.DataFrame(flow_rows), width="stretch", hide_index=True, height=280)

        render_info_card(
            "Active Model Readiness",
            f"Derived {conservation_model.num_equations} × {conservation_model.num_unknowns} system ({conservation_model.system_type_label}) ready for solver evaluation.",
        )

    with st.expander(
        f"Mathematical Model Preview: {conservation_model.num_equations} × {conservation_model.num_unknowns} ({conservation_model.system_type_label})",
        expanded=False,
    ):
        eq_lines = conservation_model.format_equations()
        rendered_eqs = "<br/>".join(
            f"<span style='color:#755C50;'>({idx})</span> &nbsp; {eq}"
            for idx, eq in enumerate(eq_lines, start=1)
        )
        st.markdown(f'<div class="t1-eq-box">{rendered_eqs}</div>', unsafe_allow_html=True)

    render_divider()

    st.subheader("Workflow Quick Navigation")
    render_quick_access_cards()
