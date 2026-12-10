"""
Page 2: Interactive Educational Traffic Network Page (Peach Atelier).
"""

import pandas as pd
import streamlit as st

from components.dashboard import render_network_kpis
from components.sidebar import navigate_to
from components.traffic_network import build_network_figure
from components.ui_components import render_badge, render_divider, render_info_card, render_page_hero
from core.diagnostics import analyze_physical_feasibility
from core.matrix_builder import build_network_conservation_system
from core.state import set_active_model
from core.validation import classify_linear_system
from data.sample_data import DEFAULT_NETWORK_ID, get_demo_networks, get_network_by_id


def render() -> None:
    """Render the Traffic Network page."""
    networks = get_demo_networks()
    network_ids = list(networks.keys())
    current_id = st.session_state.get("selected_network_id", DEFAULT_NETWORK_ID)
    if current_id not in network_ids:
        current_id = DEFAULT_NETWORK_ID
        st.session_state["selected_network_id"] = current_id

    st.session_state["network_page_selector"] = current_id

    def _sync_from_network_page() -> None:
        st.session_state["selected_network_id"] = st.session_state["network_page_selector"]

    selected_id = st.selectbox(
        "Select Educational Demonstration Network",
        options=network_ids,
        format_func=lambda nid: f"{networks[nid].name} — {networks[nid].subtitle}",
        key="network_page_selector",
        on_change=_sync_from_network_page,
    )

    network = get_network_by_id(selected_id)
    conservation_model = build_network_conservation_system(network)
    cls = classify_linear_system(conservation_model.matrix_a, conservation_model.vector_b)

    all_est = st.session_state.get("estimated_network_flows") or {}
    net_vars = set(network.unknown_variables())
    matching_estimates = {k: v for k, v in all_est.items() if k in net_vars}

    render_page_hero(
        eyebrow="STEP 1 · ROAD NETWORK TOPOLOGY",
        title="Traffic Network Simulator",
        subtitle="Inspect intersections, known measurements, and unknown flows before formulating AX = B.",
        dataset_label=network.name,
    )

    render_network_kpis(network)
    render_divider()

    col_graph, col_legend = st.columns([1.65, 1.0], gap="large")

    with col_graph:
        st.subheader("Directed Road Network")
        if matching_estimates:
            st.success("Showing solved estimated traffic flows from the active solver session.")
            neg_check = analyze_physical_feasibility(
                list(matching_estimates.values()),
                list(matching_estimates.keys()),
            )
            if neg_check is not None and not neg_check.is_feasible:
                neg_list = ", ".join(f"{k} = {v:.4g}" for k, v in neg_check.negative_entries)
                st.markdown(
                    f"<div style='margin-bottom:0.5rem;'>{render_badge(f'Negative Flow Warning: {neg_list}', 'terracotta')}</div>",
                    unsafe_allow_html=True,
                )
        fig = build_network_figure(network, compact=False, estimated_flows=matching_estimates)
        st.plotly_chart(
            fig,
            width="stretch",
            key="network_full_graph",
            config={
                "scrollZoom": True,
                "displayModeBar": True,
                "displaylogo": False,
                "modeBarButtonsToRemove": ["lasso2d", "select2d"],
            },
        )

    with col_legend:
        st.subheader("Legend & Actions")
        render_info_card(
            "Flow Color Guide",
            (
                "• <strong style='color:#C9785B;'>Terracotta Nodes</strong>: Road intersections.<br/>"
                "• <strong style='color:#6E856D;'>Sage Solid Arrows</strong>: Known measured flows.<br/>"
                "• <strong style='color:#E29D7E;'>Peach Dashed Arrows</strong>: Un-solved unknown flows.<br/>"
                "• <strong style='color:#C9785B;'>Terracotta Solid Arrows</strong>: Estimated flows (solved)."
            ),
        )
        render_info_card(
            f"Derived System: {cls.classification_label}",
            f"{conservation_model.num_equations} intersection equations in {conservation_model.num_unknowns} unknowns (rank = {cls.rank_a}).",
        )

        b1, b2 = st.columns(2, gap="small")
        with b1:
            if st.button("Inspect Matrix", key="net_to_modelling", width="stretch"):
                set_active_model(conservation_model)
                st.session_state["modelling_source_mode"] = "Active Traffic Network Conservation System"
                navigate_to("modelling")
                st.rerun()
        with b2:
            if st.button("Send to Solver", type="primary", key="net_to_solver", width="stretch"):
                set_active_model(conservation_model)
                navigate_to("solver")
                st.rerun()

    render_divider()

    tab_known, tab_unknown, tab_eqs, tab_nodes = st.tabs(
        ["Known Measurements", "Unknown Flows", "Conservation Equations", "Intersections"]
    )

    with tab_known:
        known_rows = [
            {
                "Road ID": seg.id,
                "Segment": seg.name,
                "Route": f"{seg.source} → {seg.target}",
                "Measured Flow": f"{seg.measured_flow:g} {seg.unit}",
            }
            for seg in network.known_segments
        ]
        st.dataframe(pd.DataFrame(known_rows), width="stretch", hide_index=True)

    with tab_unknown:
        unknown_rows = []
        for seg in network.unknown_segments:
            var = seg.flow_variable
            est = matching_estimates.get(var) if var else None
            unknown_rows.append(
                {
                    "Road ID": seg.id,
                    "Segment": seg.name,
                    "Route": f"{seg.source} → {seg.target}",
                    "Variable": var,
                    "Estimated Flow": f"{est:.4g} {seg.unit}" if est is not None else "Pending Solver",
                }
            )
        st.dataframe(pd.DataFrame(unknown_rows), width="stretch", hide_index=True)

    with tab_eqs:
        eq_lines = conservation_model.format_equations()
        rendered_eqs = "<br/>".join(
            f"<span style='color:#755C50;'>({conservation_model.equation_labels[idx]})</span> &nbsp; {eq}"
            for idx, eq in enumerate(eq_lines)
        )
        st.markdown(f'<div class="t1-eq-box">{rendered_eqs}</div>', unsafe_allow_html=True)
        st.caption(network.educational_note)

    with tab_nodes:
        node_rows = [
            {
                "Node ID": node.id,
                "Label": node.label,
                "Type": "Boundary Terminal" if node.is_external else "Road Intersection",
                "Coordinates": f"({node.x:g}, {node.y:g})",
            }
            for node in network.intersections
        ]
        st.dataframe(pd.DataFrame(node_rows), width="stretch", hide_index=True)
