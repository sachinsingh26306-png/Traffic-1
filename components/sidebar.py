"""
Sidebar navigation and dataset context controls for Traffic1 (Peach Atelier).
"""

from typing import List, Tuple
import streamlit as st

from data.sample_data import get_demo_networks


NAV_PAGES: List[Tuple[str, str, str]] = [
    ("overview", "Overview Dashboard", "◫"),
    ("network", "Traffic Network", "◈"),
    ("modelling", "Matrix Modelling", "⊞"),
    ("solver", "Algorithm Solver", "⚙"),
    ("performance", "Performance Analysis", "◔"),
    ("information", "Project Information", "☰"),
]


def navigate_to(page_key: str) -> None:
    """Update active page in Streamlit session state."""
    st.session_state["active_page"] = page_key


def render_sidebar() -> str:
    """Render the minimal, well-spaced sidebar navigation and return the selected page key."""
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "overview"

    networks = get_demo_networks()
    if "selected_network_id" not in st.session_state:
        st.session_state["selected_network_id"] = next(iter(networks.keys()))

    with st.sidebar:
        st.markdown(
            """
            <div class="t1-brand-box">
                <div class="t1-brand-title">TRAFFIC1</div>
                <div class="t1-brand-tag">Smart Traffic Flow Estimation Through Linear Algebra</div>
                <span class="t1-phase-pill">Module 5 · Peach Atelier</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption("NAVIGATION")
        current_page = st.session_state["active_page"]

        for key, label, icon in NAV_PAGES:
            btn_type = "primary" if current_page == key else "secondary"
            if st.button(f"{icon}  {label}", key=f"nav_{key}", type=btn_type, width="stretch"):
                if current_page != key:
                    st.session_state["active_page"] = key
                    st.rerun()

        st.markdown('<div class="t1-divider"></div>', unsafe_allow_html=True)
        st.caption("ROAD NETWORK DATASET")

        network_ids = list(networks.keys())
        current_net_id = st.session_state["selected_network_id"]
        if current_net_id not in network_ids:
            current_net_id = network_ids[0]
            st.session_state["selected_network_id"] = current_net_id

        st.session_state["sidebar_network_selector"] = current_net_id

        def _sync_from_sidebar() -> None:
            st.session_state["selected_network_id"] = st.session_state["sidebar_network_selector"]

        chosen_id = st.selectbox(
            "Active Traffic Network",
            options=network_ids,
            format_func=lambda nid: networks[nid].name,
            help="Selects the road network displayed on Overview and Traffic Network.",
            key="sidebar_network_selector",
            on_change=_sync_from_sidebar,
        )

        active_net = networks[chosen_id]
        st.markdown(
            f"""
            <div style="font-size:0.79rem; color:#755C50; line-height:1.55; padding:0.55rem 0.75rem; background:#FFFFFF; border:1px solid #EFE3DA; border-radius:10px; margin-top:0.35rem;">
                <strong style="color:#49372F;">{active_net.num_intersections}</strong> intersections ·
                <strong style="color:#49372F;">{active_net.num_road_segments}</strong> roads<br/>
                <strong style="color:#C9785B;">{active_net.num_unknown_flows}</strong> unknown flows ·
                <strong style="color:#6E856D;">{active_net.num_measurements}</strong> measured
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="t1-divider"></div>', unsafe_allow_html=True)
        st.caption("Linear Algebra Essentials · Module 5\nSimulated Educational Platform")

    return st.session_state["active_page"]
