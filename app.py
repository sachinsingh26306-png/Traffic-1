"""
Traffic1 — Smart Traffic Flow Estimation Using Systems of Linear Equations.
Main Streamlit entry point.
"""

import streamlit as st

from components.sidebar import render_sidebar
from components.ui_components import load_custom_css
from pages import information, modelling, network, overview, performance, solver


PAGE_REGISTRY = {
    "overview": overview.render,
    "network": network.render,
    "modelling": modelling.render,
    "solver": solver.render,
    "performance": performance.render,
    "information": information.render,
}


def main() -> None:
    st.set_page_config(
        page_title="Traffic1 · Smart Traffic Flow Estimation",
        page_icon="🚦",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    load_custom_css()
    active_page = render_sidebar()

    page_renderer = PAGE_REGISTRY.get(active_page, overview.render)
    page_renderer()


if __name__ == "__main__":
    main()

