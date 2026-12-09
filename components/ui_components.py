"""
Shared UI components, styling loader, cards, and layout helpers for Traffic1.
"""

from pathlib import Path
from typing import Optional
import pandas as pd
import streamlit as st

from core.diagnostics import DiagonalDominanceResult


ASSETS_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "styles.css"


def load_custom_css() -> None:
    """Inject the Traffic1 Peach Atelier CSS stylesheet once per render."""
    if ASSETS_CSS_PATH.exists():
        css_text = ASSETS_CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def render_page_hero(
    eyebrow: str,
    title: str,
    subtitle: str,
    dataset_label: Optional[str] = None,
) -> None:
    """Render a refined editorial top header card across all Traffic1 pages."""
    badge_html = ""
    if dataset_label:
        badge_html = (
            '<div class="t1-dataset-badge">'
            '<span class="t1-dataset-dot"></span>'
            f"<span>Active Dataset: <strong>{dataset_label}</strong></span>"
            "</div>"
        )

    st.markdown(
        f"""
        <div class="t1-hero">
            <div class="t1-hero-top">
                <div class="t1-hero-eyebrow">{eyebrow}</div>
                {badge_html}
            </div>
            <h1 class="t1-hero-title">{title}</h1>
            <p class="t1-hero-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    meta: str,
    tone: str = "default",
) -> None:
    """
    Render a clean white KPI card with warm border.
    tone: 'default' (#49372F), 'accent' (#C9785B), or 'sage' (#829681).
    """
    cls_map = {
        "default": "t1-kpi-value",
        "accent": "t1-kpi-value t1-kpi-accent",
        "sage": "t1-kpi-value t1-kpi-sage",
    }
    value_cls = cls_map.get(tone, "t1-kpi-value")
    st.markdown(
        f"""
        <div class="t1-kpi-card">
            <div class="t1-kpi-label">{label}</div>
            <div class="{value_cls}">{value}</div>
            <div class="t1-kpi-meta">{meta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_info_card(title: str, body: str) -> None:
    """Render a crisp white content card with warm subtle border."""
    st.markdown(
        f"""
        <div class="t1-card">
            <div class="t1-card-title">{title}</div>
            <p class="t1-card-text">{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_badge(text: str, tone: str = "neutral") -> str:
    """Return HTML for a compact Peach Atelier diagnostic badge."""
    cls = f"t1-badge t1-badge-{tone}" if tone in ("sage", "peach", "terracotta", "neutral") else "t1-badge t1-badge-neutral"
    return f'<span class="{cls}">{text}</span>'


def render_diagonal_dominance_panel(dom: DiagonalDominanceResult, expanded: bool = False) -> None:
    """Render compact diagonal dominance status badge with collapsible row-by-row table."""
    st.markdown(
        f"<div style='margin: 0.35rem 0 0.55rem 0;'>{render_badge(dom.badge_label, dom.tone)}</div>",
        unsafe_allow_html=True,
    )
    if dom.applicable and dom.rows:
        with st.expander("Inspect Row-by-Row Diagonal Dominance", expanded=expanded):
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


def render_divider() -> None:
    """Render a subtle warm hairline divider."""
    st.markdown('<div class="t1-divider"></div>', unsafe_allow_html=True)
