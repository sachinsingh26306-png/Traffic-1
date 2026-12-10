"""
Interactive Plotly directed graph visualization for Traffic1 (Peach Atelier).
Clean, non-overlapping topology with distinct Known, Unknown, and Estimated flows.
"""

from typing import Dict, List, Optional
import math
import plotly.graph_objects as go

from core.traffic_model import Intersection, TrafficNetwork


def _compute_arrowhead(x0: float, y0: float, x1: float, y1: float, shorten: float = 0.30):
    """Compute shortened segment endpoint so arrows stop cleanly outside node markers."""
    dx = x1 - x0
    dy = y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return x0, y0, x1, y1
    ux, uy = dx / dist, dy / dist
    s = min(shorten, dist * 0.22)
    return x0 + ux * s, y0 + uy * s, x1 - ux * s, y1 - uy * s


def _boundary_text_position(node: Intersection, int_nodes: List[Intersection]) -> str:
    """Place boundary terminal text outside the network bounding box so it never collides."""
    if not int_nodes:
        return "top center"
    min_x = min(n.x for n in int_nodes)
    max_x = max(n.x for n in int_nodes)
    min_y = min(n.y for n in int_nodes)
    max_y = max(n.y for n in int_nodes)

    if node.y > max_y + 0.3:
        return "top center"
    if node.y < min_y - 0.3:
        return "bottom center"
    if node.x < min_x - 0.3:
        return "middle left"
    if node.x > max_x + 0.3:
        return "middle right"
    return "top center"


def build_network_figure(
    network: TrafficNetwork,
    compact: bool = False,
    estimated_flows: Optional[Dict[str, float]] = None,
) -> go.Figure:
    """
    Build a clean, grid-free Plotly network diagram:
    - Terracotta intersection nodes (#C9785B)
    - Muted sage solid lines for known measurements (#6E856D)
    - Warm peach dashed lines for un-solved unknown flows (#E29D7E)
    - Terracotta solid lines for solved estimated flows (#C9785B)
    """
    nodes: Dict[str, Intersection] = network.node_lookup()
    int_nodes = network.internal_intersections
    fig = go.Figure()
    annotations: List[dict] = []
    est_map = estimated_flows or {}

    def _seg_category(seg) -> str:
        if seg.is_known:
            return "known"
        if seg.flow_variable and seg.flow_variable in est_map:
            return "estimated"
        return "unknown"

    groups = [
        ("known", "Known Flow (Measured)", "#6E856D", "#3D523C", "rgba(241, 246, 240, 0.96)", "solid", 2.8),
        ("estimated", "Estimated Flow (Solved)", "#C9785B", "#49372F", "rgba(249, 228, 213, 0.96)", "solid", 3.3),
        ("unknown", "Unknown Flow (xᵢ)", "#E29D7E", "#49372F", "rgba(255, 249, 243, 0.96)", "dash", 2.9),
    ]

    for cat_key, trace_name, line_color, text_color, pill_bg, dash_style, width in groups:
        segments = [s for s in network.road_segments if _seg_category(s) == cat_key]
        if not segments:
            continue

        edge_x: List[float | None] = []
        edge_y: List[float | None] = []
        hover_x: List[float] = []
        hover_y: List[float] = []
        hover_texts: List[str] = []

        for seg in segments:
            src = nodes[seg.source]
            dst = nodes[seg.target]
            sx0, sy0, sx1, sy1 = _compute_arrowhead(src.x, src.y, dst.x, dst.y, shorten=0.32)

            edge_x.extend([sx0, sx1, None])
            edge_y.extend([sy0, sy1, None])

            mx = (src.x + dst.x) / 2.0
            my = (src.y + dst.y) / 2.0
            dx = dst.x - src.x
            dy = dst.y - src.y
            length = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / length, dx / length

            # Use larger horizontal offset when edge is vertical so pill clears the line completely
            is_vertical = abs(dx) < abs(dy) * 0.5
            base_off = -0.58 if is_vertical else 0.36
            offset = base_off * (0.9 if compact else 1.0)

            lx = mx + nx * offset
            ly = my + ny * offset

            if cat_key == "known":
                flow_str = f"{seg.measured_flow:g} {seg.unit}"
                short_lbl = f"{seg.id}: {seg.measured_flow:g}"
                hover_txt = (
                    f"<b>{seg.id} — {seg.name}</b><br>"
                    f"Route: {seg.source} → {seg.target}<br>"
                    f"Measured: <b>{flow_str}</b>"
                )
            elif cat_key == "estimated":
                var = seg.flow_variable or "?"
                est_val = est_map[var]
                short_lbl = f"{var} = {est_val:.4g}"
                hover_txt = (
                    f"<b>{seg.id} — {seg.name}</b><br>"
                    f"Route: {seg.source} → {seg.target}<br>"
                    f"Estimated ({var}): <b>{est_val:.4g} {seg.unit}</b>"
                )
            else:
                var = seg.flow_variable or "?"
                short_lbl = f"{seg.id} ({var})"
                hover_txt = (
                    f"<b>{seg.id} — {seg.name}</b><br>"
                    f"Route: {seg.source} → {seg.target}<br>"
                    f"Unknown: <b>{var}</b>"
                )

            hover_x.append(mx)
            hover_y.append(my)
            hover_texts.append(hover_txt)

            annotations.append(
                dict(
                    x=sx1,
                    y=sy1,
                    ax=sx0,
                    ay=sy0,
                    xref="x",
                    yref="y",
                    axref="x",
                    ayref="y",
                    showarrow=True,
                    arrowhead=3,
                    arrowsize=1.15,
                    arrowwidth=1.8,
                    arrowcolor=line_color,
                    opacity=0.95,
                )
            )

            annotations.append(
                dict(
                    x=lx,
                    y=ly,
                    xref="x",
                    yref="y",
                    text=short_lbl,
                    showarrow=False,
                    font=dict(
                        color=text_color,
                        size=10 if compact else 11,
                        family="Inter, sans-serif",
                    ),
                    bgcolor=pill_bg,
                    bordercolor=line_color,
                    borderwidth=1,
                    borderpad=3,
                )
            )

        fig.add_trace(
            go.Scatter(
                x=edge_x,
                y=edge_y,
                mode="lines",
                line=dict(color=line_color, width=width, dash=dash_style),
                name=trace_name,
                hoverinfo="skip",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=hover_x,
                y=hover_y,
                mode="markers",
                marker=dict(size=18, color="rgba(0,0,0,0)"),
                hovertext=hover_texts,
                hoverinfo="text",
                showlegend=False,
            )
        )

    # External boundary terminals positioned cleanly outside the edges
    ext_nodes = [n for n in network.intersections if n.is_external]
    if ext_nodes:
        for pos_group in ("top center", "bottom center", "middle left", "middle right"):
            subset = [n for n in ext_nodes if _boundary_text_position(n, int_nodes) == pos_group]
            if not subset:
                continue
            fig.add_trace(
                go.Scatter(
                    x=[n.x for n in subset],
                    y=[n.y for n in subset],
                    mode="markers+text",
                    marker=dict(
                        size=11 if compact else 13,
                        color="#FBF1E9",
                        symbol="diamond",
                        line=dict(color="#755C50", width=1.5),
                    ),
                    text=[n.label for n in subset],
                    textposition=pos_group,
                    textfont=dict(color="#755C50", size=10, family="Inter, sans-serif"),
                    hovertext=[f"Boundary: {n.label} ({n.id})" for n in subset],
                    hoverinfo="text",
                    name="Boundary Entry / Exit",
                    showlegend=(pos_group == next(
                        _boundary_text_position(n, int_nodes) for n in ext_nodes
                    )),
                )
            )

    # Terracotta internal intersection nodes
    fig.add_trace(
        go.Scatter(
            x=[n.x for n in int_nodes],
            y=[n.y for n in int_nodes],
            mode="markers+text",
            marker=dict(
                size=30 if compact else 36,
                color="#C9785B",
                line=dict(color="#FFFFFF", width=2.5),
            ),
            text=[n.id for n in int_nodes],
            textposition="middle center",
            textfont=dict(color="#FFFFFF", size=11 if compact else 12, family="Inter, sans-serif"),
            hovertext=[
                f"<b>{n.label}</b><br>Intersection: {n.id}<br>{n.description or 'Road Junction'}"
                for n in int_nodes
            ],
            hoverinfo="text",
            name="Intersection Node",
        )
    )

    all_x = [n.x for n in network.intersections]
    all_y = [n.y for n in network.intersections]
    pad_x = 1.65
    pad_y = 1.15

    fig.update_layout(
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="#FFFDFB",
        height=420 if compact else 570,
        margin=dict(l=16, r=16, t=42, b=64),
        dragmode="pan",
        hovermode="closest",
        annotations=annotations,
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[min(all_x) - pad_x, max(all_x) + pad_x],
        ),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            range=[min(all_y) - pad_y, max(all_y) + pad_y],
            scaleanchor="x",
            scaleratio=1,
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.03,
            xanchor="center",
            x=0.5,
            font=dict(color="#49372F", size=11, family="Inter, sans-serif"),
            bgcolor="#FBF1E9",
            bordercolor="#EFE3DA",
            borderwidth=1,
        ),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor="#C9785B",
            font=dict(color="#49372F", size=11, family="Inter, sans-serif"),
        ),
    )

    return fig
