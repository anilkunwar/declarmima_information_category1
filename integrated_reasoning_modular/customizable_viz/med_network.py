#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MED tab · grounded provenance network (text links vs image-grounded links)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import console, exportkit, graph_engine as ge, theme

# Plotly Scatter3d supports only this restricted marker-symbol set.
VALID_3D_SYMBOLS = {
    "circle", "circle-open", "cross", "diamond",
    "diamond-open", "square", "square-open", "x",
}

SYMBOL_2D_TO_3D = {
    "triangle-up": "diamond", "triangle-down": "diamond",
    "triangle-left": "diamond", "triangle-right": "diamond",
    "triangle-ne": "diamond", "triangle-nw": "diamond",
    "triangle-se": "diamond", "triangle-sw": "diamond",
    "star": "cross", "hexagram": "cross",
    "star-triangle-up": "cross", "star-triangle-down": "cross",
    "star-square": "cross", "star-diamond": "cross",
    "diamond-tall": "diamond", "diamond-wide": "diamond",
    "hourglass": "x", "bowtie": "x", "cross-thin": "cross",
}


def _safe_3d_symbol(sym: str) -> str:
    """Convert unsupported 2D Plotly symbols to valid Scatter3d symbols."""
    if not isinstance(sym, str):
        return "circle"
    if sym in VALID_3D_SYMBOLS:
        return sym
    return SYMBOL_2D_TO_3D.get(sym, "circle")


TAB = "med"
DEFAULTS = {
    "mn_surface": "Global", "mn_font": 13, "mn_height": 700, "mn_layout": "Community ring",
    "mn_arrows": True, "mn_label_top": 30, "mn_edge_opacity": 0.55, "mn_node_scale": 1.0,
    "mn_image_width": 2.8, "mn_text_width": 1.2, "mn_min_conf": 0.0, "mn_seed": 7,
    "mn_dim": "2D",
}


def _norm(s):
    return str(s or "").strip().lower().replace(" ", "_")


def build_graph(concepts, relationships, nx_graph=None) -> nx.DiGraph:
    G = nx.DiGraph()
    for c in concepts:
        kind = ("text" if c.get("classification") == "Text only"
                else "both" if c.get("classification") == "Validated by text + image" else "image")
        G.add_node(c["name"], source=kind, confidence=float(c.get("confidence", 0.5)),
                   concept_type=kind, definition=str(c.get("evidence", "")))
    lookup = {_norm(n): n for n in G.nodes()}
    if isinstance(nx_graph, (nx.Graph, nx.DiGraph)):
        for u, v, d in nx_graph.edges(data=True):
            a, b = lookup.get(_norm(u)), lookup.get(_norm(v))
            if a and b and not G.has_edge(a, b):
                G.add_edge(a, b, source="text", edge_type="text graph",
                           weight=float(d.get("weight", 1.0)),
                           confidence=float(d.get("confidence", 0.5)))
    for r in relationships:
        a = lookup.get(_norm(r.get("source")), r.get("source"))
        b = lookup.get(_norm(r.get("target")), r.get("target"))
        for n in (a, b):
            if n not in G:
                G.add_node(n, source="image", confidence=float(r.get("confidence", 0.5)),
                           concept_type="image", definition="")
        G.add_edge(a, b, source="image", edge_type="image-grounded",
                   weight=float(r.get("confidence", 0.5)),
                   confidence=float(r.get("confidence", 0.5)),
                   evidence=str(r.get("evidence", "")), figure=str(r.get("figure", "")))
    return G


def render(concepts: List[Dict[str, Any]], relationships: List[Dict[str, Any]],
           nx_graph: Optional[nx.Graph] = None, cfg: Optional[Dict[str, Any]] = None,
           pal: Optional[Dict[str, str]] = None, key_prefix: str = "med_network") -> None:
    console.seed(DEFAULTS)
    if cfg is None:
        with st.container(border=True):
            console.header("Provenance network console · live",
                           "Dashed red links are image-grounded hypotheses, not established causal laws.")
            a = st.columns(5)
            surface = a[0].selectbox("Surface", ["Global"] + theme.SURFACE_NAMES, key="mn_surface")
            lay = a[1].selectbox("Layout", ge.LAYOUTS, key="mn_layout")
            dim = a[2].selectbox("Dimensions", ["2D", "3D"], key="mn_dim")
            font = a[3].slider("Font size", 8, 24, key="mn_font")
            height = a[4].slider("Height", 420, 1200, step=20, key="mn_height")
            b = st.columns(5)
            arrows = b[0].toggle("Arrowheads", key="mn_arrows")
            label_top = b[1].slider("Label top-N", 0, 120, key="mn_label_top")
            eop = b[2].slider("Edge opacity", 0.1, 1.0, step=0.05, key="mn_edge_opacity")
            nscale = b[3].slider("Node scale", 0.5, 2.5, step=0.1, key="mn_node_scale")
            minconf = b[4].slider("Min link confidence", 0.0, 1.0, step=0.05, key="mn_min_conf")
            c = st.columns(3)
            iw = c[0].slider("Image link width", 0.5, 6.0, step=0.1, key="mn_image_width")
            tw = c[1].slider("Text link width", 0.3, 4.0, step=0.1, key="mn_text_width")
            with c[2]:
                console.action_row("mn", DEFAULTS, seed_key="mn_seed")
        cfg = dict(surface=console.resolve_surface(surface), font=int(font), height=int(height),
                   layout=lay, dim=dim, arrows=bool(arrows), label_top=int(label_top),
                   edge_opacity=float(eop), node_scale=float(nscale), min_conf=float(minconf),
                   image_width=float(iw), text_width=float(tw),
                   seed=int(st.session_state.get("mn_seed", 7)))
        pal = theme.PALETTES[console.resolve_palette("Global")]

    G = build_graph(concepts, relationships, nx_graph)
    G.remove_edges_from([(u, v) for u, v, d in G.edges(data=True)
                         if float(d.get("confidence", 1.0)) < cfg.get("min_conf", 0.0)])
    if G.number_of_nodes() == 0:
        st.info("The provenance network is empty until concepts are available.")
        return
    comms = ge.communities(nx.Graph(G))
    dim = 3 if cfg.get("dim", "2D") == "3D" else 2
    pos = ge.layout(G, cfg.get("layout", "Community ring"), cfg.get("seed", 7), comms, dim=dim)
    s = theme.SURFACES[cfg["surface"]]
    fig = go.Figure()

    for kind, color, width, dash in (("text", "#94A3B8", cfg.get("text_width", 1.2), "solid"),
                                     ("image", "#DC2626", cfg.get("image_width", 2.8), "dash")):
        xs, ys, zs = [], [], []
        edges = [(u, v, d) for u, v, d in G.edges(data=True) if d.get("source") == kind]
        for u, v, _ in edges:
            xs += [pos[u][0], pos[v][0], None]
            ys += [pos[u][1], pos[v][1], None]
            if dim == 3:
                zs += [pos[u][2], pos[v][2], None]
        if not xs:
            continue
        common = dict(mode="lines", hoverinfo="skip", showlegend=True,
                      name="Image-grounded links" if kind == "image" else "Text graph links",
                      line=dict(color=theme.rgba(color, cfg.get("edge_opacity", 0.55)),
                                width=width, dash=dash))
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, **common) if dim == 3
                      else go.Scatter(x=xs, y=ys, **common))
        if cfg.get("arrows", True) and dim == 2:
            for u, v, _ in edges[:120]:
                p, q = np.asarray(pos[u][:2]), np.asarray(pos[v][:2])
                mid = p + 0.72 * (q - p)
                fig.add_annotation(x=mid[0], y=mid[1], ax=p[0] + 0.55 * (q[0] - p[0]),
                                   ay=p[1] + 0.55 * (q[1] - p[1]), xref="x", yref="y",
                                   axref="x", ayref="y", showarrow=True, arrowhead=3,
                                   arrowsize=1.1, arrowwidth=width,
                                   arrowcolor=theme.rgba(color, cfg.get("edge_opacity", 0.55)))

    for kind, cls in (("text", "Text only"), ("both", "Validated by text + image"),
                      ("image", "Image enrichment delta")):
        nodes = [n for n, d in G.nodes(data=True) if d.get("source") == kind]
        if not nodes:
            continue
        fill, tcol = theme.readable_pair(theme.tint(theme.CLASS_COLOR[cls], 0.4))
        sizes = [(15 + 26 * float(G.nodes[n].get("confidence", 0.5))) * cfg.get("node_scale", 1.0)
                 for n in nodes]
        hover = [f"<b>{theme.humanize(str(n))}</b><br>{cls}<br>"
                 f"Confidence {G.nodes[n].get('confidence', 0.5):.2f}<br>"
                 f"<i>{str(G.nodes[n].get('definition', ''))[:150]}</i><extra></extra>" for n in nodes]
        raw_symbol = ("circle" if kind == "text"
                      else "diamond" if kind == "both" else "triangle-up")
        # Keep the richer triangle marker in 2D; sanitize only for Scatter3d.
        marker_symbol = _safe_3d_symbol(raw_symbol) if dim == 3 else raw_symbol
        marker = dict(size=sizes, color=fill, line=dict(width=1.4, color=s["bg"]),
                      symbol=marker_symbol)
        common = dict(mode="markers", name=f"{theme.CLASS_GLYPH[cls]} {cls}",
                      marker=marker, hovertemplate=hover)
        fig.add_trace(go.Scatter3d(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes],
                                   z=[pos[n][2] for n in nodes], **common) if dim == 3
                      else go.Scatter(x=[pos[n][0] for n in nodes],
                                      y=[pos[n][1] for n in nodes], **common))

    rank = dict(G.degree())
    for n in sorted(G.nodes(), key=lambda x: -rank.get(x, 0))[:cfg.get("label_top", 30)]:
        if dim == 3:
            continue
        fig.add_annotation(x=pos[n][0], y=pos[n][1], text=theme.humanize(str(n)),
                           showarrow=False, yshift=16,
                           font=dict(size=cfg["font"] - 1, color=s["fg"], family=theme.FONT_STACK),
                           bgcolor=theme.rgba(s["panel"], 0.88), bordercolor=s["line"],
                           borderwidth=1, borderpad=2)
    if dim == 3:
        fig.update_layout(scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False),
                                     zaxis=dict(visible=False), bgcolor=s["bg"]))
    else:
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    theme.apply_theme(fig, cfg["surface"], cfg["font"],
                    "Concept provenance and image-grounded relationships",
                    cfg["height"], legend=True, margins=dict(l=8, r=8, t=52, b=8))

    tbl = pd.DataFrame([{"Source": str(u), "Target": str(v),
                         "Provenance": d.get("source", "text"),
                         "Confidence": round(float(d.get("confidence", 0.5)), 3),
                         "Figure": d.get("figure", ""), "Evidence": d.get("evidence", "")}
                        for u, v, d in G.edges(data=True)])
    rec = exportkit.register(TAB, key_prefix, "MED · provenance network", fig=fig, table=tbl,
                             meta={"nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
                                   "config": cfg})
    exportkit.show(fig)
    exportkit.export_bar(rec)
    st.caption("Dashed red links are image-grounded or user-entered relationship hypotheses; "
               "they are not automatically established causal laws.")
