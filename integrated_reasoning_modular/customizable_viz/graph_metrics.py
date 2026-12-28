#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Visualization tab · enhanced graph-metrics dashboard."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import console, exportkit, graph_engine as ge, theme

TAB = "visualization"
DEFAULTS = {
    "gm_surface": "Global", "gm_palette": "Global", "gm_font": 13, "gm_height": 420,
    "gm_top": 20, "gm_metric": "Betweenness", "gm_loglog": True, "gm_bins": 24,
    "gm_view": "Degree distribution", "gm_seq": "Cividis",
}


def _degree_fig(G, cfg, pal):
    deg = np.array([d for _, d in G.degree()], dtype=float)
    if deg.size == 0:
        return theme.empty_figure("Empty graph.", cfg["surface"])
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=deg, nbinsx=cfg["bins"],
                               marker=dict(color=pal["Laser_Beam_Geometry"],
                                           line=dict(width=1, color=theme.SURFACES[cfg["surface"]]["bg"])),
                               name="P(k)", hovertemplate="k = %{x}<br>count = %{y}<extra></extra>"))
    mean_k = float(deg.mean())
    fig.add_vline(x=mean_k, line_dash="dash", line_color=pal["Defect_Formation"],
                  annotation_text=f"⟨k⟩ = {mean_k:.2f}", annotation_position="top")
    fig.update_xaxes(title="Degree k", type="log" if cfg["loglog"] else "linear")
    fig.update_yaxes(title="Number of nodes", type="log" if cfg["loglog"] else "linear")
    return theme.apply_theme(fig, cfg["surface"], cfg["font"], "Degree distribution",
                             cfg["height"], legend=False, cartesian=True)


def _centrality_fig(G, cfg, pal):
    rank = ge.centrality(G, cfg["metric"])
    top = sorted(rank.items(), key=lambda kv: kv[1], reverse=True)[:cfg["top"]][::-1]
    if not top:
        return theme.empty_figure("No centrality values.", cfg["surface"])
    names = [theme.humanize(str(n)) for n, _ in top]
    vals = [v for _, v in top]
    fills = [theme.readable_pair(theme.tint(pal["Melt_Pool_Dynamics"], i / max(1, len(top) - 1)))[0]
             for i in range(len(top))]
    fig = go.Figure(go.Bar(x=vals, y=names, orientation="h",
                           marker=dict(color=fills, line=dict(width=1,
                                       color=theme.SURFACES[cfg["surface"]]["bg"])),
                           text=[f"{v:.4g}" for v in vals], textposition="outside",
                           cliponaxis=False,
                           hovertemplate="%{y}<br>" + cfg["metric"] + ": %{x:.5g}<extra></extra>"))
    fig.update_xaxes(title=cfg["metric"], range=[0, max(vals) * 1.18])
    fig.update_yaxes(title="")
    return theme.apply_theme(fig, cfg["surface"], cfg["font"],
                             f"Top {len(top)} concepts · {cfg['metric']}",
                             max(cfg["height"], 24 * len(top) + 90), legend=False, cartesian=True)


def _community_fig(G, cfg, pal, comms):
    counts: Dict[int, int] = {}
    for c in comms.values():
        counts[c] = counts.get(c, 0) + 1
    if not counts:
        return theme.empty_figure("No communities detected.", cfg["surface"])
    order = sorted(counts.items(), key=lambda kv: -kv[1])
    keys = [k for k in theme.PILLAR_ORDER if k != "Unmapped / general"]
    fig = go.Figure(go.Bar(
        x=[f"C{c + 1}" for c, _ in order], y=[n for _, n in order],
        marker=dict(color=[pal[keys[c % len(keys)]] for c, _ in order],
                    line=dict(width=1, color=theme.SURFACES[cfg["surface"]]["bg"])),
        text=[n for _, n in order], textposition="outside",
        hovertemplate="Community %{x}<br>%{y} nodes<extra></extra>"))
    fig.update_xaxes(title="Community")
    fig.update_yaxes(title="Nodes")
    return theme.apply_theme(fig, cfg["surface"], cfg["font"], "Community sizes",
                             cfg["height"], legend=False, cartesian=True)


def _weight_fig(G, cfg, pal):
    w = np.array([float(d.get("weight", 1.0)) for _, _, d in G.edges(data=True)])
    if w.size == 0:
        return theme.empty_figure("No edges.", cfg["surface"])
    fig = go.Figure(go.Histogram(x=w, nbinsx=cfg["bins"],
                                 marker=dict(color=pal["Thermophysical_Properties"],
                                             line=dict(width=1, color=theme.SURFACES[cfg["surface"]]["bg"])),
                                 hovertemplate="weight %{x}<br>count %{y}<extra></extra>"))
    fig.update_xaxes(title="Edge weight")
    fig.update_yaxes(title="Edges")
    return theme.apply_theme(fig, cfg["surface"], cfg["font"], "Edge-weight distribution",
                             cfg["height"], legend=False, cartesian=True)


def render(G: nx.Graph, concept_abstract_map: Optional[Dict[str, List[int]]] = None) -> Dict[str, Any]:
    console.seed(DEFAULTS)
    if G is None or G.number_of_nodes() == 0:
        st.info("No graph metrics available.")
        return {}
    with st.container(border=True):
        console.header("Graph metrics console · live")
        a = st.columns(5)
        view = a[0].selectbox("Chart", ["Degree distribution", "Centrality ranking",
                                        "Community sizes", "Edge-weight distribution"], key="gm_view")
        metric = a[1].selectbox("Centrality", ge.CENTRALITIES, key="gm_metric")
        top = a[2].slider("Top N", 5, 60, key="gm_top")
        bins = a[3].slider("Histogram bins", 8, 60, key="gm_bins")
        loglog = a[4].toggle("Log–log degree", key="gm_loglog")
        b = st.columns(4)
        surface = b[0].selectbox("Surface", ["Global"] + theme.SURFACE_NAMES, key="gm_surface")
        palette = b[1].selectbox("Palette", ["Global"] + theme.PALETTE_NAMES, key="gm_palette")
        font = b[2].slider("Font size", 8, 24, key="gm_font")
        height = b[3].slider("Height", 300, 900, step=20, key="gm_height")
        console.action_row("gm", DEFAULTS)

    cfg = dict(surface=console.resolve_surface(surface), font=int(font), height=int(height),
               top=int(top), bins=int(bins), loglog=bool(loglog), metric=metric)
    pal = theme.PALETTES[console.resolve_palette(palette)]
    comms = ge.communities(G)

    metrics: Dict[str, Any] = {
        "nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
        "density": nx.density(G),
        "avg_degree": float(np.mean([d for _, d in G.degree()])),
        "clustering": nx.average_clustering(G) if G.number_of_nodes() > 2 else 0.0,
        "components": nx.number_connected_components(G) if not G.is_directed() else 1,
        "communities": len(set(comms.values())),
    }
    try:
        metrics["assortativity"] = float(nx.degree_assortativity_coefficient(G))
    except Exception:
        metrics["assortativity"] = 0.0
    try:
        largest = max(nx.connected_components(G), key=len) if not G.is_directed() else set(G.nodes())
        sub = G.subgraph(largest)
        metrics["avg_path_length"] = float(nx.average_shortest_path_length(sub)) if sub.number_of_nodes() > 1 else 0.0
        metrics["diameter"] = int(nx.diameter(sub)) if sub.number_of_nodes() > 1 else 0
    except Exception:
        metrics["avg_path_length"], metrics["diameter"] = 0.0, 0

    cards = st.columns(6)
    for col, (label, key, fmt) in zip(cards, [
        ("Nodes", "nodes", "{:d}"), ("Edges", "edges", "{:d}"),
        ("Density", "density", "{:.3f}"), ("⟨k⟩", "avg_degree", "{:.2f}"),
        ("Clustering", "clustering", "{:.3f}"), ("Communities", "communities", "{:d}")]):
        col.metric(label, fmt.format(metrics[key]))
    cards2 = st.columns(4)
    cards2[0].metric("Components", metrics["components"])
    cards2[1].metric("Assortativity", f"{metrics['assortativity']:.3f}")
    cards2[2].metric("Avg path length", f"{metrics['avg_path_length']:.2f}")
    cards2[3].metric("Diameter", metrics["diameter"])

    if view == "Degree distribution":
        fig, key, title = _degree_fig(G, cfg, pal), "metrics_degree", "Degree distribution"
    elif view == "Centrality ranking":
        fig, key, title = _centrality_fig(G, cfg, pal), "metrics_centrality", f"Centrality · {metric}"
    elif view == "Community sizes":
        fig, key, title = _community_fig(G, cfg, pal, comms), "metrics_communities", "Community sizes"
    else:
        fig, key, title = _weight_fig(G, cfg, pal), "metrics_weights", "Edge-weight distribution"

    rank_df = pd.DataFrame(
        [{"Concept": theme.humanize(str(n)), "Degree": G.degree(n),
          "PageRank": ge.centrality(G, "PageRank").get(n, 0.0),
          "Betweenness": ge.centrality(G, "Betweenness").get(n, 0.0),
          "Community": comms.get(n, 0) + 1} for n in G.nodes()]
    ).sort_values("Betweenness", ascending=False).reset_index(drop=True)

    rec = exportkit.register(TAB, key, title, fig=fig, table=rank_df, meta=metrics)
    exportkit.show(fig)
    exportkit.export_bar(rec)
    return metrics
