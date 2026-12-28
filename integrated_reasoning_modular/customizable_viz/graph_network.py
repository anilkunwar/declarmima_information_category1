#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Visualization tab · enhanced interactive concept graph (2D / 3D / PyVis / arc / table)."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import networkx as nx
import pandas as pd
import streamlit as st

from . import console, exportkit, graph_engine as ge, theme

TAB = "visualization"
DEFAULTS = {
    "gn_view": "Plotly 2D", "gn_layout": "Community ring", "gn_size_metric": "Weighted degree",
    "gn_color_by": "Category / pillar", "gn_color_metric": "PageRank", "gn_seq": "Cividis",
    "gn_surface": "Global", "gn_palette": "Global",
    "gn_min_weight_pct": 0, "gn_top_edges": 0, "gn_hide_iso": True, "gn_max_nodes": 160,
    "gn_node_min": 9.0, "gn_node_max": 34.0, "gn_size_scale": 1.0, "gn_node_border": 1.2,
    "gn_node_opacity": 0.95, "gn_edge_width": 1.2, "gn_edge_opacity": 0.45,
    "gn_edge_color_by": "Relationship type", "gn_labels": "Truncated", "gn_label_top": 28,
    "gn_label_chars": 22, "gn_font": 13, "gn_top_label_font": 34, "gn_height": 780, "gn_legend": True,
    "gn_seed": 7, "gn_search": "",
}
TYPE_MAP = {
    "material": "Multicomponent_Alloy_Systems", "property": "Thermophysical_Properties",
    "phenomenon": "Melt_Pool_Dynamics", "method": "Configurations",
    "parameter": "Laser_Beam_Geometry", "process": "Melt_Pool_Dynamics",
    "microstructure": "Materials_Microstructure", "model": "Configurations",
    "general": "Unmapped / general",
}


def render(nx_graph: nx.Graph, concept_abstract_map: Dict[str, List[int]],
           categorize: Callable[[str], str],
           edge_registry: Optional[Dict[str, str]] = None,
           valid_concepts: Optional[List[str]] = None) -> None:
    console.seed(DEFAULTS)
    console.inject_css()
    if nx_graph is None or nx_graph.number_of_nodes() == 0:
        st.info("No graph to display — build the concept graph first.")
        return

    edge_types = sorted({str(d.get("edge_type", "unknown")) for _, _, d in nx_graph.edges(data=True)})
    console.sanitize_multiselect("gn_edge_types", edge_types)

    with st.container(border=True):
        console.header("Concept graph console · live",
                       "Layout, encoding, filtering and label density — every control re-renders instantly.")
        a = st.columns(5)
        view = a[0].selectbox("View", ["Plotly 2D", "Plotly 3D", "PyVis interactive",
                                       "Arc diagram", "Ranked table"], key="gn_view")
        lay = a[1].selectbox("Layout", ge.LAYOUTS, key="gn_layout")
        size_metric = a[2].selectbox("Node size = ", ge.CENTRALITIES, key="gn_size_metric")
        color_by = a[3].selectbox("Node colour = ",
                                  ["Category / pillar", "Concept type", "Community", "Centrality ramp"],
                                  key="gn_color_by")
        color_metric = a[4].selectbox("Ramp metric", ge.CENTRALITIES, key="gn_color_metric",
                                      disabled=color_by != "Centrality ramp")

        b = st.columns(5)
        surface = b[0].selectbox("Surface", ["Global"] + theme.SURFACE_NAMES, key="gn_surface")
        palette = b[1].selectbox("Palette", ["Global"] + theme.PALETTE_NAMES, key="gn_palette")
        seq = b[2].selectbox("Ramp colormap", theme.SEQUENTIAL, key="gn_seq",
                             disabled=color_by != "Centrality ramp")
        font = b[3].slider("Label size", 8, 24, key="gn_font")
        height = b[4].slider("Height (px)", 420, 1200, step=20, key="gn_height")

        c = st.columns(5)
        min_pct = c[0].slider("Edge weight percentile ≥", 0, 95, key="gn_min_weight_pct")
        top_edges = c[1].number_input("Keep top-K edges (0 = all)", 0, 5000, key="gn_top_edges")
        max_nodes = c[2].number_input("Max nodes (0 = all)", 0, 2000, key="gn_max_nodes")
        hide_iso = c[3].toggle("Hide isolated nodes", key="gn_hide_iso")
        legend = c[4].toggle("Show legend", key="gn_legend")

        d = st.columns(5)
        nmin = d[0].slider("Min node size", 4.0, 24.0, step=0.5, key="gn_node_min")
        nmax = d[1].slider("Max node size", 16.0, 70.0, step=1.0, key="gn_node_max")
        nscale = d[2].slider("Size scale", 0.5, 2.5, step=0.1, key="gn_size_scale")
        nborder = d[3].slider("Node border", 0.0, 4.0, step=0.2, key="gn_node_border")
        nopacity = d[4].slider("Node opacity", 0.3, 1.0, step=0.05, key="gn_node_opacity")

        e = st.columns(5)
        ewidth = e[0].slider("Edge width", 0.3, 5.0, step=0.1, key="gn_edge_width")
        eopacity = e[1].slider("Edge opacity", 0.05, 1.0, step=0.05, key="gn_edge_opacity")
        ecolor = e[2].selectbox("Edge colour = ", ["Relationship type", "Uniform", "Provenance"],
                                key="gn_edge_color_by")
        labels = e[3].selectbox("Labels", ["Truncated", "Full", "Acronyms", "None"], key="gn_labels")
        label_top = e[4].slider("Label top-N nodes", 0, 150, key="gn_label_top")

        f = st.columns([1.0, 1.15, 1.0, 2.0, 1.35])
        label_chars = f[0].slider("Truncate at", 8, 48, key="gn_label_chars")
        top_label_font = f[1].slider(
            "Top-N label size", 14, 60, key="gn_top_label_font",
            help="Independent font size for the highest-ranked labelled nodes. Does not change node size or position."
        )
        search = f[2].text_input("Highlight search", key="gn_search", placeholder="e.g. keyhole")
        etypes = f[3].multiselect("Edge types", edge_types, key="gn_edge_types")
        with f[4]:
            console.action_row("gn", DEFAULTS, seed_key="gn_seed")

    surface_name = console.resolve_surface(surface)
    palette_name = console.resolve_palette(palette)
    pal = theme.PALETTES[palette_name]

    G = ge.filter_graph(nx_graph, min_pct, int(top_edges), etypes, hide_iso,
                        int(max_nodes), size_metric)
    if search.strip():
        q = search.strip().lower()
        hits = [n for n in G.nodes() if q in str(n).lower()]
        if hits:
            keep = set(hits)
            for n in hits:
                keep.update(G.neighbors(n))
            G = G.subgraph(keep).copy()
    if G.number_of_nodes() == 0:
        st.warning("All nodes were removed by the current filters. Lower the edge percentile "
                   "or raise the node cap.")
        return

    comms = ge.communities(G)
    cfg = dict(view=view, surface=surface_name, palette=palette_name, seq=seq,
               font=int(font), height=int(height), legend=bool(legend),
               size_metric=size_metric, color_by=color_by, color_metric=color_metric,
               node_min=float(nmin), node_max=float(nmax), size_scale=float(nscale),
               node_border=float(nborder), node_opacity=float(nopacity),
               edge_width=float(ewidth), edge_opacity=float(eopacity),
               edge_color_by=ecolor, edge_base=pal["Unmapped / general"],
               labels=labels, label_top=int(label_top), label_chars=int(label_chars),
               top_label_font=int(top_label_font),
               seed=int(st.session_state.get("gn_seed", 7)), type_map=TYPE_MAP,
               title="Concept graph · laser–microstructure interaction")
    style = ge.node_style(G, cfg, pal, categorize, comms)

    m = st.columns(5)
    m[0].metric("Nodes shown", G.number_of_nodes())
    m[1].metric("Edges shown", G.number_of_edges())
    m[2].metric("Communities", len(set(comms.values())))
    m[3].metric("Density", f"{nx.density(G):.3f}")
    m[4].metric("Labelled", min(int(label_top), G.number_of_nodes()) if labels != "None" else 0)

    nodes_df = ge.node_table(G, style, categorize, concept_abstract_map)
    edges_df = ge.edge_table(G)

    if view == "PyVis interactive":
        html = ge.pyvis_html(G, cfg, style, edge_registry)
        rec = exportkit.register(TAB, "concept_graph_pyvis", "Concept graph · PyVis interactive",
                                 html=html, table=nodes_df,
                                 meta={"nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
                                       "layout": "force (barnesHut)", "config": cfg})
        st.components.v1.html(html, height=int(height) + 20, scrolling=True)
        exportkit.export_bar(rec)
    elif view == "Ranked table":
        st.dataframe(nodes_df, use_container_width=True, hide_index=True)
        rec = exportkit.register(TAB, "concept_graph_table", "Concept centrality ranking",
                                 table=nodes_df, meta={"metric": size_metric})
        exportkit.export_bar(rec)
    else:
        dim = 3 if view == "Plotly 3D" else 2
        if view == "Arc diagram":
            fig = ge.arc_diagram(G, cfg, style, edge_registry)
            key, title = "concept_graph_arc", "Concept graph · arc diagram"
        else:
            pos = ge.layout(G, lay, cfg["seed"], comms, dim=dim)
            fig = ge.plotly_network(G, cfg, style, pos, dim=dim, edge_registry=edge_registry)
            key = "concept_graph_2d" if dim == 2 else "concept_graph_3d"
            title = f"Concept graph · {view}"
        rec = exportkit.register(TAB, key, title, fig=fig, table=nodes_df,
                                 meta={"layout": lay, "nodes": G.number_of_nodes(),
                                       "edges": G.number_of_edges(), "config": cfg})
        exportkit.show(fig)
        exportkit.export_bar(rec)

    exportkit.chips([{"color": pal[k], "label": theme.PILLAR_DISPLAY[k]}
                     for k in theme.PILLAR_ORDER
                     if any(s["group"] == theme.PILLAR_DISPLAY[k] for s in style.values())]
                    or [{"color": pal["Unmapped / general"], "label": "Centrality ramp"}])

    with st.expander("Node & edge tables", expanded=False):
        t1, t2 = st.columns(2)
        t1.dataframe(nodes_df, use_container_width=True, hide_index=True)
        t2.dataframe(edges_df, use_container_width=True, hide_index=True)
        r1, r2 = st.columns(2)
        r1.download_button("⬇ Nodes CSV", nodes_df.to_csv(index=False).encode("utf-8"),
                           "concept_nodes.csv", "text/csv", key="gn_nodes_dl",
                           use_container_width=True)
        r2.download_button("⬇ Edges CSV", edges_df.to_csv(index=False).encode("utf-8"),
                           "concept_edges.csv", "text/csv", key="gn_edges_dl",
                           use_container_width=True)
    exportkit.register(TAB, "concept_edges", "Concept graph · edge list", table=edges_df)
