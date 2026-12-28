#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Visualization tab · enhanced interactive concept graph (2D / 3D / PyVis / arc / table).

v8.2 patch notes
----------------
* "Label size" slider extended 24 → 50 px.
* "Label top-N nodes" is enforced at THREE levels so the chart can never
  disagree with the "Labelled" metric or the mapping-table ticks:
    1. cfg["labelled"]      — the contract handed to every renderer,
    2. style[n]["label"]    — blanked here for non-labelled nodes (v8.1),
    3. _enforce_plotly_labels / _enforce_pyvis_labels — post-render
       enforcement on the finished figure/HTML (v8.2), so even an engine
       that builds text from node names and ignores 1+2 obeys the slider.
* "Acronyms" mode uses ONE deterministic map (cfg["acronym_map"]) shared by
  every renderer, and an Acronym ↔ Full-name mapping table + CSV export is
  rendered below the chart / ranked table in every view.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Set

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
    "gn_label_chars": 22, "gn_font": 13, "gn_height": 780, "gn_legend": True,
    "gn_seed": 7, "gn_search": "",
}
TYPE_MAP = {
    "material": "Multicomponent_Alloy_Systems", "property": "Thermophysical_Properties",
    "phenomenon": "Melt_Pool_Dynamics", "method": "Configurations",
    "parameter": "Laser_Beam_Geometry", "process": "Melt_Pool_Dynamics",
    "microstructure": "Materials_Microstructure", "model": "Configurations",
    "general": "Unmapped / general",
}


# ======================================================================
# v8.1 — central acronym generator (single source of truth for ALL views)
# ======================================================================
def _acronym_base(name: str) -> str:
    words = re.findall(r"[A-Za-z]+|\d+", str(name).replace("_", " ").replace("-", " "))
    if len(words) <= 1:                      # single token / formula (cu6sn5) → first 3 chars
        return re.sub(r"[^A-Za-z0-9]", "", str(name))[:3].upper() or "N"
    letters = "".join(w[0] for w in words if w and w[0].isalpha())
    return (letters or str(name)[:3]).upper()[:6]


def _build_acronym_map(nodes, rank: Dict[Any, float]) -> Dict[str, str]:
    """Deterministic acronyms, ranked order, collisions suffixed (MP, MP2, MP3…)."""
    ordered = sorted(nodes, key=lambda n: (-float(rank.get(n, 0.0)), str(n)))
    counts: Dict[str, int] = {}
    mapping: Dict[str, str] = {}
    for n in ordered:
        base = _acronym_base(n)
        counts[base] = counts.get(base, 0) + 1
        mapping[str(n)] = base if counts[base] == 1 else f"{base}{counts[base]}"
    return mapping


# ======================================================================
# v8.2 — hard label enforcement at the figure boundary.
# The engine may build text from node names and ignore cfg["labelled"],
# so we blank every label belonging to a non-labelled node AFTER the
# figure/HTML is built. Tooltips (hovertext / title) are never touched.
# ======================================================================
def _label_variants(node, cfg, acronym_map) -> Set[str]:
    """Every display string the engine could plausibly have used for a node."""
    name = str(node)
    pretty = name.replace("_", " ").title()
    k = int(cfg.get("label_chars", 22))
    out = {name, name.replace("_", " "), pretty,
           pretty[:k], pretty[:max(1, k - 1)],
           pretty if len(pretty) <= k else pretty[:max(1, k - 1)] + "…"}
    ac = acronym_map.get(name)
    if ac:
        out.add(ac)
    return {s for s in out if s}


def _text_lines(value) -> List[str]:
    s = re.sub(r"<br\s*/?>", "\n", str(value), flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return [ln.strip() for ln in s.splitlines() if ln.strip()]


def _enforce_plotly_labels(fig, G, cfg, labelled_ids):
    """Blank text of every node outside the labelled set (2D / 3D / arc)."""
    acronym_map = cfg.get("acronym_map", {})
    labelled_str = {str(n) for n in labelled_ids}
    owner: Dict[str, str] = {}                   # display string -> node id
    for n in G.nodes():
        for v in _label_variants(n, cfg, acronym_map):
            owner.setdefault(v, str(n))

    def _node_of_point(tr, i, displayed):
        # 1) positive identity from customdata / hovertext
        for attr in ("customdata", "hovertext"):
            val = getattr(tr, attr, None)
            if val is None:
                continue
            try:
                item = val[i]
            except (IndexError, TypeError, KeyError):
                continue
            cands = (item if hasattr(item, "__len__") and not isinstance(item, str)
                     else [item])
            for c in cands:
                for line in _text_lines(c):
                    if line in owner:
                        return owner[line]
        # 2) fall back to the displayed text itself
        for cand in (str(displayed), *_text_lines(displayed),
                     str(displayed).split(" (")[0].strip(),
                     str(displayed).rstrip("…").strip()):
            if cand in owner:
                return owner[cand]
        return None                              # legend / unknown → keep

    for tr in fig.data:
        if "text" not in (getattr(tr, "mode", "") or ""):
            continue
        texts = getattr(tr, "text", None)
        if texts is None:
            continue
        new = [texts] if isinstance(texts, str) else list(texts)
        changed = False
        for i, t in enumerate(new):
            node = _node_of_point(tr, i, t)
            if t and node is not None and node not in labelled_str:
                new[i] = ""
                changed = True
        if changed:
            tr.text = new
            tt = getattr(tr, "texttemplate", None)
            if tt and "%{text}" not in tt:
                tr.texttemplate = "%{text}"

    # arc diagrams may render labels as layout annotations instead
    for a in (fig.layout.annotations or []):
        lines = _text_lines(a.text)
        node = owner.get(lines[0]) if lines else None
        if node is not None and node not in labelled_str:
            a.text = ""
    return fig


def _enforce_pyvis_labels(html: str, labelled_ids) -> str:
    """Blank `label` (not `title`) of non-labelled nodes in the PyVis HTML."""
    labelled_str = {str(n) for n in labelled_ids}
    m = re.search(r"nodes\s*=\s*new\s+vis\.DataSet\(\s*", html)
    if not m:
        return html
    start = html.find("[", m.end())
    if start < 0:
        return html
    depth, i, in_str, esc = 0, start, False, False
    while i < len(html):                         # bracket-match, string-aware
        ch = html[i]
        if in_str:
            if esc:               esc = False
            elif ch == "\\":      esc = True
            elif ch == '"':       in_str = False
        else:
            if ch == '"':         in_str = True
            elif ch == "[":       depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    break
        i += 1
    end = i + 1
    try:
        nodes = json.loads(html[start:end])
    except Exception:
        return html
    changed = False
    for nd in nodes:
        if str(nd.get("id", "")) not in labelled_str and nd.get("label"):
            nd["label"] = ""                     # tooltip keeps the full name
            changed = True
    if not changed:
        return html
    return html[:start] + json.dumps(nodes, ensure_ascii=False) + html[end:]


# ======================================================================
# RENDER
# ======================================================================
def render(nx_graph: nx.Graph, concept_abstract_map: Dict[str, List[int]],
           categorize: Callable[[str], str],
           edge_registry: Optional[Dict[str, str]] = None,
           valid_concepts: Optional[List[str]] = None) -> None:
    console.seed(DEFAULTS)          # MUST be idempotent: seed only missing keys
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
        # v8.1: font range extended 24 → 50
        font = b[3].slider("Label size", 8, 50, key="gn_font",
                           help="Applies to Plotly text, PyVis node labels and arc labels. "
                                "At sizes > 24, reduce 'Label top-N' to avoid overlap.")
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
        label_top = e[4].slider(
            "Label top-N nodes", 0, 500, key="gn_label_top",
            help="How many of the highest-ranked nodes carry a text label (0 = none). "
                 "Enforced in the style dict, via cfg['labelled'], AND on the finished "
                 "figure/HTML — every view honours it. 'Full' means full TEXT, not all nodes.")

        f = st.columns([1.2, 1, 2, 2])
        label_chars = f[0].slider("Truncate at", 8, 48, key="gn_label_chars")
        search = f[1].text_input("Highlight search", key="gn_search", placeholder="e.g. keyhole")
        etypes = f[2].multiselect("Edge types", edge_types, key="gn_edge_types")
        with f[3]:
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

    # ------------------------------------------------------------------
    # Label pipeline — single source of truth.
    # "Labels = None" disables labelling entirely; otherwise the top-N
    # slider selects how many nodes (ranked by the active size metric)
    # carry text.
    # ------------------------------------------------------------------
    top_n = 0 if labels == "None" else int(label_top)

    cfg = dict(view=view, surface=surface_name, palette=palette_name, seq=seq,
               font=int(font), height=int(height), legend=bool(legend),
               size_metric=size_metric, color_by=color_by, color_metric=color_metric,
               node_min=float(nmin), node_max=float(nmax), size_scale=float(nscale),
               node_border=float(nborder), node_opacity=float(nopacity),
               edge_width=float(ewidth), edge_opacity=float(eopacity),
               edge_color_by=ecolor, edge_base=pal["Unmapped / general"],
               labels=labels, label_top=top_n, label_chars=int(label_chars),
               seed=int(st.session_state.get("gn_seed", 7)), type_map=TYPE_MAP,
               title="Concept graph · laser–microstructure interaction")
    style = ge.node_style(G, cfg, pal, categorize, comms)

    # ------------------------------------------------------------------
    # v8.1 — label enforcement, level 1 + 2.
    # The labelled set is computed ONCE from the same centrality ranks the
    # node sizes use, then written back INTO the style dict so even a
    # renderer that only reads style[n]["label"] obeys the slider.
    # ------------------------------------------------------------------
    rank = {n: style[n]["rank"] for n in G.nodes()}
    labelled_ids: Set[Any] = (
        set(sorted(G.nodes(), key=lambda n: rank.get(n, 0.0), reverse=True)[:top_n])
        if top_n > 0 else set()
    )
    cfg["labelled"] = sorted(labelled_ids, key=str)   # JSON-safe list

    acronym_map: Dict[str, str] = (
        _build_acronym_map(G.nodes(), rank) if labels == "Acronyms" else {}
    )
    cfg["acronym_map"] = acronym_map   # renderers MUST use this, not invent their own

    for n in G.nodes():
        s = style[n]
        s["show_label"] = n in labelled_ids
        if n not in labelled_ids:
            for k in ("label", "text", "display_label"):
                if k in s:
                    s[k] = ""
        elif labels == "Acronyms":
            for k in ("label", "text", "display_label"):
                if k in s:
                    s[k] = acronym_map.get(str(n), s[k])

    m = st.columns(5)
    m[0].metric("Nodes shown", G.number_of_nodes())
    m[1].metric("Edges shown", G.number_of_edges())
    m[2].metric("Communities", len(set(comms.values())))
    m[3].metric("Density", f"{nx.density(G):.3f}")
    m[4].metric("Labelled", len(labelled_ids))   # truth, not the raw slider

    nodes_df = ge.node_table(G, style, categorize, concept_abstract_map)
    edges_df = ge.edge_table(G)

    view_meta = {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
                 "labelled": len(labelled_ids),
                 "config": {k: v for k, v in cfg.items() if k != "labelled"}}

    if view == "PyVis interactive":
        html = ge.pyvis_html(G, cfg, style, edge_registry)
        html = _enforce_pyvis_labels(html, labelled_ids)          # v8.2 level 3
        rec = exportkit.register(TAB, "concept_graph_pyvis", "Concept graph · PyVis interactive",
                                 html=html, table=nodes_df,
                                 meta={**view_meta, "layout": "force (barnesHut)"})
        st.components.v1.html(html, height=int(height) + 20, scrolling=True)
        exportkit.export_bar(rec)
    elif view == "Ranked table":
        show_df = nodes_df.copy()
        if acronym_map and len(show_df):
            show_df.insert(1, "Acronym",
                           show_df.iloc[:, 0].astype(str).map(acronym_map).fillna(""))
        st.dataframe(show_df, use_container_width=True, hide_index=True)
        rec = exportkit.register(TAB, "concept_graph_table", "Concept centrality ranking",
                                 table=show_df, meta={"metric": size_metric})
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
        fig = _enforce_plotly_labels(fig, G, cfg, labelled_ids)   # v8.2 level 3
        rec = exportkit.register(TAB, key, title, fig=fig, table=nodes_df,
                                 meta={**view_meta, "layout": lay})
        exportkit.show(fig)
        exportkit.export_bar(rec)

    exportkit.chips([{"color": pal[k], "label": theme.PILLAR_DISPLAY[k]}
                     for k in theme.PILLAR_ORDER
                     if any(s["group"] == theme.PILLAR_DISPLAY[k] for s in style.values())]
                    or [{"color": pal["Unmapped / general"], "label": "Centrality ramp"}])

    # ------------------------------------------------------------------
    # v8.1 — Acronym ↔ full-name mapping, shown below EVERY view.
    # ------------------------------------------------------------------
    if labels == "Acronyms" and acronym_map:
        labelled_str = {str(x) for x in labelled_ids}
        map_df = pd.DataFrame(
            [{"Acronym": acronym_map[str(n)],
              "Full name": str(n).replace("_", " ").title(),
              "Pillar / group": style[n].get("group", ""),
              f"{size_metric} rank": round(float(rank.get(n, 0.0)), 4),
              "Labelled in chart": str(n) in labelled_str}
             for n in G.nodes()],
        ).sort_values([f"{size_metric} rank", "Full name"],
                      ascending=[False, True]).reset_index(drop=True)
        with st.expander("🔤 Acronym ↔ full-name mapping", expanded=True):
            st.caption("Acronyms are generated deterministically from centrality rank; "
                       "collisions are suffixed (MP, MP2, …). Hover tooltips always show "
                       "the full name. Only the top-N labelled nodes display text in the chart.")
            st.dataframe(map_df, use_container_width=True, hide_index=True)
            st.download_button("⬇ Acronym map CSV",
                               map_df.to_csv(index=False).encode("utf-8"),
                               "concept_acronym_map.csv", "text/csv",
                               key="gn_acronym_dl", use_container_width=True)
        exportkit.register(TAB, "concept_acronym_map",
                           "Acronym ↔ full-name mapping", table=map_df)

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
