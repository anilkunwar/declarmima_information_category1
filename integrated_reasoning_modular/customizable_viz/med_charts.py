#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MED tab · all seven primary concept visualizations, enhanced + exportable."""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import console, exportkit, graph_engine as ge, hierarchy, theme

TAB = "med"
DEFAULTS = {
    "mc_surface": "Global", "mc_palette": "Global", "mc_font": 13, "mc_height": 680,
    "mc_scale": 1.0, "mc_bar_mode": "Counts", "mc_bar_orient": "Vertical",
    "mc_pattern": True, "mc_matrix_order": "Class then confidence", "mc_matrix_thresh": 0.0,
    "mc_matrix_annot": True, "mc_tree_color": "Class hues", "mc_pc_norm": True,
    "mc_pc_opacity": 0.55, "mc_net_layout": "Community ring", "mc_net_arrows": True,
    "mc_bubble_pack": "Phyllotaxis", "mc_bubble_labels": True, "mc_seq": "Cividis",
    "mc_seed": 7,
}


def _norm(s: str) -> str:
    return str(s or "").strip().lower().replace(" ", "_")


def _class_counts(concepts):
    return {c: sum(1 for x in concepts if x.get("classification") == c) for c in theme.CLASS_ORDER}


def _bar(concepts, cfg, pal):
    counts = _class_counts(concepts)
    conf = {c: float(np.mean([x.get("confidence", 0.5) for x in concepts
                              if x.get("classification") == c] or [0.0])) for c in theme.CLASS_ORDER}
    total = max(1, len(concepts))
    mode = cfg["bar_mode"]
    y = ([counts[c] for c in theme.CLASS_ORDER] if mode == "Counts"
         else [conf[c] for c in theme.CLASS_ORDER] if mode == "Mean confidence"
         else [100.0 * counts[c] / total for c in theme.CLASS_ORDER])
    labels = [f"{theme.CLASS_GLYPH[c]} {c}<br>{theme.CLASS_SHORT[c]}" for c in theme.CLASS_ORDER]
    horiz = cfg["bar_orient"] == "Horizontal"
    fills = [theme.readable_pair(pal_cls)[0] for pal_cls in
             [theme.CLASS_COLOR[c] for c in theme.CLASS_ORDER]]
    marker = dict(color=fills, line=dict(width=1.2, color=theme.SURFACES[cfg["surface"]]["bg"]))
    if cfg["pattern"]:
        marker["pattern"] = dict(shape=[theme.CLASS_PATTERN[c] for c in theme.CLASS_ORDER],
                                 fillmode="overlay", size=8, solidity=0.16,
                                 fgcolor=theme.SURFACES[cfg["surface"]]["fg"])
    text = [f"{v:.0f}" if mode == "Counts" else f"{v:.2f}" if mode == "Mean confidence"
            else f"{v:.1f}%" for v in y]
    common = dict(marker=marker, text=text, textposition="outside", cliponaxis=False,
                  textfont=dict(size=cfg["font"] + 1, color=theme.SURFACES[cfg["surface"]]["fg"]),
                  hovertemplate="%{x}<br>%{y}<extra></extra>" if not horiz
                  else "%{y}<br>%{x}<extra></extra>")
    fig = go.Figure(go.Bar(x=y, y=labels, orientation="h", **common) if horiz
                    else go.Bar(x=labels, y=y, **common))
    axis_title = {"Counts": "Number of concepts", "Mean confidence": "Mean VLM confidence",
                  "Share of set": "Share of all concepts (%)"}[mode]
    if horiz:
        fig.update_xaxes(title=axis_title, range=[0, max(y) * 1.2 or 1])
    else:
        fig.update_yaxes(title=axis_title, range=[0, max(y) * 1.2 or 1])
    return theme.apply_theme(fig, cfg["surface"], cfg["font"],
                             "Concept counts by provenance class",
                             int(cfg["height"] * cfg["scale"]), legend=False, cartesian=True)


def _matrix(concepts, relationships, cfg, pal):
    names_map = {_norm(c["name"]): c["name"] for c in concepts}
    cls_of = {_norm(c["name"]): c.get("classification", "Text only") for c in concepts}
    conf_of = {_norm(c["name"]): float(c.get("confidence", 0.5)) for c in concepts}
    rels, degree = [], {}
    for r in relationships:
        a, b = names_map.get(_norm(r.get("source"))), names_map.get(_norm(r.get("target")))
        if a and b and a != b:
            w = float(np.clip(r.get("confidence", 0.5), 0, 1))
            if w >= cfg["matrix_thresh"]:
                rels.append((a, b, w))
                degree[a] = degree.get(a, 0) + 1
                degree[b] = degree.get(b, 0) + 1
    names = list(dict.fromkeys([n for n in names_map.values() if n in degree]))
    if not names:
        return theme.empty_figure("No relationships survive the current threshold.", cfg["surface"]), pd.DataFrame()
    if cfg["matrix_order"] == "Degree ↓":
        names.sort(key=lambda n: -degree.get(n, 0))
    elif cfg["matrix_order"] == "Name A→Z":
        names.sort(key=str.lower)
    else:
        names.sort(key=lambda n: (theme.CLASS_ORDER.index(cls_of.get(_norm(n), "Text only")),
                                  -conf_of.get(_norm(n), 0)))
    names = names[:45]
    idx = {n: i for i, n in enumerate(names)}
    M = np.zeros((len(names), len(names)))
    for a, b, w in rels:
        if a in idx and b in idx:
            M[idx[a], idx[b]] = max(M[idx[a], idx[b]], w)
            M[idx[b], idx[a]] = max(M[idx[b], idx[a]], w)
    labels = [theme.humanize(n) for n in names]
    fig = go.Figure(go.Heatmap(
        z=M, x=labels, y=labels, colorscale=theme.scale_colors(cfg["seq"], 11),
        zmin=0, zmax=1, hovertemplate="From %{y}<br>To %{x}<br>Confidence %{z:.2f}<extra></extra>"))
    if cfg["matrix_annot"] and len(names) <= 26:
        anns = []
        for i in range(len(names)):
            for j in range(len(names)):
                if M[i, j] <= 0:
                    continue
                _, tcol = theme.readable_pair(theme.seq_color(cfg["seq"], M[i, j]))
                anns.append(dict(x=labels[j], y=labels[i], text=f"{M[i, j]:.2f}",
                                 showarrow=False, font=dict(size=max(8, cfg["font"] - 3), color=tcol)))
        fig.update_layout(annotations=anns)
    fig.update_xaxes(tickangle=45)
    fig = theme.apply_theme(fig, cfg["surface"], cfg["font"],
                            "Relationship matrix (adjacency proxy)",
                            max(int(cfg["height"] * cfg["scale"]), 30 * len(names) + 160),
                            legend=False, cartesian=True)
    tbl = pd.DataFrame(M, index=labels, columns=labels).reset_index(names="Concept")
    return fig, tbl


def _treemap(concepts, cfg, pal, pillar_of):
    ids, labs, pars, vals, cols, tcols = ["root"], ["All concepts"], [""], [0.0], [], []
    root_fill, root_t = theme.readable_pair("#0F172A", force="white")
    cols.append(root_fill); tcols.append(root_t)
    total = 0.0
    for cls in theme.CLASS_ORDER:
        group = [c for c in concepts if c.get("classification") == cls]
        if not group:
            continue
        cid = f"cls::{cls}"
        cfill, ct = theme.readable_pair(theme.CLASS_COLOR[cls], force="white")
        gval = sum(max(0.05, float(c.get("confidence", 0.5))) for c in group)
        ids.append(cid); labs.append(cls); pars.append("root"); vals.append(gval)
        cols.append(cfill); tcols.append(ct); total += gval
        for i, c in enumerate(group):
            base = (theme.CLASS_COLOR[cls] if cfg["tree_color"] == "Class hues"
                    else pal.get(pillar_of(c["name"]), pal["Unmapped / general"]))
            fill, tcol = theme.readable_pair(theme.tint(base, (i % 8) / 7.0, cfg["seed"] + i))
            ids.append(f"{cid}::{i}"); labs.append(theme.humanize(c["name"]))
            pars.append(cid); vals.append(max(0.05, float(c.get("confidence", 0.5))))
            cols.append(fill); tcols.append(tcol)
    vals[0] = total or 1.0
    fig = go.Figure(go.Treemap(
        ids=ids, labels=labs, parents=pars, values=vals, branchvalues="total",
        text=labs, texttemplate="%{text}", textposition="middle center",
        marker=dict(colors=cols, line=dict(width=1.5, color=theme.SURFACES[cfg["surface"]]["bg"])),
        insidetextfont=dict(size=cfg["font"], family=theme.FONT_STACK, color=tcols),
        pathbar=dict(visible=True, thickness=24),
        hovertemplate="<b>%{label}</b><br>Confidence-weighted area: %{value:.3f}<extra></extra>"))
    return theme.apply_theme(fig, cfg["surface"], cfg["font"],
                             "Treemap · area = confidence, colour = provenance",
                             int(cfg["height"] * cfg["scale"]), legend=False,
                             uniform_min=max(9, cfg["font"] - 3))


def _parallel(concepts, cfg, pal):
    if len(concepts) < 2:
        return theme.empty_figure("At least two concepts are required.", cfg["surface"])
    cls_map = {c: i for i, c in enumerate(theme.CLASS_ORDER)}
    cls_vals = [cls_map.get(c.get("classification", "Text only"), 0) for c in concepts]
    conf = np.array([float(c.get("confidence", 0.5)) for c in concepts])
    nlen = np.array([len(str(c.get("name", ""))) for c in concepts], dtype=float)
    elen = np.array([len(str(c.get("evidence", ""))) for c in concepts], dtype=float)

    def nz(a):
        lo, hi = float(a.min()), float(a.max())
        return (a - lo) / (hi - lo) if hi > lo else np.full_like(a, 0.5)

    dims = [
        dict(label="Confidence", values=nz(conf) if cfg["pc_norm"] else conf,
             range=[0, 1] if cfg["pc_norm"] else [0, 1]),
        dict(label="Provenance class", values=cls_vals, tickvals=[0, 1, 2],
             ticktext=[theme.CLASS_SHORT[c] for c in theme.CLASS_ORDER], range=[0, 2]),
        dict(label="Name length", values=nz(nlen) if cfg["pc_norm"] else nlen),
        dict(label="Evidence length", values=nz(elen) if cfg["pc_norm"] else elen),
    ]
    fig = go.Figure(go.Parcoords(
        line=dict(color=cls_vals, cmin=0, cmax=2,
                  colorscale=[[0, theme.CLASS_COLOR["Text only"]],
                              [0.5, theme.CLASS_COLOR["Validated by text + image"]],
                              [1, theme.CLASS_COLOR["Image enrichment delta"]]],
                  showscale=True, colorbar=dict(title="Class", tickvals=[0, 1, 2],
                                                ticktext=[theme.CLASS_SHORT[c] for c in theme.CLASS_ORDER])),
        dimensions=dims, labelangle=25,
        labelfont=dict(size=cfg["font"], family=theme.FONT_STACK),
        tickfont=dict(size=cfg["font"] - 2), rangefont=dict(size=cfg["font"] - 3),
        opacity=cfg["pc_opacity"]))
    return theme.apply_theme(fig, cfg["surface"], cfg["font"],
                             "Parallel coordinates · evidence and provenance",
                             int(cfg["height"] * cfg["scale"]), legend=False)


def _bubble(concepts, cfg, pal):
    n = len(concepts)
    if n == 0:
        return theme.empty_figure("No concepts to plot.", cfg["surface"])
    if cfg["bubble_pack"] == "Phyllotaxis":
        r = [0.30 + 0.115 * math.sqrt(i + 1) for i in range(n)]
        th = [i * 2.399963229728653 for i in range(n)]
        x = [rr * math.cos(t) for rr, t in zip(r, th)]
        y = [rr * math.sin(t) for rr, t in zip(r, th)]
    else:
        cols = int(math.ceil(math.sqrt(n)))
        x = [(i % cols) - cols / 2 for i in range(n)]
        y = [-(i // cols) + math.ceil(n / cols) / 2 for i in range(n)]
    conf = [float(c.get("confidence", 0.5)) for c in concepts]
    cls = [c.get("classification", "Text only") for c in concepts]
    fills = [theme.readable_pair(theme.tint(theme.CLASS_COLOR[c], 0.45, cfg["seed"] + i))[0]
             for i, c in enumerate(cls)]
    fig = go.Figure(go.Scatter(
        x=x, y=y, mode="markers+text" if cfg["bubble_labels"] else "markers",
        text=[theme.acronym(c["name"]) for c in concepts], textposition="middle center",
        textfont=dict(size=max(8, cfg["font"] - 2), color=theme.SURFACES[cfg["surface"]]["fg"]),
        marker=dict(size=[(20 + 40 * v) * cfg["scale"] for v in conf], color=fills,
                    opacity=0.92, line=dict(width=1.4, color=theme.SURFACES[cfg["surface"]]["bg"]),
                    symbol=["circle" if c == "Text only" else "diamond" if c == "Validated by text + image"
                            else "triangle-up" for c in cls]),
        customdata=[[c["name"], cls[i], conf[i], c.get("source", ""), c.get("evidence", "")[:160]]
                    for i, c in enumerate(concepts)],
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>Confidence %{customdata[2]:.2f}"
                      "<br>Source: %{customdata[3]}<br><i>%{customdata[4]}</i><extra></extra>"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    return theme.apply_theme(fig, cfg["surface"], cfg["font"],
                             "Confidence bubble cloud · size = confidence, shape = class",
                             int(cfg["height"] * cfg["scale"]), legend=False)


def render(concepts: List[Dict[str, Any]], relationships: List[Dict[str, Any]],
           prefs: Dict[str, Any], chart_type: str,
           pillar_of: Callable[[str], str], nx_graph: Optional[nx.Graph] = None,
           categorize: Optional[Callable[[str], str]] = None) -> None:
    console.seed(DEFAULTS)
    if not concepts:
        st.info("No concepts remain after the current MED filters.")
        return
    if chart_type.startswith("Sunburst"):
        hierarchy.render(
            ["All concepts"] + [c for c in theme.CLASS_ORDER if any(x["classification"] == c for x in concepts)]
            + [str(c["name"]) for c in concepts],
            [""] + ["All concepts"] * len([c for c in theme.CLASS_ORDER
                                           if any(x["classification"] == c for x in concepts)])
            + [str(c.get("classification", "Text only")) for c in concepts],
            [0.0] + [0.0] * len([c for c in theme.CLASS_ORDER
                                 if any(x["classification"] == c for x in concepts)])
            + [max(0.05, float(c.get("confidence", 0.5))) for c in concepts],
            categorize or (lambda n: "Unmapped / general"),
            title="MED provenance hierarchy", key_prefix="med_dh")
        return

    with st.container(border=True):
        console.header("MED chart console · live", f"Active chart: {chart_type}")
        a = st.columns(5)
        surface = a[0].selectbox("Surface", ["Global"] + theme.SURFACE_NAMES, key="mc_surface")
        palette = a[1].selectbox("Palette", ["Global"] + theme.PALETTE_NAMES, key="mc_palette")
        font = a[2].slider("Font size", 8, 24, key="mc_font")
        height = a[3].slider("Height", 380, 1200, step=20, key="mc_height")
        scale = a[4].slider("Element scale", 0.5, 2.5, step=0.1, key="mc_scale")
        b = st.columns(5)
        if chart_type.startswith("Grouped bar"):
            b[0].selectbox("Bar metric", ["Counts", "Mean confidence", "Share of set"], key="mc_bar_mode")
            b[1].selectbox("Orientation", ["Vertical", "Horizontal"], key="mc_bar_orient")
            b[2].toggle("Pattern fill (CVD-safe)", key="mc_pattern")
        elif chart_type.startswith("Chord"):
            b[0].selectbox("Order", ["Class then confidence", "Degree ↓", "Name A→Z"], key="mc_matrix_order")
            b[1].slider("Min confidence", 0.0, 1.0, step=0.05, key="mc_matrix_thresh")
            b[2].toggle("Annotate cells", key="mc_matrix_annot")
            b[3].selectbox("Colormap", theme.SEQUENTIAL, key="mc_seq")
        elif chart_type.startswith("Treemap"):
            b[0].selectbox("Colour encodes", ["Class hues", "Pillar hues"], key="mc_tree_color")
        elif chart_type.startswith("Parallel"):
            b[0].toggle("Normalize axes", key="mc_pc_norm")
            b[1].slider("Line opacity", 0.1, 1.0, step=0.05, key="mc_pc_opacity")
        elif chart_type.startswith("Force"):
            b[0].selectbox("Layout", ge.LAYOUTS, key="mc_net_layout")
            b[1].toggle("Arrowheads on image links", key="mc_net_arrows")
        else:
            b[0].selectbox("Packing", ["Phyllotaxis", "Grid"], key="mc_bubble_pack")
            b[1].toggle("Acronym labels", key="mc_bubble_labels")
        with b[4]:
            console.action_row("mc", DEFAULTS, seed_key="mc_seed")

    cfg = dict(surface=console.resolve_surface(surface), font=int(font), height=int(height),
               scale=float(scale), bar_mode=st.session_state["mc_bar_mode"],
               bar_orient=st.session_state["mc_bar_orient"], pattern=bool(st.session_state["mc_pattern"]),
               matrix_order=st.session_state["mc_matrix_order"],
               matrix_thresh=float(st.session_state["mc_matrix_thresh"]),
               matrix_annot=bool(st.session_state["mc_matrix_annot"]),
               tree_color=st.session_state["mc_tree_color"], pc_norm=bool(st.session_state["mc_pc_norm"]),
               pc_opacity=float(st.session_state["mc_pc_opacity"]),
               bubble_pack=st.session_state["mc_bubble_pack"],
               bubble_labels=bool(st.session_state["mc_bubble_labels"]),
               seq=st.session_state["mc_seq"], seed=int(st.session_state.get("mc_seed", 7)))
    pal = theme.PALETTES[console.resolve_palette(palette)]
    table = pd.DataFrame(concepts)

    if chart_type.startswith("Grouped bar"):
        fig, key = _bar(concepts, cfg, pal), "med_class_bar"
    elif chart_type.startswith("Chord"):
        fig, table = _matrix(concepts, relationships, cfg, pal)
        key = "med_relationship_matrix"
    elif chart_type.startswith("Treemap"):
        fig, key = _treemap(concepts, cfg, pal, pillar_of), "med_treemap"
    elif chart_type.startswith("Parallel"):
        fig, key = _parallel(concepts, cfg, pal), "med_parallel"
    elif chart_type.startswith("Force"):
        from . import med_network
        med_network.render(concepts, relationships, nx_graph, cfg, pal, key_prefix="med_primary_force")
        return
    else:
        fig, key = _bubble(concepts, cfg, pal), "med_bubble"

    rec = exportkit.register(TAB, key, f"MED · {chart_type}", fig=fig, table=table,
                             meta={"chart_type": chart_type, "n_concepts": len(concepts), "config": cfg})
    exportkit.show(fig)
    exportkit.export_bar(rec)
    exportkit.chips([{"color": theme.CLASS_COLOR[c],
                      "label": f"{theme.CLASS_GLYPH[c]} {c} ({theme.CLASS_SHORT[c]}) · "
                               f"{sum(1 for x in concepts if x.get('classification') == c)}"}
                     for c in theme.CLASS_ORDER])
