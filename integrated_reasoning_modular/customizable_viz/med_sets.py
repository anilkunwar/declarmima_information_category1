#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MED tab · set-structure summary: proportional Venn, UpSet intersections, composition."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from . import console, exportkit, theme

TAB = "med"
DEFAULTS = {
    "mv_view": "Proportional Venn", "mv_surface": "Global", "mv_font": 14,
    "mv_height": 460, "mv_opacity": 0.42, "mv_counts": True, "mv_names": False,
}


def _lens_area(r1, r2, d):
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return math.pi * min(r1, r2) ** 2
    a1 = r1 * r1 * math.acos((d * d + r1 * r1 - r2 * r2) / (2 * d * r1))
    a2 = r2 * r2 * math.acos((d * d + r2 * r2 - r1 * r1) / (2 * d * r2))
    a3 = 0.5 * math.sqrt(max(0.0, (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2)))
    return a1 + a2 - a3


def _venn(nA, nB, nAB, cfg):
    surface = cfg["surface"]
    s = theme.SURFACES[surface]
    if nA + nB == 0:
        return theme.empty_figure("Both concept sets are empty.", surface)
    r1 = math.sqrt(max(nA, 1) / math.pi) * 1.6
    r2 = math.sqrt(max(nB, 1) / math.pi) * 1.6
    target = float(nAB) / max(1.0, float(max(nA, nB))) * math.pi * min(r1, r2) ** 2
    lo, hi = abs(r1 - r2), r1 + r2
    for _ in range(80):
        mid = (lo + hi) / 2
        if _lens_area(r1, r2, mid) > target:
            lo = mid
        else:
            hi = mid
    d = (lo + hi) / 2
    c1x, c2x = -d / 2, d / 2
    fig = go.Figure()
    for cx, r, col, name in ((c1x, r1, theme.CLASS_COLOR["Text only"], "A · text-derived"),
                             (c2x, r2, theme.CLASS_COLOR["Image enrichment delta"], "B · image-grounded")):
        t = np.linspace(0, 2 * np.pi, 240)
        fig.add_trace(go.Scatter(x=cx + r * np.cos(t), y=r * np.sin(t), fill="toself",
                                 fillcolor=theme.rgba(col, cfg["opacity"]),
                                 line=dict(color=col, width=2.5), name=name,
                                 hovertemplate=f"{name}<extra></extra>"))
    if cfg["counts"]:
        fig.add_annotation(x=c1x - r1 * 0.45, y=0, text=f"<b>A − B</b><br>{nA - nAB}",
                           showarrow=False, font=dict(size=cfg["font"] + 2, color=s["fg"]))
        fig.add_annotation(x=(c1x + c2x) / 2, y=0, text=f"<b>A ∩ B</b><br>{nAB}",
                           showarrow=False, font=dict(size=cfg["font"] + 2,
                                                      color=theme.CLASS_COLOR["Validated by text + image"]))
        fig.add_annotation(x=c2x + r2 * 0.45, y=0, text=f"<b>B − A</b><br>{nB - nAB}",
                           showarrow=False, font=dict(size=cfg["font"] + 2, color=s["fg"]))
    fig.add_annotation(x=c1x, y=r1 * 1.16, text="A · text", showarrow=False,
                       font=dict(size=cfg["font"], color=s["muted"]))
    fig.add_annotation(x=c2x, y=r2 * 1.16, text="B · image", showarrow=False,
                       font=dict(size=cfg["font"], color=s["muted"]))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    return theme.apply_theme(fig, surface, cfg["font"], "MED set structure · proportional Venn",
                             cfg["height"], legend=True)


def _upset(text_only, validated, enrichment, cfg):
    surface = cfg["surface"]
    s = theme.SURFACES[surface]
    groups = [("A − B", text_only, (1, 0), theme.CLASS_COLOR["Text only"]),
              ("A ∩ B", validated, (1, 1), theme.CLASS_COLOR["Validated by text + image"]),
              ("B − A", enrichment, (0, 1), theme.CLASS_COLOR["Image enrichment delta"])]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32],
                        vertical_spacing=0.06)
    xs = [g[0] for g in groups]
    fig.add_trace(go.Bar(x=xs, y=[len(g[1]) for g in groups],
                         marker=dict(color=[g[3] for g in groups],
                                     line=dict(width=1.2, color=s["bg"])),
                         text=[len(g[1]) for g in groups], textposition="outside",
                         showlegend=False,
                         hovertemplate="%{x}<br>%{y} concepts<extra></extra>"), row=1, col=1)
    for j, setname in enumerate(["A · text", "B · image"]):
        y = 1 - j
        for i, g in enumerate(groups):
            active = g[2][j] == 1
            fig.add_trace(go.Scatter(x=[g[0]], y=[y], mode="markers", showlegend=False,
                                     marker=dict(size=17, color=g[3] if active else s["line"],
                                                 line=dict(width=1.5, color=s["bg"])),
                                     hovertemplate=f"{g[0]}<br>{setname}: "
                                                   f"{'in' if active else 'out'}<extra></extra>"),
                          row=2, col=1)
        fig.add_trace(go.Scatter(x=[g[0] for g in groups if g[2][j] == 1], y=[y] * 2,
                                 mode="lines", line=dict(color=s["muted"], width=2),
                                 showlegend=False, hoverinfo="skip"), row=2, col=1)
    fig.update_yaxes(title="Concepts", row=1, col=1)
    fig.update_yaxes(tickvals=[1, 0], ticktext=["A · text", "B · image"], range=[-0.6, 1.6],
                     row=2, col=1)
    return theme.apply_theme(fig, surface, cfg["font"], "MED intersections · UpSet view",
                             cfg["height"], legend=False, cartesian=True)


def render(text_only: List[str], validated: List[str], enrichment: List[str],
           delta_df: Optional[pd.DataFrame] = None) -> None:
    console.seed(DEFAULTS)
    with st.container(border=True):
        console.header("Set-structure console · live")
        a = st.columns(5)
        view = a[0].selectbox("View", ["Proportional Venn", "UpSet intersections",
                                       "Class composition"], key="mv_view")
        surface = a[1].selectbox("Surface", ["Global"] + theme.SURFACE_NAMES, key="mv_surface")
        font = a[2].slider("Font size", 9, 24, key="mv_font")
        height = a[3].slider("Height", 320, 900, step=20, key="mv_height")
        opacity = a[4].slider("Venn fill opacity", 0.15, 0.8, step=0.05, key="mv_opacity")
        b = st.columns([1, 1, 3])
        counts = b[0].toggle("Show counts", key="mv_counts")
        names = b[1].toggle("List members", key="mv_names")
        with b[2]:
            console.action_row("mv", DEFAULTS)

    cfg = dict(surface=console.resolve_surface(surface), font=int(font),
               height=int(height), opacity=float(opacity), counts=bool(counts))
    nA, nB, nAB = len(text_only) + len(validated), len(enrichment) + len(validated), len(validated)

    if view == "Proportional Venn":
        fig, key, title = _venn(nA, nB, nAB, cfg), "med_venn", "MED · proportional Venn"
    elif view == "UpSet intersections":
        fig, key, title = _upset(text_only, validated, enrichment, cfg), "med_upset", "MED · UpSet"
    else:
        s = theme.SURFACES[cfg["surface"]]
        total = max(1, nA + nB - nAB)
        fig = go.Figure()
        for label, n, cls in (("A − B", len(text_only), "Text only"),
                              ("A ∩ B", nAB, "Validated by text + image"),
                              ("B − A", len(enrichment), "Image enrichment delta")):
            fig.add_trace(go.Bar(x=["MED concept set"], y=[n], name=f"{theme.CLASS_GLYPH[cls]} {label}",
                                 marker_color=theme.CLASS_COLOR[cls], text=[f"{label} · {n}"],
                                 textposition="inside", insidetextanchor="middle",
                                 textfont=dict(size=cfg["font"], color="#FFFFFF"),
                                 hovertemplate=f"{label}<br>{n} concepts<extra></extra>"))
        fig.update_layout(barmode="stack")
        fig.update_yaxes(title="Concepts", range=[0, total])
        fig.update_xaxes(visible=False)
        fig = theme.apply_theme(fig, cfg["surface"], cfg["font"], "MED class composition",
                                cfg["height"], legend=True, cartesian=True)
        key, title = "med_composition", "MED · class composition"

    table = pd.DataFrame([{"Set": "A − B (text only)", "Count": len(text_only),
                           "Members": "; ".join(text_only)},
                          {"Set": "A ∩ B (validated)", "Count": nAB, "Members": "; ".join(validated)},
                          {"Set": "B − A (enrichment)", "Count": len(enrichment),
                           "Members": "; ".join(enrichment)}])
    rec = exportkit.register(TAB, key, title, fig=fig, table=table,
                             meta={"nA": nA, "nB": nB, "nAB": nAB})
    exportkit.show(fig)
    exportkit.export_bar(rec)
    if names:
        c = st.columns(3)
        for col, title_, items, cls in ((c[0], "A − B", text_only, "Text only"),
                                        (c[1], "A ∩ B", validated, "Validated by text + image"),
                                        (c[2], "B − A", enrichment, "Image enrichment delta")):
            col.markdown(f"**{theme.CLASS_GLYPH[cls]} {title_} · {len(items)}**")
            col.markdown("\n".join(f"- {theme.humanize(x)}" for x in items) or "—")
