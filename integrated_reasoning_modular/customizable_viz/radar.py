#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Visualization tab · enhanced concept-distillation radar.

The default 15-polygon overlay is unreadable; the enhanced default is
small-multiples (one polar per concept) with a shared, normalized radial axis.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from . import console, exportkit, theme

TAB = "visualization"
DEFAULTS = {
    "rd_view": "Small multiples", "rd_top": 8, "rd_surface": "Global", "rd_palette": "Global",
    "rd_font": 12, "rd_height": 620, "rd_fill": 0.22, "rd_line": 2, "rd_marker": 5,
    "rd_normalize": True, "rd_grid": True, "rd_cols": 4, "rd_seq": "Cividis",
    "rd_metrics": ["frequency", "semantic_density", "coherence_score", "distillation_efficiency"],
}
METRIC_LABEL = {"frequency": "Frequency", "semantic_density": "Semantic density",
                "coherence_score": "Coherence", "distillation_efficiency": "Distillation efficiency",
                "tfidf_weight": "TF-IDF weight"}


def render(distill_df: pd.DataFrame) -> None:
    console.seed(DEFAULTS)
    if distill_df is None or distill_df.empty:
        st.info("No distillation data for the radar chart.")
        return
    available = [c for c in METRIC_LABEL if c in distill_df.columns]
    console.sanitize_multiselect("rd_metrics", available)
    with st.container(border=True):
        console.header("Concept radar console · live",
                       "Small multiples remove the overplot that makes a 15-polygon radar unreadable.")
        a = st.columns(5)
        view = a[0].selectbox("View", ["Small multiples", "Overlay radar", "Metric heatmap",
                                       "Ranked bars"], key="rd_view")
        top = a[1].slider("Concepts", 3, 30, key="rd_top")
        normalize = a[2].toggle("Normalize 0–1", key="rd_normalize")
        grid = a[3].toggle("Radial gridlines", key="rd_grid")
        cols = a[4].slider("Small-multiple columns", 2, 6, key="rd_cols")
        b = st.columns(5)
        surface = b[0].selectbox("Surface", ["Global"] + theme.SURFACE_NAMES, key="rd_surface")
        palette = b[1].selectbox("Palette", ["Global"] + theme.PALETTE_NAMES, key="rd_palette")
        font = b[2].slider("Font size", 8, 22, key="rd_font")
        height = b[3].slider("Height", 380, 1200, step=20, key="rd_height")
        seq = b[4].selectbox("Heatmap colormap", theme.SEQUENTIAL, key="rd_seq")
        c = st.columns(4)
        fill = c[0].slider("Fill opacity", 0.05, 0.6, step=0.01, key="rd_fill")
        line = c[1].slider("Line width", 1, 5, key="rd_line")
        marker = c[2].slider("Marker size", 2, 12, key="rd_marker")
        metrics = c[3].multiselect("Axes", available, key="rd_metrics")
        console.action_row("rd", DEFAULTS)

    surface_name = console.resolve_surface(surface)
    pal = theme.PALETTES[console.resolve_palette(palette)]
    s = theme.SURFACES[surface_name]
    metrics = metrics or available[:3]
    df = distill_df.head(int(top)).copy()
    norm = df.copy()
    for m in metrics:
        lo, hi = float(distill_df[m].min()), float(distill_df[m].max())
        norm[m] = (df[m] - lo) / (hi - lo) if hi > lo else 0.5
    plot_df = norm if normalize else df
    names = [theme.humanize(str(c)) for c in df["concept"]]
    theta = [METRIC_LABEL[m] for m in metrics]
    keys = [k for k in theme.PILLAR_ORDER if k != "Unmapped / general"]
    colors = [pal[keys[i % len(keys)]] for i in range(len(df))]

    if view == "Small multiples":
        ncols = int(cols)
        nrows = int(np.ceil(len(df) / ncols))
        fig = make_subplots(rows=nrows, cols=ncols,
                            specs=[[{"type": "polar"}] * ncols for _ in range(nrows)],
                            subplot_titles=names, horizontal_spacing=0.06, vertical_spacing=0.10)
        for i, (_, row) in enumerate(plot_df.iterrows()):
            r, c = i // ncols + 1, i % ncols + 1
            vals = [float(row[m]) for m in metrics]
            fig.add_trace(go.Scatterpolar(
                r=vals + vals[:1], theta=theta + theta[:1], fill="toself",
                fillcolor=theme.rgba(colors[i], fill),
                line=dict(color=colors[i], width=line), marker=dict(size=marker),
                name=names[i], showlegend=False,
                hovertemplate="<b>" + names[i] + "</b><br>%{theta}: %{r:.3f}<extra></extra>"),
                row=r, col=c)
            fig.update_polars(
                radialaxis=dict(visible=True, range=[0, 1.05 if normalize else None],
                                showgrid=grid, gridcolor=s["grid"],
                                tickfont=dict(size=max(7, font - 3), color=s["muted"])),
                angularaxis=dict(showgrid=grid, gridcolor=s["grid"],
                                 tickfont=dict(size=max(7, font - 2), color=s["fg"])),
                row=r, col=c)
        fig.update_layout(height=max(int(height), 250 * nrows))
        for ann in fig.layout.annotations:
            ann.font = dict(size=font, color=s["fg"], family=theme.FONT_STACK)
        theme.apply_theme(fig, surface_name, font, "Concept distillation · small multiples",
                          legend=False, margins=dict(l=30, r=30, t=80, b=30))
    elif view == "Overlay radar":
        fig = go.Figure()
        for i, (_, row) in enumerate(plot_df.iterrows()):
            vals = [float(row[m]) for m in metrics]
            fig.add_trace(go.Scatterpolar(
                r=vals + vals[:1], theta=theta + theta[:1], fill="toself",
                fillcolor=theme.rgba(colors[i], fill),
                line=dict(color=colors[i], width=line), marker=dict(size=marker),
                name=names[i],
                hovertemplate="<b>" + names[i] + "</b><br>%{theta}: %{r:.3f}<extra></extra>"))
        fig.update_layout(polar=dict(
            radialaxis=dict(visible=True, range=[0, 1.05] if normalize else None,
                            showgrid=grid, gridcolor=s["grid"],
                            tickfont=dict(size=font - 2, color=s["muted"])),
            angularaxis=dict(showgrid=grid, gridcolor=s["grid"],
                             tickfont=dict(size=font, color=s["fg"]))))
        theme.apply_theme(fig, surface_name, font, "Concept distillation · overlay radar",
                          int(height), legend=True)
    elif view == "Metric heatmap":
        z = plot_df[metrics].to_numpy(dtype=float)
        fig = go.Figure(go.Heatmap(
            z=z, x=[METRIC_LABEL[m] for m in metrics], y=names,
            colorscale=theme.scale_colors(seq, 11), zmin=0 if normalize else None,
            zmax=1 if normalize else None, text=np.round(z, 3), texttemplate="%{text}",
            textfont=dict(size=font - 1), hovertemplate="%{y} · %{x}<br>%{z:.4f}<extra></extra>"))
        theme.apply_theme(fig, surface_name, font, "Concept × metric heatmap",
                          max(int(height), 26 * len(names) + 120), legend=False, cartesian=True)
    else:
        metric = metrics[0]
        order = df.sort_values(metric)
        fig = go.Figure(go.Bar(
            x=order[metric].astype(float),
            y=[theme.humanize(str(c)) for c in order["concept"]], orientation="h",
            marker=dict(color=[theme.readable_pair(theme.tint(pal["Uncertainty_Minimization"], i / max(1, len(order) - 1)))[0]
                               for i in range(len(order))],
                        line=dict(width=1, color=s["bg"])),
            text=[f"{v:.3g}" for v in order[metric]], textposition="outside", cliponaxis=False))
        fig.update_xaxes(title=METRIC_LABEL[metric])
        theme.apply_theme(fig, surface_name, font, f"Ranked by {METRIC_LABEL[metric]}",
                          max(int(height), 26 * len(order) + 90), legend=False, cartesian=True)

    table = df[["concept"] + metrics].rename(columns={"concept": "Concept", **METRIC_LABEL})
    rec = exportkit.register(TAB, "concept_radar", f"Concept distillation · {view}",
                             fig=fig, table=table,
                             meta={"normalized": bool(normalize), "metrics": metrics, "top": int(top)})
    exportkit.show(fig)
    exportkit.export_bar(rec)
