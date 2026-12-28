#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MED tab · evidence-weighted QDWA pillar shift (dumbbell / delta / waterfall / heatmap)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import console, exportkit, theme

TAB = "med"
DEFAULTS = {
    "mq_view": "Dumbbell (text → multimodal)", "mq_surface": "Global", "mq_palette": "Global",
    "mq_font": 13, "mq_height": 520, "mq_sort": "|Δ| ↓", "mq_annot": True,
    "mq_marker": 11, "mq_line": 2.5, "mq_zero_line": True, "mq_seq": "RdBu",
}


def render(qdf: pd.DataFrame, audit: Dict[str, Any], prefs: Dict[str, Any],
           show_formula: bool = True) -> None:
    console.seed(DEFAULTS)
    if qdf is None or qdf.empty:
        st.info("No QDWA pillar weights available.")
        return
    with st.container(border=True):
        console.header("QDWA shift console · live",
                       "Δ is a redistribution of normalized weight: ΣΔ = 0 by construction.")
        a = st.columns(5)
        view = a[0].selectbox("View", ["Dumbbell (text → multimodal)", "Grouped bars",
                                       "Diverging Δ", "Waterfall of Δ", "Pillar heatmap"], key="mq_view")
        sort = a[1].selectbox("Order", ["|Δ| ↓", "Δ ↓", "Pillar order", "Multimodal weight ↓"], key="mq_sort")
        surface = a[2].selectbox("Surface", ["Global"] + theme.SURFACE_NAMES, key="mq_surface")
        font = a[3].slider("Font size", 8, 24, key="mq_font")
        height = a[4].slider("Height", 340, 1000, step=20, key="mq_height")
        b = st.columns(4)
        annot = b[0].toggle("Value annotations", key="mq_annot")
        marker = b[1].slider("Marker size", 5, 22, key="mq_marker")
        line = b[2].slider("Connector width", 1.0, 6.0, step=0.5, key="mq_line")
        with b[3]:
            console.action_row("mq", DEFAULTS)

    surface_name = console.resolve_surface(surface)
    s = theme.SURFACES[surface_name]
    pal = theme.PALETTES[console.resolve_palette(palette := "Global")]
    df = qdf.copy()
    if sort == "|Δ| ↓":
        df = df.reindex(df["Delta"].abs().sort_values(ascending=False).index)
    elif sort == "Δ ↓":
        df = df.sort_values("Delta", ascending=False)
    elif sort == "Multimodal weight ↓":
        df = df.sort_values("Text + image", ascending=False)
    df = df.reset_index(drop=True)
    pillars = df["Pillar"].tolist()
    cfg_h = max(int(height), 30 * len(pillars) + 130)

    if view.startswith("Dumbbell"):
        order = df.iloc[::-1]
        fig = go.Figure()
        for _, r in order.iterrows():
            up = r["Delta"] >= 0
            fig.add_trace(go.Scatter(
                x=[r["Text only"], r["Text + image"]], y=[r["Pillar"], r["Pillar"]],
                mode="lines", line=dict(color="#16A34A" if up else "#DC2626", width=line),
                hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(
            x=order["Text only"], y=order["Pillar"], mode="markers", name="Text only",
            marker=dict(size=marker, color="#64748B", line=dict(width=1.5, color=s["bg"])),
            hovertemplate="%{y}<br>Text only: %{x:.4f}<extra></extra>"))
        fig.add_trace(go.Scatter(
            x=order["Text + image"], y=order["Pillar"], mode="markers", name="Text + image",
            marker=dict(size=marker, color="#0EA5E9", symbol="diamond",
                        line=dict(width=1.5, color=s["bg"])),
            hovertemplate="%{y}<br>Text + image: %{x:.4f}<extra></extra>"))
        if annot:
            for _, r in order.iterrows():
                fig.add_annotation(x=max(r["Text only"], r["Text + image"]), y=r["Pillar"],
                                   text=f"Δ {r['Delta']:+.4f}", showarrow=False, xanchor="left",
                                   xshift=12, font=dict(size=font - 1,
                                                        color="#16A34A" if r["Delta"] >= 0 else "#DC2626"))
        fig.update_xaxes(title="Normalized pillar weight", range=[0, float(df[["Text only", "Text + image"]].max().max()) * 1.28])
        theme.apply_theme(fig, surface_name, font, "QDWA · text-only → evidence-weighted multimodal",
                          cfg_h, legend=True, cartesian=True)
    elif view.startswith("Grouped"):
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Text only", x=pillars, y=df["Text only"], marker_color="#64748B",
                             text=[f"{v:.3f}" for v in df["Text only"]] if annot else None,
                             textposition="outside"))
        fig.add_trace(go.Bar(name="Text + image", x=pillars, y=df["Text + image"], marker_color="#0EA5E9",
                             text=[f"{v:.3f}" for v in df["Text + image"]] if annot else None,
                             textposition="outside"))
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="Normalized pillar weight")
        theme.apply_theme(fig, surface_name, font, "QDWA pillar weights", int(height),
                          legend=True, cartesian=True)
        fig.update_xaxes(tickangle=25)
    elif view.startswith("Diverging"):
        colors = ["#16A34A" if v >= 0 else "#DC2626" for v in df["Delta"]]
        fig = go.Figure(go.Bar(x=pillars, y=df["Delta"], marker_color=colors,
                               marker_line=dict(width=1, color=s["bg"]),
                               text=[f"{v:+.4f}" for v in df["Delta"]] if annot else None,
                               textposition="outside"))
        fig.add_hline(y=0, line_color=s["line"], line_width=1.5)
        fig.update_yaxes(title="Δ normalized pillar weight")
        theme.apply_theme(fig, surface_name, font, "QDWA weight redistribution (Δ)",
                          int(height), legend=False, cartesian=True)
        fig.update_xaxes(tickangle=25)
    elif view.startswith("Waterfall"):
        fig = go.Figure(go.Waterfall(
            x=pillars, y=df["Delta"], measure=["relative"] * len(pillars),
            connector=dict(line=dict(color=s["line"], width=1.4)),
            increasing=dict(marker=dict(color="#16A34A")),
            decreasing=dict(marker=dict(color="#DC2626")),
            text=[f"{v:+.4f}" for v in df["Delta"]] if annot else None, textposition="outside"))
        fig.update_yaxes(title="Cumulative Δ (ΣΔ ≈ 0)")
        theme.apply_theme(fig, surface_name, font, "QDWA Δ waterfall · conservation check",
                          int(height), legend=False, cartesian=True)
        fig.update_xaxes(tickangle=25)
    else:
        z = df[["Text only", "Text + image", "Delta"]].to_numpy().T
        fig = go.Figure(go.Heatmap(
            z=z, x=pillars, y=["Text only", "Text + image", "Δ"],
            colorscale=theme.scale_colors("Cividis", 11),
            text=np.round(z, 4), texttemplate="%{text}", textfont=dict(size=font - 1),
            hovertemplate="%{y} · %{x}<br>%{z:.5f}<extra></extra>"))
        theme.apply_theme(fig, surface_name, font, "QDWA weight decomposition",
                          int(height), legend=False, cartesian=True)
        fig.update_xaxes(tickangle=25)

    rec = exportkit.register(TAB, "med_qdwa_shift", f"MED · QDWA {view}", fig=fig, table=qdf,
                             meta=audit)
    exportkit.show(fig)
    exportkit.export_bar(rec)
    total = float(qdf["Delta"].sum())
    mx = qdf.loc[qdf["Delta"].idxmax()]
    mn = qdf.loc[qdf["Delta"].idxmin()]
    c = st.columns(4)
    c[0].metric("ΣΔ (conservation)", f"{total:+.3e}")
    c[1].metric("Largest increase", f"{mx['Delta']:+.4f}", mx["Pillar"], delta_color="off")
    c[2].metric("Largest decrease", f"{mn['Delta']:+.4f}", mn["Pillar"], delta_color="off")
    c[3].metric("Σ multimodal weight", f"{float(qdf['Text + image'].sum()):.4f}")
    st.info("A negative Δ means a pillar's share of the normalized distribution decreased relative "
            "to the others. It does not mean the image is detrimental: each distribution sums to one, "
            "so positive shifts are balanced by negative shifts.")


def formula_panel() -> None:
    st.markdown("**MED set definitions**")
    st.latex(r"A=\{\text{text-derived concepts}\},\quad B=\{\text{image-grounded concepts}\}")
    st.latex(r"A\setminus B:\ \text{text-only};\quad A\cap B:\ \text{validated};\quad B\setminus A:\ \text{image enrichment}")
    st.markdown("**Evidence-weighted QDWA**")
    st.latex(r"s_i^{\mathrm{text}}=\frac{1}{N_t}\sum_{c\in C_t}\cos(\mathbf e_c,\mathbf p_i)")
    st.latex(r"s_i^{\mathrm{image}}=\frac{\sum_j q_j\cos(\mathbf e_j,\mathbf p_i)}{\sum_j q_j},\quad q_j\in[0,1]")
    st.latex(r"\alpha=\frac{N_t}{N_t+\sum_j q_j},\quad\beta=1-\alpha")
    st.latex(r"z_i=\alpha s_i^{\mathrm{text}}+\beta s_i^{\mathrm{image}}+\lambda k_i")
    st.latex(r"w_i=\frac{\exp(z_i/T)}{\sum_r\exp(z_r/T)},\quad\Delta_i=w_i^{\mathrm{multi}}-w_i^{\mathrm{text}}")
    st.latex(r"\sum_i w_i=1,\qquad \sum_i\Delta_i=0")
    st.caption("A negative Δ is a relative redistribution of normalized weight, not a penalty.")
