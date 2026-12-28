#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MED tab · visual-evidence traceability (figure → concept → pillar)."""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import console, exportkit, theme

TAB = "med"
DEFAULTS = {
    "ms_surface": "Global", "ms_palette": "Global", "ms_font": 13, "ms_height": 620,
    "ms_pad": 18, "ms_thick": 20, "ms_opacity": 0.55, "ms_min_conf": 0.0,
    "ms_top": 0, "ms_arrangement": "snap", "ms_color_by": "Pillar", "ms_view": "Sankey",
    "ms_labels": True,
}


def render(visual_rows: List[Dict[str, Any]], visual_keys: set,
           pillar_of: Callable[[str], str],
           figure_overrides: Optional[Dict[str, str]] = None) -> Optional[pd.DataFrame]:
    console.seed(DEFAULTS)
    if not visual_rows:
        st.info("No image-grounded observations are available for the traceability map.")
        return None
    with st.container(border=True):
        console.header("Evidence traceability console · live",
                       "Each flow is one observation; repeated concepts across figures stay separate.")
        a = st.columns(5)
        view = a[0].selectbox("View", ["Sankey", "Flow table", "Per-figure bars"], key="ms_view")
        surface = a[1].selectbox("Surface", ["Global"] + theme.SURFACE_NAMES, key="ms_surface")
        palette = a[2].selectbox("Palette", ["Global"] + theme.PALETTE_NAMES, key="ms_palette")
        font = a[3].slider("Font size", 8, 24, key="ms_font")
        height = a[4].slider("Height", 380, 1200, step=20, key="ms_height")
        b = st.columns(5)
        pad = b[0].slider("Node padding", 4, 50, key="ms_pad")
        thick = b[1].slider("Node thickness", 8, 44, key="ms_thick")
        opacity = b[2].slider("Link opacity", 0.1, 1.0, step=0.05, key="ms_opacity")
        minconf = b[3].slider("Min confidence", 0.0, 1.0, step=0.05, key="ms_min_conf")
        top = b[4].number_input("Top-K flows (0=all)", 0, 400, key="ms_top")
        c = st.columns(4)
        arrangement = c[0].selectbox("Arrangement", ["snap", "perpendicular", "freeform", "fixed"],
                                     key="ms_arrangement")
        color_by = c[1].selectbox("Node colour", ["Pillar", "Stage", "Confidence ramp"], key="ms_color_by")
        labels_on = c[2].toggle("Show node labels", key="ms_labels")
        with c[3]:
            console.action_row("ms", DEFAULTS)

    surface_name = console.resolve_surface(surface)
    pal = theme.PALETTES[console.resolve_palette(palette)]
    s = theme.SURFACES[surface_name]
    overrides = figure_overrides or {}

    rows = []
    for obs in visual_rows:
        if not isinstance(obs, dict):
            continue
        name = str(obs.get("display_name") or obs.get("name") or "").strip()
        if not name:
            continue
        norm = str(obs.get("name", name)).strip().lower().replace(" ", "_")
        if visual_keys and norm not in visual_keys:
            continue
        conf = float(np.clip(obs.get("confidence", 0.6), 0, 1))
        if conf < float(minconf):
            continue
        raw_fig = str(obs.get("figure") or "Uploaded image")
        rows.append({"Figure": overrides.get(raw_fig, raw_fig), "Concept": name,
                     "Pillar": theme.PILLAR_DISPLAY.get(pillar_of(name), pillar_of(name)),
                     "PillarKey": pillar_of(name), "Confidence": conf,
                     "Panel": obs.get("panel_id", "not_found"),
                     "Evidence": str(obs.get("visual_evidence") or obs.get("verbatim_text")
                                     or obs.get("visible_cue") or "")})
    if not rows:
        st.warning("No observations survive the confidence threshold.")
        return None
    df = pd.DataFrame(rows).sort_values("Confidence", ascending=False)
    if int(top) > 0:
        df = df.head(int(top))

    if view == "Flow table":
        rec = exportkit.register(TAB, "med_traceability_table", "MED · evidence flows (table)",
                                 table=df, meta={"n_flows": len(df)})
        st.dataframe(df, use_container_width=True, hide_index=True)
        exportkit.export_bar(rec)
        return df

    if view == "Per-figure bars":
        agg = df.groupby(["Figure", "Pillar"], as_index=False)["Confidence"].sum()
        fig = go.Figure()
        for i, pillar in enumerate(agg["Pillar"].unique()):
            sub = agg[agg["Pillar"] == pillar]
            key = next((k for k, v in theme.PILLAR_DISPLAY.items() if v == pillar), "Unmapped / general")
            fig.add_trace(go.Bar(x=sub["Figure"], y=sub["Confidence"], name=pillar,
                                 marker_color=pal.get(key, "#64748B"),
                                 hovertemplate="%{x} · " + pillar + "<br>Σ confidence %{y:.2f}<extra></extra>"))
        fig.update_layout(barmode="stack")
        fig.update_yaxes(title="Σ confidence-weighted flow")
        theme.apply_theme(fig, surface_name, int(font), "Evidence flow per figure and pillar",
                          int(height), legend=True, cartesian=True)
        rec = exportkit.register(TAB, "med_traceability_bars", "MED · per-figure evidence bars",
                                 fig=fig, table=df, meta={"n_flows": len(df)})
        exportkit.show(fig)
        exportkit.export_bar(rec)
        return df

    labels, index = [], {}

    def node(lab):
        if lab not in index:
            index[lab] = len(labels)
            labels.append(lab)
        return index[lab]

    src, tgt, val, custom, link_colors, node_pillar = [], [], [], [], [], {}
    for _, r in df.iterrows():
        f, c, p = node(r["Figure"]), node(r["Concept"]), node(r["Pillar"])
        node_pillar[p] = r["PillarKey"]
        flow = max(0.01, float(r["Confidence"]))
        src += [f, c]; tgt += [c, p]; val += [flow, flow]
        custom += [r["Evidence"], r["Evidence"]]
        base = pal.get(r["PillarKey"], "#64748B")
        link_colors += [theme.rgba(base, float(opacity) * 0.7), theme.rgba(base, float(opacity))]

    stage_of = {i: ("Figure" if lab in set(df["Figure"]) else
                    "Concept" if lab in set(df["Concept"]) else "Pillar")
                for i, lab in enumerate(labels)}
    node_colors = []
    for i, lab in enumerate(labels):
        if color_by == "Pillar":
            base = pal.get(node_pillar.get(i, "Unmapped / general"), "#94A3B8")
        elif color_by == "Stage":
            base = {"Figure": pal["Laser_Beam_Geometry"], "Concept": pal["Melt_Pool_Dynamics"],
                    "Pillar": pal["Configurations"]}[stage_of[i]]
        else:
            base = theme.seq_color("Cividis", i / max(1, len(labels) - 1))
        node_colors.append(theme.readable_pair(theme.tint(base, 0.35))[0])

    fig = go.Figure(go.Sankey(
        arrangement=arrangement,
        node=dict(label=labels if labels_on else [""] * len(labels),
                  pad=int(pad), thickness=int(thick), color=node_colors,
                  line=dict(color=s["line"], width=0.6),
                  hovertemplate="<b>%{label}</b><br>Total flow %{value:.2f}<extra></extra>"),
        link=dict(source=src, target=tgt, value=val, color=link_colors, customdata=custom,
                  hovertemplate="%{source.label} → %{target.label}<br>"
                                "Confidence-weighted flow %{value:.2f}<br>"
                                "<i>%{customdata}</i><extra></extra>")))
    theme.apply_theme(fig, surface_name, int(font), "Figure → visual concept → QDWA pillar",
                      int(height), legend=False, margins=dict(l=10, r=10, t=54, b=10))
    rec = exportkit.register(TAB, "med_traceability_sankey", "MED · evidence traceability Sankey",
                             fig=fig, table=df, meta={"n_flows": len(df), "arrangement": arrangement})
    exportkit.show(fig)
    exportkit.export_bar(rec)
    return df
