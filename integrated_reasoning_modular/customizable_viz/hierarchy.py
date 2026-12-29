#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Visualization tab · enhanced domain hierarchy (sunburst / icicle / treemap / bars).

Reuses the geometry-aware label engine so N=36+ sector labels never shrink into
unreadable slivers: strings are shortened instead of the font.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import console, exportkit, theme

TAB = "visualization"
DEFAULTS = {
    "dh_view": "Sunburst", "dh_surface": "Global", "dh_palette": "Global",
    "dh_font": 13, "dh_min_font": 10, "dh_height": 780, "dh_hole": 0.30,
    "dh_orientation": "radial", "dh_label_mode": "Auto fit", "dh_rings": 2,
    "dh_rotation": 0, "dh_border": 1.5, "dh_opacity": 1.0, "dh_sizing": "Frequency",
    "dh_color_by": "Category hues", "dh_seq": "Cividis", "dh_sort": "Frequency ↓",
    "dh_humanize": True, "dh_values": False, "dh_legend_cols": 3, "dh_top": 0,
    "dh_search": "", "dh_seed": 7,
}


def build_nodes(labels: List[str], parents: List[str], values: List[float],
                cfg: Dict[str, Any], pal: Dict[str, str], categorize) -> Tuple[List[Dict], int]:
    depth: Dict[str, int] = {}
    pmap = {labels[i]: parents[i] for i in range(len(labels))}

    def get_depth(lab, seen=None):
        seen = seen or set()
        if lab in seen or lab not in pmap:
            return 0
        seen.add(lab)
        p = pmap[lab]
        return 0 if not p else 1 + get_depth(p, seen)

    for lab in labels:
        depth[lab] = get_depth(lab)

    nodes, key = [], 0
    cat_of = {}
    for i, lab in enumerate(labels):
        d = depth[lab]
        parent = parents[i]
        val = float(values[i])
        if cfg["sizing"] == "Equal angles" and d == max(depth.values()):
            val = 1.0
        if d == 0:
            fill, tcol = theme.readable_pair(theme.deepen(pal["Laser_Beam_Geometry"], 0.35), force="white")
            cat = "Unmapped / general"
        elif d == 1:
            cat = str(lab).replace(" ", "_").title().replace("_", "_")
            match = next((k for k in theme.PILLAR_ORDER
                          if theme.PILLAR_DISPLAY[k].lower() == str(lab).lower()), None)
            cat = match or "Unmapped / general"
            base = pal.get(cat, pal["Unmapped / general"])
            fill, tcol = theme.readable_pair(theme.deepen(base, 0.62), force="white")
        else:
            cat = categorize(str(lab))
            if cat not in pal:
                cat = "Unmapped / general"
            key += 1
            base = pal.get(cat, pal["Unmapped / general"])
            raw_fill = (theme.tint(base, (key % 9) / 8.0, cfg["seed"] + key)
                        if cfg["color_by"] == "Category hues"
                        else theme.seq_color(cfg["seq"], min(1.0, val / max(1.0, max(values)))))
            fill, tcol = theme.readable_pair(raw_fill)
        cat_of[lab] = cat
        nodes.append(dict(id=f"n{i}", parent_id="", label=str(lab), depth=d, value=val,
                          fill=fill, text_color=tcol, key=str(key) if d >= 2 else "",
                          category=cat, raw=str(lab)))
    by_label = {n["label"]: n for n in nodes}
    for i, n in enumerate(nodes):
        p = parents[i]
        n["parent_id"] = by_label[p]["id"] if p and p in by_label else ""
    # recompute branch totals for "total" semantics
    max_d = max(n["depth"] for n in nodes)
    for d in range(max_d, 0, -1):
        for n in nodes:
            if n["depth"] == d - 1:
                kids = [c for c in nodes if c["parent_id"] == n["id"]]
                if kids:
                    n["value"] = sum(c["value"] for c in kids)
    if cfg["top"] > 0:
        for p in [n for n in nodes if n["depth"] == 1]:
            kids = sorted([c for c in nodes if c["parent_id"] == p["id"]],
                          key=lambda c: -c["value"])
            drop = {c["id"] for c in kids[cfg["top"]:]}
            nodes = [n for n in nodes if n["id"] not in drop]
    if cfg["sort"] == "Name A→Z":
        nodes.sort(key=lambda n: (n["depth"], n["label"].lower()))
    else:
        nodes.sort(key=lambda n: (n["depth"], -n["value"]))
    root = next(n for n in nodes if n["depth"] == 0)
    root["value"] = sum(n["value"] for n in nodes if n["depth"] == 1) or 1.0
    return nodes, max(n["depth"] for n in nodes)


def _arrays(nodes, root_value):
    return ([n["id"] for n in nodes], [n["label"] for n in nodes],
            [n["parent_id"] for n in nodes], [float(n["value"]) for n in nodes],
            [n["fill"] for n in nodes], [n["text_color"] for n in nodes],
            [[theme.PILLAR_DISPLAY.get(n["category"], n["category"]),
              float(n["value"]), 100.0 * n["value"] / max(1e-9, root_value),
              n["key"] or "—", n["label"]] for n in nodes])


_HOVER = ("<b>%{customdata[4]}</b><br>Category: %{customdata[0]}<br>"
          "Value: %{customdata[1]:.3g}<br>Share: %{customdata[2]:.1f}%<br>"
          "Legend key: %{customdata[3]}<extra></extra>")


def render(labels: List[str], parents: List[str], values: List[float],
           categorize, title: str = "Domain hierarchy",
           key_prefix: str = "dh") -> None:
    """Render a hierarchy chart with an instance-specific widget namespace.

    ``key_prefix`` must differ when this renderer is used more than once on the
    same Streamlit page (for example, ``dh`` in the Visualization tab and
    ``med_dh`` in the MED tab). This prevents duplicate widget IDs while
    keeping each panel's settings independent.
    """
    key_prefix = str(key_prefix or "dh").strip().replace(" ", "_")
    widget_key = lambda name: f"{key_prefix}_{name}"
    state_defaults = {widget_key(k.removeprefix("dh_")): v for k, v in DEFAULTS.items()}
    console.seed(state_defaults)
    if not labels or len(labels) < 2:
        st.info("Not enough categories for a hierarchy chart.")
        return
    with st.container(border=True):
        console.header("Hierarchy console · live",
                       "Labels auto-fit to sector geometry; keys resolve in the legend below.")
        a = st.columns(5)
        view = a[0].selectbox("View", ["Sunburst", "Icicle", "Treemap", "Ranked bars"], key=widget_key("view"))
        label_mode = a[1].selectbox("Labels", ["Auto fit", "Full names", "Short", "Acronyms",
                                               "Keys only", "None (legend only)"], key=widget_key("label_mode"))
        orientation = a[2].selectbox("Text orientation", ["radial", "horizontal", "tangential", "auto"],
                                     key=widget_key("orientation"))
        sizing = a[3].selectbox("Sector sizing", ["Frequency", "Equal angles"], key=widget_key("sizing"))
        color_by = a[4].selectbox("Colour encodes", ["Category hues", "Value ramp"], key=widget_key("color_by"))
        b = st.columns(5)
        surface = b[0].selectbox("Surface", ["Global"] + theme.SURFACE_NAMES, key=widget_key("surface"))
        palette = b[1].selectbox("Palette", ["Global"] + theme.PALETTE_NAMES, key=widget_key("palette"))
        seq = b[2].selectbox("Ramp colormap", theme.SEQUENTIAL, key=widget_key("seq"),
                             disabled=color_by != "Value ramp")
        font = b[3].slider("Label size", 8, 26, key=widget_key("font"))
        min_font = b[4].slider("Minimum readable", 7, 16, key=widget_key("min_font"))
        c = st.columns(5)
        height = c[0].slider("Height", 420, 1200, step=20, key=widget_key("height"))
        hole = c[1].slider("Centre hole", 0.12, 0.60, step=0.02, key=widget_key("hole"))
        rings = c[2].number_input("Rings shown", 1, 3, key=widget_key("rings"))
        rotation = c[3].slider("Rotation °", 0, 360, step=5, key=widget_key("rotation"))
        border = c[4].slider("Border px", 0.0, 4.0, step=0.5, key=widget_key("border"))
        d = st.columns(5)
        opacity = d[0].slider("Leaf opacity", 0.5, 1.0, step=0.05, key=widget_key("opacity"))
        top = d[1].number_input("Top-N per category (0=all)", 0, 100, key=widget_key("top"))
        sort = d[2].selectbox("Order", ["Frequency ↓", "Name A→Z"], key=widget_key("sort"))
        humanize = d[3].toggle("Humanize labels", key=widget_key("humanize"))
        show_values = d[4].toggle("Values on leaves", key=widget_key("values"))
        e = st.columns([1.4, 1, 2])
        legend_cols = e[0].slider("Legend columns", 1, 4, key=widget_key("legend_cols"))
        search = e[1].text_input("Search", key=widget_key("search"), placeholder="e.g. porosity")
        with e[2]:
            console.action_row(key_prefix, state_defaults, seed_key=widget_key("seed"))

    surface_name = console.resolve_surface(surface)
    pal = theme.PALETTES[console.resolve_palette(palette)]
    cfg = dict(surface=surface_name, font=int(font), min_font=int(min_font), height=int(height),
               hole=float(hole), rings=int(rings), rotation=int(rotation), border=float(border),
               opacity=float(opacity), sizing=sizing, color_by=color_by, seq=seq, sort=sort,
               humanize=bool(humanize), values=bool(show_values), top=int(top),
               seed=int(st.session_state.get(widget_key("seed"), 7)))
    nodes, max_depth = build_nodes(labels, parents, values, cfg, pal, categorize)
    if search.strip():
        q = search.strip().lower()
        keep = {n["id"] for n in nodes if q in n["label"].lower()}
        keep |= {n["id"] for n in nodes if n["depth"] <= 1}
        for n in nodes:
            if n["id"] in keep and n["parent_id"]:
                keep.add(n["parent_id"])
        nodes = [n for n in nodes if n["id"] in keep]
    root_value = next(n["value"] for n in nodes if n["depth"] == 0)
    ids, labs, pars, vals, colors, tcols, custom = _arrays(nodes, root_value)
    rings_eff = max(1, min(cfg["rings"], max_depth))
    radius_px = 0.5 * cfg["height"] - 10.0

    texts, decisions = [], []
    for n in nodes:
        if n["depth"] > rings_eff:
            texts.append(""); decisions.append("hidden"); continue
        arc, thick = theme.sector_box(n["depth"], n["value"] / max(1e-9, root_value),
                                      cfg["hole"], rings_eff, radius_px)
        full = theme.humanize(n["label"], cfg["humanize"])
        if n["depth"] == 0:
            full = f"{full}<br>N = {sum(1 for x in nodes if x['depth'] == max_depth)}"
        lab, dec = theme.choose_label(full, n["raw"], int(n["key"] or 0), arc, thick,
                                      orientation, cfg["font"], cfg["min_font"], label_mode)
        if lab and cfg["values"] and n["depth"] == max_depth and dec in ("full", "short"):
            lab = f"{lab}<br>{n['value']:.3g}"
        texts.append(lab); decisions.append(dec)

    if view == "Sunburst":
        fig = go.Figure(go.Sunburst(
            ids=ids, labels=labs, parents=pars, values=vals, branchvalues="total",
            text=texts, texttemplate="%{text}", customdata=custom, hovertemplate=_HOVER,
            sort=False, rotation=cfg["rotation"], maxdepth=rings_eff,
            insidetextorientation=orientation,
            insidetextfont=dict(size=cfg["font"], family=theme.FONT_STACK, color=tcols),
            textfont=dict(size=cfg["font"], family=theme.FONT_STACK, color=tcols),
            leaf=dict(opacity=cfg["opacity"]),
            marker=dict(colors=colors, line=dict(width=cfg["border"],
                                                 color=theme.SURFACES[surface_name]["bg"]))))
    elif view == "Icicle":
        fig = go.Figure(go.Icicle(
            ids=ids, labels=labs, parents=pars, values=vals, branchvalues="total",
            text=texts, texttemplate="%{text}", customdata=custom, hovertemplate=_HOVER,
            sort=False, maxdepth=rings_eff, tiling=dict(orientation="h", pad=int(cfg["border"])),
            #insidetextorientation="horizontal",
            insidetextfont=dict(size=cfg["font"], family=theme.FONT_STACK, color=tcols),
            marker=dict(colors=colors, line=dict(width=cfg["border"],
                                                 color=theme.SURFACES[surface_name]["bg"])),
            pathbar=dict(visible=True, thickness=22), leaf=dict(opacity=cfg["opacity"])))
    elif view == "Treemap":
        fig = go.Figure(go.Treemap(
            ids=ids, labels=labs, parents=pars, values=vals, branchvalues="total",
            text=texts, texttemplate="%{text}", customdata=custom, hovertemplate=_HOVER,
            sort=False, maxdepth=rings_eff, tiling=dict(pad=int(max(1, cfg["border"]))),
            textposition="middle center",
            insidetextfont=dict(size=cfg["font"], family=theme.FONT_STACK, color=tcols),
            marker=dict(colors=colors, line=dict(width=cfg["border"],
                                                 color=theme.SURFACES[surface_name]["bg"])),
            pathbar=dict(visible=True, thickness=22)))
    else:
        leaves = sorted([n for n in nodes if n["depth"] == max_depth], key=lambda n: n["value"])
        fig = go.Figure(go.Bar(
            x=[n["value"] for n in leaves],
            y=[theme.humanize(n["label"], cfg["humanize"]) for n in leaves], orientation="h",
            marker=dict(color=[n["fill"] for n in leaves],
                        line=dict(width=1, color=theme.SURFACES[surface_name]["bg"])),
            text=[f"{n['value']:.3g}" for n in leaves], textposition="outside", cliponaxis=False))
        fig.update_xaxes(title="Frequency")
        theme.apply_theme(fig, surface_name, cfg["font"], title,
                          max(cfg["height"], 24 * len(leaves) + 80), legend=False, cartesian=True)

    if view != "Ranked bars":
        theme.apply_theme(fig, surface_name, cfg["font"], title, cfg["height"],
                          legend=False, uniform_min=cfg["min_font"],
                          margins=dict(l=6, r=6, t=52, b=6))

    leaf_nodes = [n for n in nodes if n["depth"] == max_depth]
    table = pd.DataFrame([{"Key": int(n["key"] or 0), "Concept": n["label"],
                           "Category": theme.PILLAR_DISPLAY.get(n["category"], n["category"]),
                           "Value": n["value"],
                           "Share %": round(100 * n["value"] / max(1e-9, root_value), 3),
                           "Fill": n["fill"]} for n in leaf_nodes])
    # Namespace the registry entry as well as the widgets.  The hierarchy can
    # be rendered more than once on one Streamlit page (e.g. Visualization + MED).
    registry_key = f"{key_prefix}_domain_hierarchy"
    rec = exportkit.register(TAB, registry_key, f"{title} · {view}", fig=fig, table=table,
                             meta={"view": view, "decisions": {k: decisions.count(k)
                                                               for k in ("full", "short", "acronym", "key", "hidden")},
                                   "config": cfg})
    m = st.columns(4)
    m[0].metric("Concepts", len(leaf_nodes))
    m[1].metric("Full labels", decisions.count("full"))
    m[2].metric("Short / acronym", decisions.count("short") + decisions.count("acronym"))
    m[3].metric("Key → legend", decisions.count("key"))
    exportkit.show(fig)
    # Export buttons need their own namespace too; export_bar's default key
    # would otherwise collide when multiple hierarchy panels are rendered.
    exportkit.export_bar(rec, prefix=f"dvx_{key_prefix}_{TAB}_{registry_key}")
    exportkit.legend_grid([{"key": n["key"], "name": theme.humanize(n["label"], cfg["humanize"]),
                            "meta": f"{theme.PILLAR_DISPLAY.get(n['category'], n['category'])} · {n['value']:.3g}",
                            "fill": n["fill"], "text_color": n["text_color"],
                            "accent": pal.get(n["category"], "#64748B")} for n in leaf_nodes],
                          columns=int(legend_cols))
