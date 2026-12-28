#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
med_sunburst_readable.py
========================
Readability-engineered provenance sunburst for DECLARMIMA · Multimodal
Enrichment Delta (MED).  Drop-in replacement for the "Sunburst (hierarchical)"
branch of `_med_render_concept_chart` — built for N = 30…120 concepts, where
Plotly's default behaviour shrinks 36 snake_case labels into unreadable slivers.

What actually fixes the letters
-------------------------------
1. GEOMETRY-AWARE LABEL FITTING.  Every sector's arc length and ring thickness
   are computed in pixels; the display string is chosen (full → truncated →
   acronym → legend key → hidden) so the rendered font never falls below the
   chosen minimum.  Plotly shrinks text to fit a sector; we shorten the *string*
   instead, so the font stays at full size.
2. layout.uniformtext(minsize=…, mode="hide") — a hard floor: nothing is ever
   drawn smaller than the minimum readable size.
3. CONTRAST-LOCKED COLOUR.  Each fill is pushed in lightness until its label
   reaches WCAG 4.5:1 against ink or white.  No more white-on-light-orange.
4. leaf.opacity = 1.0 (Plotly's 0.7 default washes out both fill and text).
5. EIGHT SUBJECT HUES + A PILLAR RING.  36 leaves in one class are grouped into
   laser / thermal / melt-pool / defect / config / microstructure / alloy /
   uncertainty families, each with a luminance ramp, so neighbours separate by
   hue AND lightness AND a class glyph — never by colour alone.
6. NUMBERED KEYS + ALWAYS-VISIBLE LEGEND.  Sectors too small for any text carry
   a 1–2 digit key that maps to a searchable, full-name legend.
7. EQUAL-ANGLE MODE, drill-down focus, ring count, hole size, orientation,
   rotation and four view modes (sunburst / icicle / treemap / ranked bars).

Run standalone:   streamlit run med_sunburst_readable.py
Embed:            from med_sunburst_readable import render_readable_provenance_sunburst
"""
from __future__ import annotations

import colorsys
import hashlib
import io
import json
import math
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ============================================================================
# PALETTE — derived from the subject: beam, heat, molten flow, defects, models,
# grains, alloys, uncertainty.  Eight full-chroma hues + neutral fallback.
# ============================================================================
FONT_STACK = "Inter, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

CLASS_ORDER = ["Text only", "Validated by text + image", "Image enrichment delta"]
CLASS_COLOR = {
    "Text only": "#475569",                    # cool slate — literature
    "Validated by text + image": "#0F766E",    # deep teal — corroborated
    "Image enrichment delta": "#C2410C",       # burnt laser orange — new pixels
}
CLASS_GLYPH = {
    "Text only": "○",
    "Validated by text + image": "◉",
    "Image enrichment delta": "▲",
}
CLASS_PATTERN = {"Text only": "", "Validated by text + image": "/", "Image enrichment delta": "x"}

PILLAR_ORDER = [
    "Laser_Beam_Geometry",
    "Thermophysical_Properties",
    "Melt_Pool_Dynamics",
    "Defect_Formation",
    "Configurations",
    "Materials_Microstructure",
    "Multicomponent_Alloy_Systems",
    "Uncertainty_Minimization",
    "Characterization",
    "Unmapped / general",
]
PILLAR_DISPLAY = {
    "Laser_Beam_Geometry": "Laser beam geometry",
    "Thermophysical_Properties": "Thermophysical properties",
    "Melt_Pool_Dynamics": "Melt pool dynamics",
    "Defect_Formation": "Defect formation",
    "Configurations": "Configurations A–F",
    "Materials_Microstructure": "Microstructure",
    "Multicomponent_Alloy_Systems": "Alloy systems",
    "Uncertainty_Minimization": "Uncertainty",
    "Characterization": "Characterization & data",
    "Unmapped / general": "Unmapped / general",
}
PALETTES: Dict[str, Dict[str, str]] = {
    "Laser spectrum": {
        "Laser_Beam_Geometry": "#2563EB",       # electric blue — the beam
        "Thermophysical_Properties": "#F59E0B", # amber — heat
        "Melt_Pool_Dynamics": "#10B981",        # emerald — molten flow
        "Defect_Formation": "#E11D48",          # true red — defects
        "Configurations": "#8B5CF6",            # violet — models
        "Materials_Microstructure": "#DB2777",  # hot magenta — grains
        "Multicomponent_Alloy_Systems": "#06B6D4",  # cyan — alloys
        "Uncertainty_Minimization": "#84CC16",  # acid lime — UQ
        "Characterization": "#0EA5E9",
        "Unmapped / general": "#64748B",
    },
    "Okabe–Ito (CVD safe)": {
        "Laser_Beam_Geometry": "#0072B2",
        "Thermophysical_Properties": "#E69F00",
        "Melt_Pool_Dynamics": "#009E73",
        "Defect_Formation": "#D55E00",
        "Configurations": "#CC79A7",
        "Materials_Microstructure": "#56B4E9",
        "Multicomponent_Alloy_Systems": "#F0E442",
        "Uncertainty_Minimization": "#767171",
        "Characterization": "#332288",
        "Unmapped / general": "#666666",
    },
    "Ember → Ice": {
        "Laser_Beam_Geometry": "#1D4ED8",
        "Thermophysical_Properties": "#F97316",
        "Melt_Pool_Dynamics": "#14B8A6",
        "Defect_Formation": "#DC2626",
        "Configurations": "#A21CAF",
        "Materials_Microstructure": "#DB2777",
        "Multicomponent_Alloy_Systems": "#0EA5E9",
        "Uncertainty_Minimization": "#84CC16",
        "Characterization": "#0891B2",
        "Unmapped / general": "#64748B",
    },
}
SEQUENTIAL = ["Viridis", "Cividis", "Plasma", "Magma", "Turbo"]

SURFACES = {
    "Paper": {"bg": "#FFFFFF", "fg": "#0B1220", "muted": "#475569",
              "panel": "#F8FAFC", "line": "#CBD5E1", "track": "#E2E8F0"},
    "Ink": {"bg": "#0B1220", "fg": "#F1F5F9", "muted": "#94A3B8",
            "panel": "#111C31", "line": "#243349", "track": "#1E293B"},
}
INK = "#0B1220"
ROOT_COLOR = {"Paper": "#0F172A", "Ink": "#1D4ED8"}

# ============================================================================
# COLOUR SCIENCE — every label is guaranteed a readable pairing
# ============================================================================
def _hex_rgb(h: str) -> Tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore


def _rgb_hex(rgb) -> str:
    return "#" + "".join(f"{max(0, min(255, int(round(c * 255)))):02X}" for c in rgb)


def _lum(rgb) -> float:
    def f(c):
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (f(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(a, b) -> float:
    la, lb = _lum(a), _lum(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def readable_pair(bg_hex: str, target: float = 4.5, force: Optional[str] = None) -> Tuple[str, str]:
    """Return (fill, text) with contrast >= target, lightening/darkening the fill."""
    bg = _hex_rgb(bg_hex)
    ink, white = _hex_rgb(INK), (1.0, 1.0, 1.0)
    if force == "white":
        text = white
    elif force == "ink":
        text = ink
    else:
        text = ink if _contrast(bg, ink) >= _contrast(bg, white) else white
    if _contrast(bg, text) >= target:
        return _rgb_hex(bg), _rgb_hex(text)
    h, l, s = colorsys.rgb_to_hls(*bg)
    for _ in range(48):
        l = min(1.0, l + 0.018) if text == ink else max(0.0, l - 0.018)
        cand = colorsys.hls_to_rgb(h, l, s)
        if _contrast(cand, text) >= target:
            return _rgb_hex(cand), _rgb_hex(text)
        if l in (0.0, 1.0):
            break
    return _rgb_hex(cand), _rgb_hex(text)


def _tint(base_hex: str, position: float, seed: int = 0) -> str:
    """Luminance ramp across siblings so 36 same-family leaves stay separable."""
    h, l, s = colorsys.rgb_to_hls(*_hex_rgb(base_hex))
    jitter = ((seed * 37) % 11 - 5) / 220.0
    l = float(np.clip(0.50 + 0.36 * position + jitter, 0.30, 0.93))
    s = float(np.clip(s * (0.80 + 0.20 * (1.0 - position)), 0.42, 0.98))
    return _rgb_hex(colorsys.hls_to_rgb(h, l, s))


def _seq_color(name: str, t: float) -> str:
    try:
        import matplotlib
        return _rgb_hex(matplotlib.colormaps.get_cmap(name)(float(np.clip(t, 0, 1)))[:3])
    except Exception:
        return _tint("#2563EB", float(np.clip(t, 0, 1)))


# ============================================================================
# PILLAR INFERENCE (used when the host app does not supply its own mapping)
# ============================================================================
_PILLAR_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("Characterization", ("sem", "epma", "tem", "xrd", "ebsd", "synchrotron", "tomograph",
                          "micrograph", "spectra", "edx", "diffraction", "database")),
    ("Uncertainty_Minimization", ("uncertaint", "sensitiv", "robust", "reproduc", "bayes",
                                  "surrogate", "confidence", "validat", "diagnostic",
                                  "error", "scale_hierarchy", "calibration")),
    ("Defect_Formation", ("spatter", "porosit", "pore", "crack", "defect", "void", "balling",
                          "lack_of_fusion", "delaminat", "residual", "von_mises", "stress",
                          "distortion", "warpage", "powder_bed", "packing", "denudation")),
    ("Laser_Beam_Geometry", ("laser", "beam", "gaussian", "flat_top", "flat-top", "bessel",
                             "ring", "fresnel", "beer_lambert", "ray_trac", "irradiance",
                             "optics", "spot", "absorption", "refraction", "opacity",
                             "wavelength", "reflect")),
    ("Melt_Pool_Dynamics", ("melt", "marangoni", "convect", "keyhole", "conduction_mode",
                            "recoil", "vapor", "vapour", "liquid", "pool", "fluid",
                            "growth_velocity", "thermal_gradient", "flow")),
    ("Materials_Microstructure", ("grain", "dendrit", "texture", "recrystall", "precipitat",
                                  "solidification", "microstructure", "phase_transformation",
                                  "phase transformation", "interface")),
    ("Multicomponent_Alloy_Systems", ("alloy", "hea", "entropy", "partition", "solid_solution",
                                      "composition", "intermetallic", "solute", "element")),
    ("Thermophysical_Properties", ("thermal", "thermodynamic", "conductivity", "heat", "gibbs",
                                   "interfacial", "enthalpy", "latent", "temperature",
                                   "diffusiv", "specific_heat", "density")),
    ("Configurations", ("config", "model", "simulat", "phase_field", "finite_element",
                        "digital_twin", "inputs_node", "inputs", "virtual_physical",
                        "machine_learning", "physics_informed", "node", "regimes",
                        "depth_to_width")),
]


def infer_pillar(name: str) -> str:
    low = str(name or "").lower().replace(" ", "_")
    for pillar, keys in _PILLAR_RULES:
        if any(k in low for k in keys):
            return pillar
    return "Unmapped / general"


# ============================================================================
# LABEL GEOMETRY — the core readability engine
# ============================================================================
CHAR_W = 0.56          # mean glyph width in em for the UI sans stack
LONG_SAFETY = 0.86     # usable fraction along the text direction
CROSS_SAFETY = 0.80    # usable fraction across the text direction


def display_name(raw: str, humanize: bool) -> str:
    txt = str(raw or "").strip()
    if humanize:
        txt = re.sub(r"[_]+", " ", txt)
        txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def acronym(raw: str) -> str:
    words = [w for w in re.split(r"[\s_\-/]+", str(raw or "")) if w]
    if len(words) > 1:
        return "".join(w[0] for w in words).upper()[:6]
    return (words[0][:4].upper() if words else "?")


def fitted_size(text: str, avail_long: float, avail_cross: float, base: int) -> float:
    n = max(1, len(text))
    return min(float(base),
               (avail_long * LONG_SAFETY) / (CHAR_W * n),
               (avail_cross * CROSS_SAFETY) / 1.15)


def sector_box(depth: int, span_frac: float, hole: float, rings: int,
               radius_px: float) -> Tuple[float, float]:
    """Return (arc_px, thickness_px) for a sector at `depth` (root = 0)."""
    if depth <= 0:
        d = max(0.10, hole) * radius_px
        return 1.62 * d, 1.10 * d
    t = (1.0 - hole) / max(1, rings)
    r_mid = hole + (depth - 0.5) * t
    arc = span_frac * 2.0 * math.pi * r_mid * radius_px
    return arc, t * radius_px


def choose_label(full: str, raw: str, key: int, arc: float, thick: float,
                 orientation: str, base: int, min_font: int, mode: str) -> Tuple[str, str]:
    """Return (display_string, decision).  `decision` feeds the readability report."""
    if mode == "None (legend only)":
        return "", "hidden"

    def boxes(orient: str) -> Tuple[float, float]:
        return (thick, arc) if orient == "radial" else (arc, thick)

    orients = ["horizontal", "radial"] if orientation == "auto" else [orientation]
    best = ("", "hidden", -1.0)
    for orient in orients:
        long_px, cross_px = boxes(orient)
        if mode == "Keys only":
            cand = [(str(key), "key")]
        elif mode == "Acronyms":
            cand = [(acronym(raw), "acronym")]
        elif mode == "Full names":
            cand = [(full, "full")]
        elif mode == "Short":
            cap = int((long_px * LONG_SAFETY) / (CHAR_W * base))
            cand = [(full[:max(3, cap - 1)] + "…" if cap < len(full) else full, "short")]
        else:  # Auto fit
            cap = int((long_px * LONG_SAFETY) / (CHAR_W * base))
            cand = [(full, "full")]
            if cap >= 5:
                cand.append((full[:cap - 1].rstrip() + "…", "short"))
            ac = acronym(raw)
            if len(ac) >= 2:
                cand.append((ac, "acronym"))
            cand.append((str(key), "key"))
        for text, kind in cand:
            if not text:
                continue
            size = fitted_size(text, long_px, cross_px, base)
            if size >= min_font:
                if size > best[2]:
                    best = (text, kind, size)
                break
    return best[0], best[1]


# ============================================================================
# TREE CONSTRUCTION
# ============================================================================
def _clean_concepts(concepts: List[Dict[str, Any]],
                    pillar_of: Optional[Callable[[str], str]]) -> List[Dict[str, Any]]:
    out, seen = [], set()
    for c in concepts or []:
        if not isinstance(c, dict):
            continue
        name = str(c.get("name", "")).strip()
        if not name:
            continue
        norm = name.lower()
        if norm in seen:
            continue
        seen.add(norm)
        cls = c.get("classification", "Image enrichment delta")
        if cls not in CLASS_ORDER:
            cls = "Image enrichment delta"
        try:
            conf = float(c.get("confidence", 0.6))
        except (TypeError, ValueError):
            conf = 0.6
        pillar = None
        if pillar_of is not None:
            try:
                pillar = str(pillar_of(name))
            except Exception:
                pillar = None
        if not pillar or pillar not in PILLAR_ORDER:
            mapped = infer_pillar(name)
            pillar = mapped
        out.append({"name": name, "cls": cls, "conf": float(np.clip(conf, 0.02, 1.0)),
                    "pillar": pillar,
                    "source": str(c.get("source", "")), "evidence": str(c.get("evidence", ""))})
    return out


def build_nodes(concepts: List[Dict[str, Any]], *, group_pillar: bool, equal: bool,
                sort_mode: str, focus: str, palette: Dict[str, str], color_mode: str,
                seq_name: str, surface: str, seed: int) -> Tuple[List[Dict[str, Any]], int, int]:
    root_id = "root" if focus == "All classes" else f"cls::{focus}"
    nodes: List[Dict[str, Any]] = []
    root = {"id": root_id, "parent": "", "label": ("All concepts" if focus == "All classes" else focus),
            "depth": 0, "kind": "root", "cls": focus if focus != "All classes" else "",
            "pillar": "", "conf": 0.0, "key": "", "value": 0.0, "raw": "All concepts"}
    nodes.append(root)

    classes = [focus] if focus != "All classes" else [c for c in CLASS_ORDER
                                                      if any(x["cls"] == c for x in concepts)]
    key = 0
    for cls in classes:
        cls_items = [c for c in concepts if c["cls"] == cls]
        if not cls_items:
            continue
        cid = f"cls::{cls}"
        cnode = {"id": cid, "parent": root_id, "label": cls, "depth": 1, "kind": "class",
                 "cls": cls, "pillar": "", "conf": float(np.mean([c["conf"] for c in cls_items])),
                 "key": "", "value": 0.0, "raw": cls}
        if focus != "All classes":
            cnode["depth"] = 0  # focused class becomes the root
            nodes[0] = cnode
            cls_node_ref = cnode
        else:
            nodes.append(cnode)
            cls_node_ref = cnode

        pillars = [p for p in PILLAR_ORDER if any(c["pillar"] == p for c in cls_items)]
        for pillar in pillars:
            items = [c for c in cls_items if c["pillar"] == pillar]
            if sort_mode == "Confidence ↓":
                items.sort(key=lambda c: (-c["conf"], c["name"].lower()))
            elif sort_mode == "Name A→Z":
                items.sort(key=lambda c: c["name"].lower())
            else:
                items.sort(key=lambda c: (-c["conf"], c["name"].lower()))
            if group_pillar:
                pid = f"pil::{cls}::{pillar}"
                pnode = {"id": pid, "parent": cls_node_ref["id"], "label": PILLAR_DISPLAY[pillar],
                         "depth": cls_node_ref["depth"] + 1, "kind": "pillar", "cls": cls,
                         "pillar": pillar, "conf": float(np.mean([c["conf"] for c in items])),
                         "key": "", "value": 0.0, "raw": PILLAR_DISPLAY[pillar]}
                nodes.append(pnode)
                parent_ref = pnode
            else:
                parent_ref = cls_node_ref
            m = len(items)
            for j, item in enumerate(items):
                key += 1
                pos = (j / max(1, m - 1)) if m > 1 else 0.45
                if color_mode == "Pillar hues":
                    base = palette.get(item["pillar"], "#64748B")
                    fill = _tint(base, pos, seed + key)
                elif color_mode == "Class hues":
                    fill = _tint(CLASS_COLOR[cls], pos, seed + key)
                else:
                    fill = _seq_color(seq_name, item["conf"])
                fill, tcol = readable_pair(fill)
                leaf = {"id": f"leaf::{key}", "parent": parent_ref["id"], "label": item["name"],
                        "depth": parent_ref["depth"] + 1, "kind": "leaf", "cls": cls,
                        "pillar": item["pillar"], "conf": item["conf"], "key": str(key),
                        "value": 1.0 if equal else max(0.06, item["conf"]),
                        "fill": fill, "text_color": tcol, "raw": item["name"],
                        "source": item["source"], "evidence": item["evidence"]}
                nodes.append(leaf)
                parent_ref["value"] += leaf["value"]
            if group_pillar:
                cls_node_ref["value"] += parent_ref["value"]
        if focus != "All classes":
            nodes[0]["value"] = cls_node_ref["value"]

    if focus == "All classes":
        root["value"] = sum(n["value"] for n in nodes if n["kind"] == "class")
        root["conf"] = float(np.mean([c["conf"] for c in concepts])) if concepts else 0.0

    # colour the structural rings
    for n in nodes:
        if n["kind"] == "root":
            n["fill"], n["text_color"] = readable_pair(ROOT_COLOR[surface], force="white")
        elif n["kind"] == "class":
            n["fill"], n["text_color"] = readable_pair(CLASS_COLOR[n["cls"]], force="white")
        elif n["kind"] == "pillar":
            base = palette.get(n["pillar"], "#64748B")
            h, l, s = colorsys.rgb_to_hls(*_hex_rgb(base))
            deep = _rgb_hex(colorsys.hls_to_rgb(h, max(0.20, l * 0.55), min(1.0, s * 1.05)))
            n["fill"], n["text_color"] = readable_pair(deep, force="white")
    max_depth = max(n["depth"] for n in nodes)
    return nodes, max_depth, key


# ============================================================================
# FIGURES
# ============================================================================
def _hover() -> str:
    return ("<b>%{customdata[5]}</b><br>Class: %{customdata[0]}<br>"
            "Pillar: %{customdata[1]}<br>Confidence: %{customdata[2]:.2f}<br>"
            "Share: %{customdata[3]:.1f}%<br>Legend key: %{customdata[4]}<extra></extra>")


def _arrays(nodes, root_value):
    ids = [n["id"] for n in nodes]
    labels = [n["label"] for n in nodes]
    parents = [n["parent"] for n in nodes]
    values = [float(n["value"]) for n in nodes]
    colors = [n["fill"] for n in nodes]
    tcolors = [n["text_color"] for n in nodes]
    custom = [[n["cls"] or "All classes", PILLAR_DISPLAY.get(n["pillar"], "—"),
               float(n["conf"]), 100.0 * float(n["value"]) / max(1e-9, root_value),
               n["key"] or "—", n["label"]] for n in nodes]
    return ids, labels, parents, values, colors, tcolors, custom


def make_sunburst(nodes, max_depth, cfg) -> go.Figure:
    surf = SURFACES[cfg["surface"]]
    radius_px = 0.5 * cfg["height"] - 10.0
    rings = max(1, min(cfg["rings"], max_depth))
    root_value = nodes[0]["value"]
    texts, decisions = [], []
    for n in nodes:
        if n["depth"] > rings:
            texts.append("")
            decisions.append("hidden")
            continue
        span = float(n["value"]) / max(1e-9, root_value)
        arc, thick = sector_box(n["depth"], span, cfg["hole"], rings, radius_px)
        full = display_name(n["label"], cfg["humanize"])
        if n["kind"] == "root":
            full = f"{full}<br>N = {cfg['n']}"
        label, decision = choose_label(full, n["raw"], int(n["key"] or 0), arc, thick,
                                       cfg["orientation"], cfg["font"], cfg["min_font"],
                                       cfg["label_mode"])
        if label and cfg["show_values"] and n["kind"] == "leaf" and decision in ("full", "short"):
            label = f"{label}<br>{n['conf']:.2f}"
        texts.append(label)
        decisions.append(decision)

    ids, labels, parents, values, colors, tcolors, custom = _arrays(nodes, root_value)
    fig = go.Figure(go.Sunburst(
        ids=ids, labels=labels, parents=parents, values=values, branchvalues="total",
        text=texts, texttemplate="%{text}", customdata=custom, hovertemplate=_hover(),
        sort=False, rotation=cfg["rotation"], maxdepth=rings, level=nodes[0]["id"],
        insidetextorientation=cfg["orientation"],
        insidetextfont=dict(size=cfg["font"], family=FONT_STACK, color=tcolors),
        textfont=dict(size=cfg["font"], family=FONT_STACK, color=tcolors),
        leaf=dict(opacity=cfg["leaf_opacity"]),
        marker=dict(colors=colors, line=dict(width=cfg["border"], color=surf["bg"])),
    ))
    fig.update_layout(
        height=cfg["height"], margin=dict(l=6, r=6, t=6, b=6),
        paper_bgcolor=surf["bg"], plot_bgcolor=surf["bg"],
        font=dict(family=FONT_STACK, size=cfg["font"], color=surf["fg"]),
        uniformtext=dict(minsize=cfg["min_font"], mode="hide"),
        transition=dict(duration=280, easing="cubic-in-out"),
    )
    return fig, decisions


def make_icicle(nodes, max_depth, cfg) -> go.Figure:
    surf = SURFACES[cfg["surface"]]
    root_value = nodes[0]["value"]
    ids, labels, parents, values, colors, tcolors, custom = _arrays(nodes, root_value)
    texts = [display_name(n["label"], cfg["humanize"]) if n["depth"] <= cfg["rings"] else ""
             for n in nodes]
    fig = go.Figure(go.Icicle(
        ids=ids, labels=labels, parents=parents, values=values, branchvalues="total",
        text=texts, texttemplate="%{text}", customdata=custom, hovertemplate=_hover(),
        sort=False, maxdepth=max(1, min(cfg["rings"], max_depth)), level=nodes[0]["id"],
        tiling=dict(orientation="h", pad=int(cfg["border"])),
        insidetextorientation="horizontal",
        insidetextfont=dict(size=cfg["font"], family=FONT_STACK, color=tcolors),
        textfont=dict(size=cfg["font"], family=FONT_STACK, color=tcolors),
        marker=dict(colors=colors, line=dict(width=cfg["border"], color=surf["bg"])),
        pathbar=dict(visible=True, thickness=22, textfont=dict(size=cfg["font"])),
        leaf=dict(opacity=cfg["leaf_opacity"]),
    ))
    fig.update_layout(height=cfg["height"], margin=dict(l=6, r=6, t=6, b=6),
                      paper_bgcolor=surf["bg"], plot_bgcolor=surf["bg"],
                      font=dict(family=FONT_STACK, size=cfg["font"], color=surf["fg"]),
                      uniformtext=dict(minsize=cfg["min_font"], mode="hide"))
    return fig, ["full"] * len(nodes)


def make_treemap(nodes, max_depth, cfg) -> go.Figure:
    surf = SURFACES[cfg["surface"]]
    root_value = nodes[0]["value"]
    ids, labels, parents, values, colors, tcolors, custom = _arrays(nodes, root_value)
    texts = [display_name(n["label"], cfg["humanize"]) for n in nodes]
    fig = go.Figure(go.Treemap(
        ids=ids, labels=labels, parents=parents, values=values, branchvalues="total",
        text=texts, texttemplate="%{text}", customdata=custom, hovertemplate=_hover(),
        sort=False, maxdepth=max(1, min(cfg["rings"], max_depth)), level=nodes[0]["id"],
        tiling=dict(pad=int(max(1, cfg["border"]))),
        textposition="middle center",
        insidetextfont=dict(size=cfg["font"], family=FONT_STACK, color=tcolors),
        textfont=dict(size=cfg["font"], family=FONT_STACK, color=tcolors),
        marker=dict(colors=colors, line=dict(width=cfg["border"], color=surf["bg"])),
        pathbar=dict(visible=True, thickness=22),
    ))
    fig.update_layout(height=cfg["height"], margin=dict(l=6, r=6, t=6, b=6),
                      paper_bgcolor=surf["bg"], plot_bgcolor=surf["bg"],
                      font=dict(family=FONT_STACK, size=cfg["font"], color=surf["fg"]),
                      uniformtext=dict(minsize=cfg["min_font"], mode="hide"))
    return fig, ["full"] * len(nodes)


def make_bars(nodes, cfg) -> go.Figure:
    surf = SURFACES[cfg["surface"]]
    leaves = [n for n in nodes if n["kind"] == "leaf"]
    leaves.sort(key=lambda n: n["conf"])
    names = [display_name(n["label"], cfg["humanize"]) for n in leaves]
    fig = go.Figure(go.Bar(
        x=[n["conf"] for n in leaves], y=names, orientation="h",
        marker=dict(color=[n["fill"] for n in leaves],
                    line=dict(width=1.0, color=surf["bg"]),
                    pattern=dict(shape=[CLASS_PATTERN[n["cls"]] for n in leaves],
                                 fillmode="overlay", size=7, solidity=0.18,
                                 fgcolor=surf["fg"], bgcolor=[n["fill"] for n in leaves])),
        text=[f"{n['key']} · {n['conf']:.2f}" for n in leaves], textposition="outside",
        cliponaxis=False, textfont=dict(size=cfg["font"], color=surf["fg"]),
        customdata=[[n["cls"], PILLAR_DISPLAY.get(n["pillar"], "—"), n["conf"],
                     100.0 * n["conf"] / max(1e-9, sum(x["conf"] for x in leaves)),
                     n["key"], n["label"]] for n in leaves],
        hovertemplate=_hover(),
    ))
    fig.update_layout(
        height=max(430, 26 * len(leaves) + 90), margin=dict(l=10, r=70, t=10, b=44),
        paper_bgcolor=surf["bg"], plot_bgcolor=surf["bg"],
        font=dict(family=FONT_STACK, size=cfg["font"], color=surf["fg"]),
        xaxis=dict(title="VLM / evidence confidence", range=[0, 1.12], gridcolor=surf["line"],
                   zeroline=False, tickfont=dict(size=cfg["font"])),
        yaxis=dict(tickfont=dict(size=cfg["font"]), automargin=True),
        bargap=0.28, showlegend=False,
    )
    return fig, ["full"] * len(leaves)


# ============================================================================
# CONTROL CONSOLE — permanently visible, every control applied live
# ============================================================================
DEFAULTS = {
    "rsb_view": "Sunburst",
    "rsb_focus": "All classes",
    "rsb_label_mode": "Auto fit",
    "rsb_orientation": "radial",
    "rsb_font": 13,
    "rsb_min_font": 10,
    "rsb_height": 780,
    "rsb_hole": 0.30,
    "rsb_sizing": "Confidence",
    "rsb_color_mode": "Pillar hues",
    "rsb_palette": "Laser spectrum",
    "rsb_seq": "Cividis",
    "rsb_surface": "Paper",
    "rsb_group": True,
    "rsb_rings": 3,
    "rsb_rotation": 0,
    "rsb_border": 1.5,
    "rsb_leaf_opacity": 1.0,
    "rsb_contrast": True,
    "rsb_humanize": True,
    "rsb_values": False,
    "rsb_sort": "Confidence ↓",
    "rsb_legend_cols": 3,
    "rsb_search": "",
}


def _seed_defaults():
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
    st.session_state.setdefault("rsb_seed", 3)


def _reset():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
    st.session_state["rsb_export_sig"] = None


def _retint():
    st.session_state["rsb_seed"] = int(st.session_state.get("rsb_seed", 3)) + 7
    st.session_state["rsb_export_sig"] = None


def _sanitize_multiselect(key: str, options: List[str]):
    cur = st.session_state.get(key, options)
    cur = [c for c in cur if c in options] if isinstance(cur, list) else options
    st.session_state[key] = cur or options


def _inject_css(surface: Dict[str, str]):
    st.markdown(f"""
<style>
.rsb-legend {{ max-height: 340px; overflow-y: auto; padding-right: 6px;
  scrollbar-width: thin; scrollbar-color: #2563EB {surface['track']}; }}
.rsb-legend::-webkit-scrollbar {{ width: 10px; }}
.rsb-legend::-webkit-scrollbar-track {{ background: {surface['track']}; border-radius: 9px; }}
.rsb-legend::-webkit-scrollbar-thumb {{ background: linear-gradient(180deg,#2563EB,#06B6D4);
  border-radius: 9px; border: 2px solid {surface['track']}; }}
.rsb-legend::-webkit-scrollbar-thumb:hover {{ background: linear-gradient(180deg,#1D4ED8,#0EA5E9); }}
.rsb-grid {{ display: grid; gap: 8px; }}
.rsb-item {{ display: flex; align-items: center; gap: 9px; padding: 7px 10px;
  background: {surface['panel']}; border: 1px solid {surface['line']}; border-radius: 10px;
  transition: transform .14s ease, border-color .14s ease, box-shadow .14s ease; }}
.rsb-item:hover {{ transform: translateY(-2px); border-color: #2563EB;
  box-shadow: 0 8px 22px rgba(37,99,235,.18); }}
.rsb-key {{ flex: 0 0 auto; min-width: 26px; height: 26px; border-radius: 7px;
  display: inline-flex; align-items: center; justify-content: center;
  font: 700 12px/1 {FONT_STACK}; letter-spacing: .02em; }}
.rsb-name {{ font: 600 13px/1.25 {FONT_STACK}; color: {surface['fg']};
  overflow-wrap: anywhere; flex: 1 1 auto; }}
.rsb-meta {{ font: 500 11px/1.2 {FONT_STACK}; color: {surface['muted']}; white-space: nowrap; }}
.rsb-chip {{ display:inline-flex; align-items:center; gap:6px; padding:3px 9px; border-radius:999px;
  font: 600 11px/1.6 {FONT_STACK}; border:1px solid {surface['line']}; color:{surface['fg']};
  background:{surface['panel']}; }}
.rsb-console-title {{ font: 800 11px/1 {FONT_STACK}; letter-spacing: .16em;
  text-transform: uppercase; color: #2563EB; margin-bottom: 2px; }}
</style>""", unsafe_allow_html=True)


# ============================================================================
# EXPORT
# ============================================================================
@st.cache_data(show_spinner=False)
def _render_image(fig_json: str, fmt: str, scale: float) -> bytes:
    fig = go.Figure(json.loads(fig_json))
    return fig.to_image(format=fmt, scale=scale, engine="kaleido")


def _signature(fig: go.Figure) -> str:
    return hashlib.md5(fig.to_json().encode("utf-8")).hexdigest()[:12]


# ============================================================================
# MAIN COMPONENT
# ============================================================================
def render_readable_provenance_sunburst(
    concepts: List[Dict[str, Any]],
    prefs: Optional[Dict[str, Any]] = None,
    pillar_of: Optional[Callable[[str], str]] = None,
) -> None:
    """Readable provenance hierarchy for the MED tab.

    concepts : list of {"name", "classification", "confidence", "source", "evidence"}
    prefs    : optional MED style dict (font_size / size_scale seed the console)
    pillar_of: optional callable name -> pillar key (pass the app's own taxonomy)
    """
    _seed_defaults()
    if prefs:
        st.session_state.setdefault("rsb_font", int(prefs.get("font_size", 13)))
    data = _clean_concepts(concepts, pillar_of)
    if not data:
        st.info("No concepts available for the provenance hierarchy yet.")
        return

    present_classes = [c for c in CLASS_ORDER if any(x["cls"] == c for x in data)]
    _sanitize_multiselect("rsb_classes", present_classes)
    focus_options = ["All classes"] + present_classes
    if st.session_state.get("rsb_focus") not in focus_options:
        st.session_state["rsb_focus"] = "All classes"

    # ---------------- console ----------------
    with st.container(border=True):
        st.markdown("<div class='rsb-console-title'>Readability console · live</div>",
                    unsafe_allow_html=True)
        a1, a2, a3, a4 = st.columns([1.1, 1.1, 1.1, 1.1])
        view = a1.selectbox("View", ["Sunburst", "Icicle", "Treemap", "Ranked bars"], key="rsb_view")
        focus = a2.selectbox("Focus (drill down)", focus_options, key="rsb_focus")
        label_mode = a3.selectbox("Labels", ["Auto fit", "Full names", "Short", "Acronyms",
                                             "Keys only", "None (legend only)"], key="rsb_label_mode")
        orientation = a4.selectbox("Text orientation", ["radial", "horizontal", "tangential", "auto"],
                                   key="rsb_orientation")

        b1, b2, b3, b4 = st.columns(4)
        font = b1.slider("Label size (px)", 8, 26, key="rsb_font")
        min_font = b2.slider("Minimum readable (px)", 7, 16, key="rsb_min_font")
        height = b3.slider("Chart height (px)", 420, 1100, step=20, key="rsb_height")
        hole = b4.slider("Centre hole", 0.12, 0.60, step=0.02, key="rsb_hole")

        c1, c2, c3, c4 = st.columns(4)
        sizing = c1.radio("Sector sizing", ["Confidence", "Equal angles"], key="rsb_sizing",
                          horizontal=True)
        color_mode = c2.selectbox("Colour encodes", ["Pillar hues", "Class hues", "Confidence ramp"],
                                  key="rsb_color_mode")
        pal_name = c3.selectbox("Palette", list(PALETTES.keys()), key="rsb_palette")
        surface_name = c4.selectbox("Surface", list(SURFACES.keys()), key="rsb_surface")

        d1, d2, d3, d4 = st.columns(4)
        group = d1.toggle("Pillar ring", key="rsb_group")
        rings = d2.number_input("Rings shown", 1, 3, key="rsb_rings")
        rotation = d3.slider("Rotation (°)", 0, 360, step=5, key="rsb_rotation")
        border = d4.slider("Sector border (px)", 0.0, 4.0, step=0.5, key="rsb_border")

        e1, e2, e3, e4 = st.columns(4)
        leaf_opacity = e1.slider("Leaf opacity", 0.50, 1.00, step=0.05, key="rsb_leaf_opacity")
        contrast = e2.toggle("Contrast lock (4.5:1)", key="rsb_contrast")
        humanize = e3.toggle("Humanize snake_case", key="rsb_humanize")
        show_values = e4.toggle("Values on leaves", key="rsb_values")

        f1, f2, f3, f4 = st.columns([1.1, 0.8, 1.3, 1.4])
        sort_mode = f1.selectbox("Order", ["Confidence ↓", "Name A→Z", "Pillar grouped"],
                                 key="rsb_sort")
        legend_cols = f2.slider("Legend columns", 1, 4, key="rsb_legend_cols")
        search = f3.text_input("Search concepts / pillars", key="rsb_search",
                               placeholder="e.g. keyhole, xrd, uncertainty")
        classes_sel = f4.multiselect("Classes", present_classes, key="rsb_classes")

        g1, g2, g3, g4, g5 = st.columns([1, 1, 1.2, 1, 1])
        g1.button("↺ Reset console", on_click=_reset, use_container_width=True)
        g2.button("✦ Re-tint ramp", on_click=_retint, use_container_width=True)
        seq_name = g3.selectbox("Ramp colormap", SEQUENTIAL, key="rsb_seq",
                                disabled=(color_mode != "Confidence ramp"))
        prepare = g4.button("⧉ Prepare PNG / SVG", use_container_width=True)
        g5.caption("Keys map to the legend below the chart.")

    # ---------------- filtering ----------------
    q = str(search or "").strip().lower()
    filtered = [c for c in data if c["cls"] in (classes_sel or present_classes)]
    if q:
        filtered = [c for c in filtered
                    if q in c["name"].lower()
                    or q in PILLAR_DISPLAY.get(c["pillar"], "").lower()
                    or q in c["cls"].lower()]
    if not filtered:
        st.warning("No concepts match the current search / class filter.")
        return
    if focus != "All classes":
        focused = [c for c in filtered if c["cls"] == focus]
        if not focused:
            st.info(f"“{focus}” has no concepts under the current filter — showing all classes.")
            focus = "All classes"
        else:
            filtered = focused

    surface = SURFACES[surface_name]
    _inject_css(surface)
    palette = PALETTES[pal_name]

    nodes, max_depth, n_leaves = build_nodes(
        filtered, group_pillar=bool(group), equal=(sizing == "Equal angles"),
        sort_mode=sort_mode, focus=focus, palette=palette, color_mode=color_mode,
        seq_name=seq_name, surface=surface_name, seed=int(st.session_state.get("rsb_seed", 3)),
    )
    if not contrast:
        for n in nodes:
            if n["kind"] == "leaf":
                n["text_color"] = "#FFFFFF"

    cfg = dict(view=view, font=int(font), min_font=int(min_font), height=int(height),
               hole=float(hole), orientation=orientation, label_mode=label_mode,
               rings=int(rings), rotation=int(rotation), border=float(border),
               leaf_opacity=float(leaf_opacity), humanize=bool(humanize),
               show_values=bool(show_values), surface=surface_name, n=n_leaves)

    if view == "Sunburst":
        fig, decisions = make_sunburst(nodes, max_depth, cfg)
    elif view == "Icicle":
        fig, decisions = make_icicle(nodes, max_depth, cfg)
    elif view == "Treemap":
        fig, decisions = make_treemap(nodes, max_depth, cfg)
    else:
        fig, decisions = make_bars(nodes, cfg)

    # ---------------- readability report ----------------
    leaf_nodes = [n for n in nodes if n["kind"] == "leaf"]
    leaf_dec = [d for n, d in zip([n for n in nodes if n["depth"] <= int(rings)] or nodes,
                                  decisions) if True][:len(decisions)]
    counts = {k: decisions.count(k) for k in ("full", "short", "acronym", "key", "hidden")}
    min_angle = 360.0 * min((n["value"] for n in leaf_nodes), default=0) / max(1e-9, nodes[0]["value"])
    r1, r2, r3, r4, r5 = st.columns(5)
    r1.metric("Concepts rendered", n_leaves)
    r2.metric("Full labels", counts["full"])
    r3.metric("Short / acronym", counts["short"] + counts["acronym"])
    r4.metric("Key → legend", counts["key"])
    r5.metric("Narrowest sector", f"{min_angle:.1f}°")

    st.markdown(f"#### {view} · interactive provenance hierarchy")
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "responsive": True,
            "displaylogo": False,
            "scrollZoom": True,
            "displayModeBar": True,
            "toImageButtonOptions": {
                "format": "png", "scale": 3, "filename": "med_provenance"
            },
        },
    )
    st.caption("Click any ring to drill down · double-click to return. "
               "Sectors too narrow for text carry a numbered key resolved in the legend below.")

    # ---------------- legend ----------------
    st.markdown("#### Legend · full concept names")
    chips = "".join(
        f"<span class='rsb-chip'><span style='width:9px;height:9px;border-radius:3px;"
        f"background:{CLASS_COLOR[c]};display:inline-block'></span>{CLASS_GLYPH[c]} {c}"
        f" · {sum(1 for x in leaf_nodes if x['cls'] == c)}</span>"
        for c in present_classes if any(x["cls"] == c for x in leaf_nodes)
    )
    st.markdown(f"<div style='display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px'>{chips}</div>",
                unsafe_allow_html=True)

    items = []
    for n in leaf_nodes:
        items.append(
            f"<div class='rsb-item' style='border-left:4px solid {CLASS_COLOR[n['cls']]}'>"
            f"<span class='rsb-key' style='background:{n['fill']};color:{n['text_color']}'>{n['key']}</span>"
            f"<span class='rsb-name'>{CLASS_GLYPH[n['cls']]} {display_name(n['label'], bool(humanize))}</span>"
            f"<span class='rsb-meta'>{PILLAR_DISPLAY.get(n['pillar'], '—')} · {n['conf']:.2f}</span>"
            f"</div>"
        )
    st.markdown(
        f"<div class='rsb-legend'><div class='rsb-grid' "
        f"style='grid-template-columns:repeat({int(legend_cols)},minmax(0,1fr))'>"
        + "".join(items) + "</div></div>", unsafe_allow_html=True)

    legend_df = pd.DataFrame([{
        "Key": int(n["key"]), "Concept": n["label"], "Class": n["cls"],
        "Pillar": PILLAR_DISPLAY.get(n["pillar"], "—"), "Confidence": round(n["conf"], 3),
        "Fill": n["fill"], "Source": n.get("source", ""), "Evidence": n.get("evidence", ""),
    } for n in leaf_nodes])

    # ---------------- exports ----------------
    sig = _signature(fig)
    if prepare:
        st.session_state["rsb_export_sig"] = sig
    ex1, ex2, ex3, ex4 = st.columns(4)
    ex1.download_button("⬇ Legend CSV", legend_df.to_csv(index=False).encode("utf-8"),
                        "med_provenance_legend.csv", "text/csv", use_container_width=True)

    # A self-contained HTML embeds Plotly.js and works offline. CDN mode is
    # provided for a much smaller file when internet access is available.
    html_mode = st.selectbox(
        "HTML packaging",
        ["Self-contained (offline)", "CDN-linked (smaller file)"],
        index=0,
        key="rsb_html_packaging",
        help="Self-contained embeds Plotly.js in the HTML file; CDN-linked loads it from the web."
    )
    plotly_bundle = True if html_mode == "Self-contained (offline)" else "cdn"
    html_doc = fig.to_html(
        include_plotlyjs=plotly_bundle,
        full_html=True,
        config={
            "responsive": True,
            "displaylogo": False,
            "scrollZoom": True,
            "toImageButtonOptions": {
                "format": "png", "scale": 3, "filename": "med_provenance"
            },
        },
        auto_play=False,
    )
    ex2.download_button(
        "⬇ Interactive HTML",
        html_doc.encode("utf-8"),
        "med_provenance_interactive.html",
        "text/html",
        use_container_width=True,
        help="Preserves hover, drill-down, zoom and Plotly mode-bar export."
    )
    ready = st.session_state.get("rsb_export_sig") == sig
    if ready:
        try:
            ex3.download_button("⬇ PNG · 3×", _render_image(fig.to_json(), "png", 3.0),
                                "med_provenance_3x.png", "image/png", use_container_width=True)
            ex4.download_button("⬇ SVG · vector", _render_image(fig.to_json(), "svg", 1.0),
                                "med_provenance.svg", "image/svg+xml", use_container_width=True)
        except Exception as exc:
            ex3.caption(f"Raster/vector export needs kaleido — `pip install kaleido` ({exc})")
    else:
        ex3.caption("Press **Prepare PNG / SVG** for journal-resolution files.")


# ============================================================================
# STANDALONE DEMO — 36 seeded concepts mirroring the reported N = 36 case
# ============================================================================
def _seed_concepts() -> List[Dict[str, Any]]:
    enrichment = [
        "powder_bed", "recoil_pressure", "sem_epma", "synchrotron", "tem",
        "thermodynamic_database", "time_and_length_scale_hierarchy",
        "uncertainty_in_diagnostics", "von_mises_stress_field", "xrd", "ebsd",
        "keyhole_mode", "fresnel_reflections", "conduction_mode", "beer_lambert_law",
        "scan_speed", "ray_tracing", "laser_power", "grains_and_interface",
        "depth_to_width_ratio_regimes", "virtual_physical_calibration_node",
        "laser_beam_inputs_node", "laser_based_uncertainties_central_hub",
        "material_and_powder_inputs", "non_uniform_packing_density",
        "physics_informed_machine_learning", "liquid_vapor_interface",
        "growth_velocity_and_thermal_gradient", "absorption_refraction_coefficient_alpha",
    ]
    validated = ["melt pool", "phase transformation", "spatter"]
    text_only = ["marangoni convection", "gibbs free energy", "thermal conductivity",
                 "residual stress"]
    rng = np.random.default_rng(20261228)
    out = []
    for group, cls, lo, hi in ((enrichment, "Image enrichment delta", 0.44, 0.95),
                               (validated, "Validated by text + image", 0.78, 0.97),
                               (text_only, "Text only", 0.50, 0.72)):
        for name in group:
            out.append({"name": name, "classification": cls,
                        "confidence": float(rng.uniform(lo, hi)),
                        "source": "Figure 10 · Pass 0" if cls != "Text only" else "Abstract corpus",
                        "evidence": f"Visible label / text token for “{name}”."})
    return out


def _demo_theme():
    st.markdown("""
<style>
.stApp { background:
  radial-gradient(1100px 620px at 12% -8%, rgba(37,99,235,.30), transparent 60%),
  radial-gradient(900px 540px at 92% 4%, rgba(245,158,11,.22), transparent 62%),
  radial-gradient(900px 620px at 60% 108%, rgba(16,185,129,.20), transparent 60%),
  linear-gradient(180deg,#070C18 0%, #0B1220 45%, #070C18 100%); }
.block-container { padding-top: 2.1rem; max-width: 1320px; }
h1, h2, h3, h4, p, li, label, .stMarkdown { color: #E2E8F0; }
[data-testid="stMetricValue"] { color: #F8FAFC; }
[data-testid="stMetricLabel"] { color: #94A3B8; }
[data-testid="stFileUploader"], [data-testid="stVerticalBlockBorderWrapper"] {
  background: rgba(15,23,42,.72); border: 1px solid #243349; border-radius: 16px;
  backdrop-filter: blur(9px); }
[data-testid="stSidebar"] { background: #0A1120; border-right: 1px solid #1E293B; }
::-webkit-scrollbar { width: 12px; height: 12px; }
::-webkit-scrollbar-track { background: #0B1220; }
::-webkit-scrollbar-thumb { background: linear-gradient(180deg,#2563EB,#06B6D4);
  border-radius: 10px; border: 3px solid #0B1220; }
::-webkit-scrollbar-thumb:hover { background: linear-gradient(180deg,#F59E0B,#E11D48); }
html { scrollbar-color: #2563EB #0B1220; }
.rsb-hero { padding: 22px 26px; border-radius: 20px; margin-bottom: 18px;
  background: linear-gradient(120deg, rgba(37,99,235,.28), rgba(219,39,119,.20) 55%, rgba(245,158,11,.24));
  border: 1px solid #243349; }
.rsb-hero h1 { margin: 0 0 6px 0; font: 800 30px/1.15 Inter, 'Segoe UI', sans-serif; color: #F8FAFC; }
.rsb-hero p { margin: 0; color: #CBD5E1; font: 500 14px/1.5 Inter, 'Segoe UI', sans-serif; }
</style>""", unsafe_allow_html=True)


if __name__ == "__main__":
    st.set_page_config(page_title="MED · Readable Provenance Sunburst", page_icon="◎",
                       layout="wide", initial_sidebar_state="collapsed")
    _demo_theme()
    st.markdown(
        "<div class='rsb-hero'><h1>◎ Multimodal Enrichment Delta · Provenance Hierarchy</h1>"
        "<p>N = 36 concepts · text-only ○ · validated ◉ · image enrichment ▲ — "
        "labels auto-fit to sector geometry, contrast-locked at 4.5:1, with numbered keys "
        "resolved in the live legend.</p></div>", unsafe_allow_html=True)
    render_readable_provenance_sunburst(_seed_concepts())