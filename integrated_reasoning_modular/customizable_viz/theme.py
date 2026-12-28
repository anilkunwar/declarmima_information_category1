#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared colour science, typography, label-fitting and figure theming.

Every module in this package pulls its visual language from here so a single
surface / palette choice re-skins the whole tab consistently.
"""
from __future__ import annotations

import colorsys
import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import plotly.graph_objects as go

FONT_STACK = "Inter, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
MONO_STACK = "'JetBrains Mono', 'SF Mono', Consolas, monospace"

# ---------------------------------------------------------------- surfaces
SURFACES: Dict[str, Dict[str, str]] = {
    "Paper": dict(bg="#FFFFFF", fg="#0B1220", muted="#475569", panel="#F8FAFC",
                  line="#CBD5E1", track="#E2E8F0", grid="#E9EEF5", accent="#2563EB"),
    "Ink": dict(bg="#0B1220", fg="#F1F5F9", muted="#94A3B8", panel="#111C31",
                line="#243349", track="#1E293B", grid="#18243C", accent="#38BDF8"),
    "Blueprint": dict(bg="#071A2B", fg="#DCEFFF", muted="#7FB0D6", panel="#0C2740",
                      line="#17415F", track="#0F3350", grid="#123A57", accent="#F59E0B"),
}
SURFACE_NAMES = list(SURFACES.keys())

# ------------------------------------------------------- provenance classes
CLASS_ORDER = ["Text only", "Validated by text + image", "Image enrichment delta"]
CLASS_COLOR = {
    "Text only": "#475569",
    "Validated by text + image": "#0F766E",
    "Image enrichment delta": "#C2410C",
}
CLASS_GLYPH = {"Text only": "○", "Validated by text + image": "◉", "Image enrichment delta": "▲"}
CLASS_PATTERN = {"Text only": "", "Validated by text + image": "/", "Image enrichment delta": "x"}
CLASS_SHORT = {"Text only": "A − B", "Validated by text + image": "A ∩ B",
               "Image enrichment delta": "B − A"}

# --------------------------------------------------------------- pillars
PILLAR_ORDER = [
    "Laser_Beam_Geometry", "Thermophysical_Properties", "Melt_Pool_Dynamics",
    "Defect_Formation", "Configurations", "Materials_Microstructure",
    "Multicomponent_Alloy_Systems", "Uncertainty_Minimization",
    "Characterization", "Unmapped / general",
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
        "Laser_Beam_Geometry": "#2563EB", "Thermophysical_Properties": "#F59E0B",
        "Melt_Pool_Dynamics": "#10B981", "Defect_Formation": "#E11D48",
        "Configurations": "#8B5CF6", "Materials_Microstructure": "#DB2777",
        "Multicomponent_Alloy_Systems": "#06B6D4", "Uncertainty_Minimization": "#84CC16",
        "Characterization": "#0EA5E9", "Unmapped / general": "#64748B",
    },
    "Okabe–Ito (CVD safe)": {
        "Laser_Beam_Geometry": "#0072B2", "Thermophysical_Properties": "#E69F00",
        "Melt_Pool_Dynamics": "#009E73", "Defect_Formation": "#D55E00",
        "Configurations": "#CC79A7", "Materials_Microstructure": "#56B4E9",
        "Multicomponent_Alloy_Systems": "#F0E442", "Uncertainty_Minimization": "#767171",
        "Characterization": "#332288", "Unmapped / general": "#666666",
    },
    "Ember → Ice": {
        "Laser_Beam_Geometry": "#1D4ED8", "Thermophysical_Properties": "#F97316",
        "Melt_Pool_Dynamics": "#14B8A6", "Defect_Formation": "#DC2626",
        "Configurations": "#A21CAF", "Materials_Microstructure": "#DB2777",
        "Multicomponent_Alloy_Systems": "#0EA5E9", "Uncertainty_Minimization": "#84CC16",
        "Characterization": "#0891B2", "Unmapped / general": "#64748B",
    },
}
PALETTE_NAMES = list(PALETTES.keys())
SEQUENTIAL = ["Viridis", "Cividis", "Plasma", "Magma", "Turbo", "Inferno"]
INK = "#0B1220"

# --------------------------------------------------------- colour science
def hex_rgb(h: str) -> Tuple[float, float, float]:
    h = str(h).lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore


def rgb_hex(rgb) -> str:
    return "#" + "".join(f"{max(0, min(255, int(round(c * 255)))):02X}" for c in rgb)


def _lum(rgb) -> float:
    def f(c):
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (f(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b) -> float:
    la, lb = _lum(a), _lum(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def readable_pair(bg_hex: str, target: float = 4.5,
                  force: Optional[str] = None) -> Tuple[str, str]:
    """Return (fill, text) guaranteed to reach `target` contrast ratio."""
    bg = hex_rgb(bg_hex)
    ink, white = hex_rgb(INK), (1.0, 1.0, 1.0)
    if force == "white":
        text = white
    elif force == "ink":
        text = ink
    else:
        text = ink if contrast(bg, ink) >= contrast(bg, white) else white
    if contrast(bg, text) >= target:
        return rgb_hex(bg), rgb_hex(text)
    h, l, s = colorsys.rgb_to_hls(*bg)
    cand = bg
    for _ in range(60):
        l = min(1.0, l + 0.016) if text == ink else max(0.0, l - 0.016)
        cand = colorsys.hls_to_rgb(h, l, s)
        if contrast(cand, text) >= target or l in (0.0, 1.0):
            break
    return rgb_hex(cand), rgb_hex(text)


def tint(base_hex: str, position: float, seed: int = 0) -> str:
    """Luminance ramp so same-family siblings stay separable."""
    h, l, s = colorsys.rgb_to_hls(*hex_rgb(base_hex))
    jitter = ((int(seed) * 37) % 11 - 5) / 240.0
    l = float(np.clip(0.50 + 0.36 * position + jitter, 0.28, 0.93))
    s = float(np.clip(s * (0.80 + 0.20 * (1.0 - position)), 0.42, 0.98))
    return rgb_hex(colorsys.hls_to_rgb(h, l, s))


def deepen(base_hex: str, factor: float = 0.55) -> str:
    h, l, s = colorsys.rgb_to_hls(*hex_rgb(base_hex))
    return rgb_hex(colorsys.hls_to_rgb(h, max(0.16, l * factor), min(1.0, s * 1.05)))


def seq_color(name: str, t: float) -> str:
    try:
        import matplotlib
        return rgb_hex(matplotlib.colormaps.get_cmap(name)(float(np.clip(t, 0, 1)))[:3])
    except Exception:
        return tint("#2563EB", float(np.clip(t, 0, 1)))


def rgba(hex_color: str, alpha: float) -> str:
    r, g, b = (int(round(c * 255)) for c in hex_rgb(hex_color))
    return f"rgba({r},{g},{b},{float(np.clip(alpha, 0, 1)):.3f})"


def scale_colors(cmap_name: str, n: int) -> List[List[Any]]:
    n = max(2, int(n))
    return [[i / (n - 1), seq_color(cmap_name, i / (n - 1))] for i in range(n)]


# ------------------------------------------------- typography & label fit
CHAR_W = 0.56
LONG_SAFETY = 0.86
CROSS_SAFETY = 0.80


def humanize(raw: str, on: bool = True) -> str:
    txt = str(raw or "").strip()
    if on:
        txt = re.sub(r"[_]+", " ", txt)
        txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def acronym(raw: str) -> str:
    words = [w for w in re.split(r"[\s_\-/]+", str(raw or "")) if w]
    if len(words) > 1:
        return "".join(w[0] for w in words).upper()[:6]
    return words[0][:4].upper() if words else "?"


def fit_size(text: str, avail_long: float, avail_cross: float, base: int) -> float:
    n = max(1, len(text))
    return min(float(base),
               (avail_long * LONG_SAFETY) / (CHAR_W * n),
               (avail_cross * CROSS_SAFETY) / 1.15)


def sector_box(depth: int, span_frac: float, hole: float, rings: int,
               radius_px: float) -> Tuple[float, float]:
    if depth <= 0:
        d = max(0.10, hole) * radius_px
        return 1.62 * d, 1.10 * d
    t = (1.0 - hole) / max(1, rings)
    r_mid = hole + (depth - 0.5) * t
    return span_frac * 2.0 * math.pi * r_mid * radius_px, t * radius_px


def choose_label(full: str, raw: str, key: int, arc: float, thick: float,
                 orientation: str, base: int, min_font: int,
                 mode: str) -> Tuple[str, str]:
    """Pick the longest display string that still renders at >= min_font."""
    if mode == "None (legend only)":
        return "", "hidden"

    def boxes(o):
        return (thick, arc) if o == "radial" else (arc, thick)

    orients = ["horizontal", "radial"] if orientation == "auto" else [orientation]
    best = ("", "hidden", -1.0)
    for o in orients:
        long_px, cross_px = boxes(o)
        cap = int((long_px * LONG_SAFETY) / (CHAR_W * base))
        if mode == "Keys only":
            cand = [(str(key), "key")]
        elif mode == "Acronyms":
            cand = [(acronym(raw), "acronym")]
        elif mode == "Full names":
            cand = [(full, "full")]
        elif mode == "Short":
            cand = [(full[:max(3, cap - 1)] + "…" if cap < len(full) else full, "short")]
        else:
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
            size = fit_size(text, long_px, cross_px, base)
            if size >= min_font:
                if size > best[2]:
                    best = (text, kind, size)
                break
    return best[0], best[1]


# ------------------------------------------------------------ figure theme
def apply_theme(fig: go.Figure, surface: str = "Paper", font: int = 13,
                title: Optional[str] = None, height: Optional[int] = None,
                legend: bool = True, uniform_min: Optional[int] = None,
                margins: Optional[Dict[str, int]] = None,
                cartesian: bool = False) -> go.Figure:
    s = SURFACES.get(surface, SURFACES["Paper"])
    layout: Dict[str, Any] = dict(
        paper_bgcolor=s["bg"], plot_bgcolor=s["bg"],
        font=dict(family=FONT_STACK, size=int(font), color=s["fg"]),
        margin=margins or dict(l=12, r=12, t=54 if title else 14, b=12),
        hoverlabel=dict(bgcolor=s["panel"], bordercolor=s["line"],
                        font=dict(family=FONT_STACK, size=int(font), color=s["fg"])),
        showlegend=bool(legend),
        legend=dict(bgcolor=rgba(s["panel"], 0.92), bordercolor=s["line"], borderwidth=1,
                    font=dict(size=max(9, int(font) - 1), color=s["fg"])),
        modebar=dict(bgcolor="rgba(0,0,0,0)", color=s["muted"], activecolor=s["accent"]),
        transition=dict(duration=260, easing="cubic-in-out"),
    )
    if title:
        layout["title"] = dict(text=title, x=0.01, xanchor="left",
                               font=dict(size=int(font) + 4, color=s["fg"], family=FONT_STACK))
    if height:
        layout["height"] = int(height)
    if uniform_min:
        layout["uniformtext"] = dict(minsize=int(uniform_min), mode="hide")
    fig.update_layout(**layout)
    if cartesian:
        fig.update_xaxes(gridcolor=s["grid"], zerolinecolor=s["line"], linecolor=s["line"],
                         tickfont=dict(size=int(font) - 1, color=s["muted"]),
                         title_font=dict(size=int(font), color=s["fg"]), automargin=True)
        fig.update_yaxes(gridcolor=s["grid"], zerolinecolor=s["line"], linecolor=s["line"],
                         tickfont=dict(size=int(font) - 1, color=s["muted"]),
                         title_font=dict(size=int(font), color=s["fg"]), automargin=True)
    return fig


def empty_figure(message: str, surface: str = "Paper", height: int = 320) -> go.Figure:
    s = SURFACES.get(surface, SURFACES["Paper"])
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, x=0.5, y=0.5,
                       xref="paper", yref="paper",
                       font=dict(size=14, color=s["muted"], family=FONT_STACK))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return apply_theme(fig, surface=surface, height=height, legend=False)
