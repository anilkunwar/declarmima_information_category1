#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Universal per-figure export hub + figure registry.

Every enhanced figure registers itself here, which is what makes the whole-tab
download possible.  Raster/vector rendering is lazy (button-gated) and cached so
a rerun never re-encodes a PNG.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import console, theme

REG_KEY = "_dv_registry"
PLOTLY_CONFIG = {
    "responsive": True, "displaylogo": False, "scrollZoom": True,
    "toImageButtonOptions": {"format": "png", "scale": 3, "filename": "declarmima_figure"},
}


def _reg() -> Dict[str, Dict[str, Dict[str, Any]]]:
    return st.session_state.setdefault(REG_KEY, {})


def register(tab: str, key: str, title: str, fig: Optional[go.Figure] = None,
             html: Optional[str] = None, table: Optional[pd.DataFrame] = None,
             meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    rec = {"tab": tab, "key": key, "title": title, "fig": fig, "html": html,
           "table": table, "meta": meta or {}}
    _reg().setdefault(tab, {})[key] = rec
    return rec


def records(tab: str) -> List[Dict[str, Any]]:
    return list(_reg().get(tab, {}).values())


def clear(tab: Optional[str] = None) -> None:
    if tab is None:
        st.session_state[REG_KEY] = {}
    else:
        _reg().pop(tab, None)


def signature(rec: Dict[str, Any]) -> str:
    fig = rec.get("fig")
    if fig is not None:
        payload = fig.to_json()
    else:
        payload = str(rec.get("html", "")) + str(rec.get("title", ""))
    return hashlib.md5(payload.encode("utf-8", "ignore")).hexdigest()[:12]


@st.cache_data(show_spinner=False)
def image_bytes(fig_json: str, fmt: str, scale: float) -> bytes:
    fig = go.Figure(json.loads(fig_json))
    return fig.to_image(format=fmt, scale=float(scale), engine="kaleido")


def kaleido_available() -> bool:
    if "_dv_kaleido" in st.session_state:
        return bool(st.session_state["_dv_kaleido"])
    ok = True
    try:
        import kaleido  # noqa: F401
    except Exception:
        ok = False
    st.session_state["_dv_kaleido"] = ok
    return ok


def figure_html(fig: go.Figure, offline: bool = True) -> str:
    return fig.to_html(include_plotlyjs=True if offline else "cdn",
                       full_html=True, config=PLOTLY_CONFIG, auto_play=False)


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)


def export_bar(rec: Dict[str, Any], prefix: Optional[str] = None) -> None:
    """Compact, always-visible export row for one registered figure."""
    console.inject_css()
    g = console.globals_dict()
    prefix = prefix or f"dvx_{rec['tab']}_{rec['key']}"
    sig = signature(rec)
    fig = rec.get("fig")
    table = rec.get("table")

    c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 1, 1.15])

    if table is not None and not table.empty:
        c1.download_button("⬇ CSV", table.to_csv(index=False).encode("utf-8"),
                           f"{rec['key']}.csv", "text/csv",
                           key=f"{prefix}_csv", use_container_width=True)
    else:
        c1.caption("No table")

    if fig is not None:
        c2.download_button("⬇ HTML", figure_html(fig, g["offline"]).encode("utf-8"),
                           f"{rec['key']}.html", "text/html",
                           key=f"{prefix}_html", use_container_width=True,
                           help="Interactive: hover, zoom, drill-down and mode-bar export.")
    elif rec.get("html"):
        c2.download_button("⬇ HTML", rec["html"].encode("utf-8"),
                           f"{rec['key']}.html", "text/html",
                           key=f"{prefix}_html", use_container_width=True)
    else:
        c2.caption("No HTML")

    payload = json.dumps({"title": rec["title"], "tab": rec["tab"],
                          "meta": rec.get("meta", {})}, indent=2, default=str)
    c3.download_button("⬇ Meta JSON", payload.encode("utf-8"),
                       f"{rec['key']}_meta.json", "application/json",
                       key=f"{prefix}_meta", use_container_width=True)

    if fig is None:
        c4.caption("Raster n/a")
        c5.caption("Vector n/a")
        return

    ready_key = f"{prefix}_ready"
    if st.session_state.get(ready_key) != sig:
        if c4.button("⧉ Prepare PNG/SVG", key=f"{prefix}_prep", use_container_width=True):
            st.session_state[ready_key] = sig
        c5.caption(f"{g['dpi']} DPI on prepare")
        return

    if not kaleido_available():
        c4.caption("pip install kaleido")
        c5.caption("for PNG / SVG")
        return
    try:
        scale = max(1.0, g["dpi"] / 100.0)
        c4.download_button(f"⬇ PNG ·{g['dpi']}dpi",
                           image_bytes(fig.to_json(), "png", scale),
                           f"{rec['key']}_{g['dpi']}dpi.png", "image/png",
                           key=f"{prefix}_png", use_container_width=True)
        c5.download_button("⬇ SVG", image_bytes(fig.to_json(), "svg", 1.0),
                           f"{rec['key']}.svg", "image/svg+xml",
                           key=f"{prefix}_svg", use_container_width=True)
    except Exception as exc:
        c4.caption(f"Export error: {exc}")


def legend_grid(items: List[Dict[str, Any]], columns: int = 3) -> None:
    """items: {key, name, meta, fill, text_color, accent}"""
    console.inject_css()
    if not items:
        return
    html = []
    for it in items:
        accent = it.get("accent", it.get("fill", "#64748B"))
        html.append(
            f"<div class='dv-item' style='border-left:4px solid {accent}'>"
            f"<span class='dv-key' style='background:{it.get('fill', '#E2E8F0')};"
            f"color:{it.get('text_color', theme.INK)}'>{it.get('key', '')}</span>"
            f"<span class='dv-name'>{it.get('name', '')}</span>"
            f"<span class='dv-meta'>{it.get('meta', '')}</span></div>"
        )
    st.markdown(
        f"<div class='dv-legend'><div class='dv-grid' "
        f"style='grid-template-columns:repeat({int(columns)},minmax(0,1fr))'>"
        + "".join(html) + "</div></div>", unsafe_allow_html=True)


def chips(entries: List[Dict[str, str]]) -> None:
    console.inject_css()
    html = "".join(
        f"<span class='dv-chip'><span class='dv-swatch' style='background:{e['color']}'></span>"
        f"{e['label']}</span>" for e in entries
    )
    st.markdown(f"<div style='display:flex;gap:8px;flex-wrap:wrap;margin:6px 0 10px'>{html}</div>",
                unsafe_allow_html=True)
