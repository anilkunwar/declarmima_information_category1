#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Widget-state seeding, reset / re-seed callbacks and the global module defaults.

Streamlit forbids writing a widget-backed key after that widget rendered in the
same run.  Every panel therefore seeds its keys BEFORE creating widgets, and
resets only inside on_click callbacks (which run before the next render).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import streamlit as st

from . import theme

GLOBAL_DEFAULTS: Dict[str, Any] = {
    "dv_use_modules": True,
    "dv_surface": "Paper",
    "dv_palette": "Laser spectrum",
    "dv_dpi": 300,
    "dv_html_offline": True,
    "dv_seed": 7,
}


def seed(defaults: Dict[str, Any]) -> None:
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def seed_globals() -> None:
    seed(GLOBAL_DEFAULTS)


def on() -> bool:
    """Master switch: True → enhanced modules, False → original host renderers."""
    seed_globals()
    return bool(st.session_state.get("dv_use_modules", True))


def globals_dict() -> Dict[str, Any]:
    seed_globals()
    return {
        "surface": st.session_state.get("dv_surface", "Paper"),
        "palette": st.session_state.get("dv_palette", "Laser spectrum"),
        "dpi": int(st.session_state.get("dv_dpi", 300)),
        "offline": bool(st.session_state.get("dv_html_offline", True)),
        "seed": int(st.session_state.get("dv_seed", 7)),
    }


def resolve_surface(local: str) -> str:
    return globals_dict()["surface"] if local in (None, "Global") else local


def resolve_palette(local: str) -> str:
    return globals_dict()["palette"] if local in (None, "Global") else local


def make_reset(defaults: Dict[str, Any], extra_clear: Optional[List[str]] = None):
    def _cb():
        for k, v in defaults.items():
            st.session_state[k] = v
        for k in extra_clear or []:
            st.session_state.pop(k, None)
    return _cb


def make_reseed(seed_key: str):
    def _cb():
        st.session_state[seed_key] = int(st.session_state.get(seed_key, 7)) + 11
    return _cb


def sanitize_multiselect(key: str, options: List[str], fallback_all: bool = True) -> List[str]:
    cur = st.session_state.get(key, options if fallback_all else [])
    cur = [c for c in cur if c in options] if isinstance(cur, list) else list(options)
    if not cur and fallback_all:
        cur = list(options)
    st.session_state[key] = cur
    return cur


def header(title: str, subtitle: str = "") -> None:
    st.markdown(
        f"<div class='dv-console-title'>{title}</div>"
        + (f"<div class='dv-console-sub'>{subtitle}</div>" if subtitle else ""),
        unsafe_allow_html=True,
    )


def action_row(prefix: str, defaults: Dict[str, Any], seed_key: Optional[str] = None,
               reset_label: str = "↺ Reset panel",
               reseed_label: str = "✦ Re-seed layout") -> Dict[str, bool]:
    cols = st.columns([1, 1, 2]) if seed_key else st.columns([1, 3])
    out = {"reset": False, "reseed": False}
    out["reset"] = cols[0].button(reset_label, key=f"{prefix}_reset",
                                  on_click=make_reset(defaults), use_container_width=True)
    if seed_key:
        out["reseed"] = cols[1].button(reseed_label, key=f"{prefix}_reseed",
                                       on_click=make_reseed(seed_key), use_container_width=True)
    return out


def inject_css() -> None:
    if st.session_state.get("_dv_css_done"):
        return
    s = theme.SURFACES[resolve_surface("Global")]
    st.markdown(f"""
<style>
.dv-console-title {{ font: 800 11px/1 {theme.FONT_STACK}; letter-spacing:.16em;
  text-transform:uppercase; color:{s['accent']}; margin-bottom:2px; }}
.dv-console-sub {{ font: 500 12px/1.4 {theme.FONT_STACK}; color:{s['muted']}; margin-bottom:8px; }}
.dv-legend {{ max-height:340px; overflow-y:auto; padding-right:6px;
  scrollbar-width:thin; scrollbar-color:{s['accent']} {s['track']}; }}
.dv-legend::-webkit-scrollbar {{ width:10px; }}
.dv-legend::-webkit-scrollbar-track {{ background:{s['track']}; border-radius:9px; }}
.dv-legend::-webkit-scrollbar-thumb {{ background:linear-gradient(180deg,{s['accent']},#06B6D4);
  border-radius:9px; border:2px solid {s['track']}; }}
.dv-grid {{ display:grid; gap:8px; }}
.dv-item {{ display:flex; align-items:center; gap:9px; padding:7px 10px;
  background:{s['panel']}; border:1px solid {s['line']}; border-radius:10px;
  transition:transform .14s ease, border-color .14s ease, box-shadow .14s ease; }}
.dv-item:hover {{ transform:translateY(-2px); border-color:{s['accent']};
  box-shadow:0 8px 22px rgba(37,99,235,.18); }}
.dv-key {{ flex:0 0 auto; min-width:26px; height:26px; border-radius:7px;
  display:inline-flex; align-items:center; justify-content:center;
  font:700 12px/1 {theme.FONT_STACK}; }}
.dv-name {{ font:600 13px/1.25 {theme.FONT_STACK}; color:{s['fg']};
  overflow-wrap:anywhere; flex:1 1 auto; }}
.dv-meta {{ font:500 11px/1.2 {theme.FONT_STACK}; color:{s['muted']}; white-space:nowrap; }}
.dv-chip {{ display:inline-flex; align-items:center; gap:6px; padding:3px 9px;
  border-radius:999px; font:600 11px/1.6 {theme.FONT_STACK};
  border:1px solid {s['line']}; color:{s['fg']}; background:{s['panel']}; }}
.dv-swatch {{ width:9px; height:9px; border-radius:3px; display:inline-block; }}
</style>""", unsafe_allow_html=True)
    st.session_state["_dv_css_done"] = True
