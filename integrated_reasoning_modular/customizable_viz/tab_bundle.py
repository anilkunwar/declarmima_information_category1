#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Whole-tab download: self-contained HTML dashboard + ZIP archive.

The dashboard embeds Plotly.js exactly once and stacks every registered figure
with its data table, so a single downloaded file reproduces the entire tab
offline (hover, zoom, drill-down all still work).
"""
from __future__ import annotations

import html as _html
import io
import json
import zipfile
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from . import console, exportkit, theme

_DASH_CSS = """
:root{--bg:#070C18;--panel:#0F1B2E;--line:#22334C;--fg:#E8EFF8;--muted:#93A6BF;--accent:#38BDF8;}
*{box-sizing:border-box}
body{margin:0;background:
 radial-gradient(1100px 620px at 10% -10%,rgba(37,99,235,.28),transparent 60%),
 radial-gradient(900px 540px at 92% 0%,rgba(245,158,11,.18),transparent 62%),
 linear-gradient(180deg,#070C18,#0B1220 45%,#070C18);
 color:var(--fg);font-family:Inter,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;}
header{padding:28px 34px;border-bottom:1px solid var(--line);
 background:linear-gradient(120deg,rgba(37,99,235,.25),rgba(219,39,119,.16) 55%,rgba(245,158,11,.20));}
header h1{margin:0 0 6px;font-size:26px;font-weight:800;letter-spacing:-.01em}
header p{margin:0;color:var(--muted);font-size:13px}
nav{position:sticky;top:0;z-index:20;display:flex;gap:8px;flex-wrap:wrap;
 padding:12px 34px;background:rgba(7,12,24,.92);backdrop-filter:blur(10px);
 border-bottom:1px solid var(--line)}
nav a{color:var(--fg);text-decoration:none;font-size:12px;font-weight:600;
 padding:6px 12px;border:1px solid var(--line);border-radius:999px;background:var(--panel)}
nav a:hover{border-color:var(--accent);color:var(--accent)}
main{padding:26px 34px 60px;max-width:1500px;margin:0 auto}
section{background:rgba(15,27,46,.72);border:1px solid var(--line);border-radius:18px;
 padding:20px 22px;margin-bottom:26px;box-shadow:0 18px 44px rgba(0,0,0,.35)}
section h2{margin:0 0 4px;font-size:18px;font-weight:700}
section .sub{color:var(--muted);font-size:12px;margin-bottom:14px}
table{border-collapse:collapse;width:100%;font-size:12px;margin-top:14px}
th,td{border:1px solid var(--line);padding:6px 9px;text-align:left}
th{background:#132339;color:var(--accent);font-weight:700;position:sticky;top:0}
tr:nth-child(even) td{background:rgba(255,255,255,.02)}
.tablewrap{max-height:420px;overflow:auto;border-radius:10px;border:1px solid var(--line)}
iframe{width:100%;height:760px;border:1px solid var(--line);border-radius:12px;background:#fff}
pre{background:#0A1526;border:1px solid var(--line);border-radius:10px;padding:14px;
 overflow:auto;font-size:11.5px;color:#C9D8EA;font-family:'JetBrains Mono',Consolas,monospace}
::-webkit-scrollbar{width:12px;height:12px}
::-webkit-scrollbar-track{background:#0B1220}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#2563EB,#06B6D4);
 border-radius:10px;border:3px solid #0B1220}
::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,#F59E0B,#E11D48)}
html{scrollbar-color:#2563EB #0B1220}
.badge{display:inline-block;padding:3px 10px;border-radius:999px;border:1px solid var(--line);
 background:var(--panel);font-size:11px;color:var(--muted);margin-right:6px}
"""


def _plotly_js() -> str:
    from plotly.offline import get_plotlyjs
    return get_plotlyjs()


def dashboard_html(tab_title: str, recs: List[Dict[str, Any]],
                   tables: Optional[Dict[str, pd.DataFrame]] = None,
                   audit: Optional[Dict[str, Any]] = None,
                   offline: bool = True) -> str:
    tables = tables or {}
    nav, body = [], []
    for i, rec in enumerate(recs):
        anchor = f"fig_{i}_{rec['key']}"
        nav.append(f"<a href='#{anchor}'>{_html.escape(rec['title'])}</a>")
        inner = []
        fig = rec.get("fig")
        if fig is not None:
            inner.append(fig.to_html(full_html=False, include_plotlyjs=False,
                                     div_id=f"div_{anchor}", config=exportkit.PLOTLY_CONFIG))
        elif rec.get("html"):
            inner.append(f"<iframe srcdoc=\"{_html.escape(rec['html'], quote=True)}\"></iframe>")
        tbl = rec.get("table")
        if tbl is not None and not tbl.empty:
            inner.append("<div class='tablewrap'>"
                         + tbl.to_html(index=False, escape=True, border=0) + "</div>")
        if rec.get("meta"):
            inner.append("<pre>" + _html.escape(json.dumps(rec["meta"], indent=2, default=str))
                         + "</pre>")
        body.append(f"<section id='{anchor}'><h2>{_html.escape(rec['title'])}</h2>"
                    f"<div class='sub'>{_html.escape(rec['tab'])} · figure key "
                    f"<code>{_html.escape(rec['key'])}</code></div>"
                    + "".join(inner) + "</section>")

    for name, df in tables.items():
        if df is None or df.empty:
            continue
        anchor = f"tbl_{abs(hash(name)) % 10**8}"
        nav.append(f"<a href='#{anchor}'>{_html.escape(name)}</a>")
        body.append(f"<section id='{anchor}'><h2>{_html.escape(name)}</h2>"
                    f"<div class='sub'>{len(df)} rows × {len(df.columns)} columns</div>"
                    "<div class='tablewrap'>" + df.to_html(index=False, escape=True, border=0)
                    + "</div></section>")

    if audit:
        nav.append("<a href='#audit'>Audit bundle</a>")
        body.append("<section id='audit'><h2>Audit bundle</h2>"
                    "<div class='sub'>Full provenance / parameter record for this tab</div><pre>"
                    + _html.escape(json.dumps(audit, indent=2, ensure_ascii=False, default=str))
                    + "</pre></section>")

    script = (f"<script>{_plotly_js()}</script>" if offline else
              "<script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script>")
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_html.escape(tab_title)} · DECLARMIMA</title>{script}<style>{_DASH_CSS}</style></head>
<body><header><h1>{_html.escape(tab_title)}</h1>
<p><span class="badge">DECLARMIMA · enhanced visualization modules</span>
<span class="badge">{len(recs)} figures</span><span class="badge">{stamp}</span>
<span class="badge">{'offline bundle' if offline else 'CDN Plotly'}</span></p></header>
<nav>{''.join(nav)}</nav><main>{''.join(body)}</main></body></html>"""


def zip_bundle(tab_title: str, recs: List[Dict[str, Any]],
               tables: Dict[str, pd.DataFrame], audit: Dict[str, Any],
               offline: bool = True, raster: bool = True, dpi: int = 300) -> bytes:
    buf = io.BytesIO()
    manifest = {"title": tab_title, "generated": datetime.now().isoformat(),
                "figures": [], "tables": list(tables.keys()),
                "raster_included": bool(raster and exportkit.kaleido_available())}
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("index.html", dashboard_html(tab_title, recs, tables, audit, offline))
        for rec in recs:
            key = rec["key"]
            entry = {"key": key, "title": rec["title"], "files": []}
            fig = rec.get("fig")
            if fig is not None:
                z.writestr(f"figures/{key}.html", exportkit.figure_html(fig, offline))
                entry["files"].append(f"figures/{key}.html")
                z.writestr(f"figures/{key}.plotly.json", fig.to_json())
                entry["files"].append(f"figures/{key}.plotly.json")
                if raster and exportkit.kaleido_available():
                    try:
                        z.writestr(f"figures/{key}_{dpi}dpi.png",
                                   exportkit.image_bytes(fig.to_json(), "png", max(1.0, dpi / 100.0)))
                        z.writestr(f"figures/{key}.svg",
                                   exportkit.image_bytes(fig.to_json(), "svg", 1.0))
                        entry["files"] += [f"figures/{key}_{dpi}dpi.png", f"figures/{key}.svg"]
                    except Exception as exc:
                        entry["raster_error"] = str(exc)
            elif rec.get("html"):
                z.writestr(f"figures/{key}.html", rec["html"])
                entry["files"].append(f"figures/{key}.html")
            if rec.get("table") is not None and not rec["table"].empty:
                z.writestr(f"tables/{key}.csv", rec["table"].to_csv(index=False))
                entry["files"].append(f"tables/{key}.csv")
            if rec.get("meta"):
                z.writestr(f"meta/{key}.json", json.dumps(rec["meta"], indent=2, default=str))
            manifest["figures"].append(entry)
        for name, df in (tables or {}).items():
            if df is not None and not df.empty:
                safe = "".join(c if c.isalnum() else "_" for c in name)[:60]
                z.writestr(f"tables/{safe}.csv", df.to_csv(index=False))
        z.writestr("audit.json", json.dumps(audit or {}, indent=2, ensure_ascii=False, default=str))
        z.writestr("manifest.json", json.dumps(manifest, indent=2, default=str))
        z.writestr("README.md",
                   f"# {tab_title}\n\n"
                   "Open `index.html` in any browser — it is a complete, interactive\n"
                   "snapshot of this tab (hover, zoom, drill-down, table scroll).\n\n"
                   "* `figures/` — per-figure standalone HTML, Plotly JSON"
                   + (f", {dpi} DPI PNG and vector SVG.\n" if manifest["raster_included"]
                      else ".\n  (Raster/vector skipped — `pip install kaleido` to enable.)\n")
                   + "* `tables/` — every underlying data table as CSV.\n"
                   "* `meta/` — per-figure parameter records.\n"
                   "* `audit.json` — full tab audit bundle.\n"
                   "* `manifest.json` — machine-readable index.\n")
    return buf.getvalue()


def download_panel(tab: str, tab_title: str,
                   tables: Optional[Dict[str, pd.DataFrame]] = None,
                   audit: Optional[Dict[str, Any]] = None,
                   key_prefix: str = "dv_tab") -> None:
    """Always-visible 'download this tab' block. Works in both module modes."""
    console.inject_css()
    g = console.globals_dict()
    recs = exportkit.records(tab)
    st.markdown(f"#### ⬇ Download the whole “{tab_title}” tab")
    if not recs:
        st.caption("Enhanced modules are OFF, so no interactive figures are registered. "
                   "The bundle will still contain every table and the audit JSON below.")
    c1, c2, c3, c4 = st.columns([1.1, 1.1, 1.1, 1.6])
    raster = c1.toggle("Include PNG + SVG", value=True, key=f"{key_prefix}_raster",
                       help="Requires kaleido; adds journal-resolution raster and vector files.")
    offline = c2.toggle("Offline HTML", value=g["offline"], key=f"{key_prefix}_offline",
                        help="Embed Plotly.js inside the file so it works without internet.")
    dpi = c3.select_slider("Raster DPI", [150, 200, 300, 400, 600], value=g["dpi"],
                           key=f"{key_prefix}_dpi")
    c4.caption(f"{len(recs)} figure(s) · {len(tables or {})} table(s) registered")

    b1, b2 = st.columns(2)
    dash = dashboard_html(tab_title, recs, tables, audit, offline)
    b1.download_button("⬇ Tab dashboard (single HTML)", dash.encode("utf-8"),
                       f"{tab}_dashboard.html", "text/html",
                       key=f"{key_prefix}_dash", use_container_width=True)
    if b2.button("⧉ Build ZIP archive", key=f"{key_prefix}_zipbuild", use_container_width=True):
        with st.spinner("Packaging figures, tables and audit…"):
            st.session_state[f"{key_prefix}_zip"] = zip_bundle(
                tab_title, recs, tables or {}, audit or {}, offline, raster, int(dpi))
        st.session_state[f"{key_prefix}_zip_ready"] = True
    payload = st.session_state.get(f"{key_prefix}_zip")
    if payload:
        st.download_button("⬇ Download ZIP (figures + tables + audit)", payload,
                           f"{tab}_bundle.zip", "application/zip",
                           key=f"{key_prefix}_zipdl", use_container_width=True)
