"""
Laser Energy Density Calculator — Expanded Edition
====================================================
Streamlit app for computing Linear (LED), Areal (AED), and Volumetric
Energy Density (VED) for Laser Powder Bed Fusion (LPBF) and directed
energy deposition processes.

Expanded features
-----------------
* 94 Plotly built-in colormaps selectable from the sidebar
* 5 distinct sketch styles:
    - 2D Classic (Top + Side)
    - 3D Isometric
    - 3D Exploded Multi-Layer
    - 3D Wireframe Technical
    - 3D Top-Down Heatmap
* Toggleable text labels, dimension lines, legend
* 3D VED surface, 3D multi-metric surfaces, plus the original 2D views
* Configurable scan-track count
"""

import json
from datetime import datetime

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Laser Energy Density Calculator — Expanded",
    layout="wide",
    page_icon="⚡️",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
    .main { background-color: #f8fafc; }
    .stSlider > div > div > div > div { background-color: #6366f1; }
    .stButton > button {
        background-color: #6366f1; color: white; border-radius: 10px; font-weight: 600;
        border: none; padding: 0.6rem 1.2rem; transition: all 0.2s ease;
    }
    .stButton > button:hover {
        background-color: #4f46e5; transform: translateY(-1px);
        box-shadow: 0 6px 12px rgba(99,102,241,0.25);
    }
    .header {
        font-size: 2.8em; color: #1e293b; text-align: center; margin-bottom: 8px;
        font-weight: 800; letter-spacing: -0.5px;
    }
    .subtitle {
        text-align: center; color: #64748b; font-size: 1.1em;
        max-width: 880px; margin: 0 auto 30px auto; line-height: 1.5;
    }
    .section-title {
        font-size: 1.35em; color: #334155; font-weight: 700;
        margin: 25px 0 15px 0; display: flex; align-items: center; gap: 8px;
    }
    .param-label { font-weight: 600; color: #475569; font-size: 0.95em; margin-bottom: 4px; }
    .footer {
        text-align: center; color: #94a3b8; font-size: 0.85em;
        margin-top: 50px; padding-top: 25px; border-top: 1px solid #e2e8f0;
    }
    .sidebar-info {
        background: #1e293b; color: #f1f5f9; border-radius: 8px;
        padding: 10px 12px; font-size: 0.85em; margin: 8px 0; line-height: 1.5;
    }
    .pill {
        display: inline-block; background: #eef2ff; color: #4338ca;
        border-radius: 999px; padding: 2px 10px; font-size: 0.8em;
        font-weight: 600; margin: 0 4px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# COLORSCALE LIBRARY (94 Plotly named colorscales)
# ============================================================
# Lowercase names are what Plotly accepts; we display a Capitalized label
# but pass the canonical lowercase string to colorscale= parameters.
_RAW_COLORSCALES = [
    "aggrnyl", "agsunset", "blackbody", "bluered", "blues", "blugrn", "bluyl",
    "brwnyl", "bugn", "bupu", "burg", "burgyl", "cividis", "darkmint",
    "electric", "emrld", "gnbu", "greens", "greys", "hot", "inferno", "jet",
    "magenta", "magma", "mint", "orrd", "oranges", "oryel", "peach", "pinkyl",
    "plasma", "plotly3", "pubu", "pubugn", "purd", "purp", "purples", "purpor",
    "rainbow", "rdbu", "rdpu", "redor", "reds", "sunset", "sunsetdark",
    "teal", "tealgrn", "turbo", "viridis", "ylgn", "ylgnbu", "ylorbr",
    "ylorrd", "algae", "amp", "deep", "dense", "gray", "haline", "ice",
    "matter", "solar", "speed", "tempo", "thermal", "turbid", "armyrose",
    "brbg", "earth", "fall", "geyser", "prgn", "piyg", "picnic", "portland",
    "puor", "rdgy", "rdylbu", "rdylgn", "spectral", "tealrose", "temps",
    "tropic", "balance", "curl", "delta", "oxy", "edge", "hsv", "icefire",
    "phase", "twilight", "mrybm", "mygbm",
]
# (label, value) tuples — label is title-cased for nicer display
COLORSCALE_OPTIONS = [(name.title(), name) for name in _RAW_COLORSCALES]
COLORSCALE_LABELS = [lbl for lbl, _ in COLORSCALE_OPTIONS]

# ============================================================
# SKETCH STYLES
# ============================================================
SKETCH_STYLES = {
    "2D Classic (Top + Side)": "2d_classic",
    "3D Isometric": "3d_iso",
    "3D Exploded Multi-Layer": "3d_exploded",
    "3D Wireframe Technical": "3d_wireframe",
    "3D Top-Down Heatmap": "3d_topdown",
}

# ============================================================
# SESSION STATE DEFAULTS
# ============================================================
_defaults = {
    "laser_power_num": 250.0, "laser_power_slider": 250.0,
    "scan_speed_num": 800.0, "scan_speed_slider": 800.0,
    "hatch_spacing_num": 70.0, "hatch_spacing_slider": 70.0,
    "layer_thickness_num": 30.0, "layer_thickness_slider": 30.0,
    "colorscale": "viridis",
    "sketch_style": "3d_iso",
    "show_labels": True,
    "show_dimensions": True,
    "show_legend": True,
    "prefer_3d": True,
    "n_scan_tracks": 7,
}
for _k, _v in _defaults.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ============================================================
# DUAL-INPUT SYNC CALLBACKS
# ============================================================
def sync_num_to_slider(key):
    st.session_state[f"{key}_slider"] = st.session_state[f"{key}_num"]

def sync_slider_to_num(key):
    st.session_state[f"{key}_num"] = st.session_state[f"{key}_slider"]

# ============================================================
# 3D HELPERS
# ============================================================
def mesh_box(x0, x1, y0, y1, z0, z1, color, opacity=0.5, name=None,
             showlegend=False):
    """Rectangular box as a Mesh3d trace (8 verts, 12 triangles).

    Vertex order: (x0,y0,z0), (x0,y1,z0), (x1,y1,z0), (x1,y0,z0),
                  (x0,y0,z1), (x0,y1,z1), (x1,y1,z1), (x1,y0,z1)
    """
    xs = [x0, x0, x1, x1, x0, x0, x1, x1]
    ys = [y0, y1, y1, y0, y0, y1, y1, y0]
    zs = [z0, z0, z0, z0, z1, z1, z1, z1]
    i = [7, 0, 0, 0, 2, 2, 1, 3, 4, 4, 5, 6]
    j = [0, 7, 1, 2, 6, 3, 5, 7, 5, 6, 6, 7]
    k = [3, 4, 2, 3, 7, 6, 7, 4, 1, 5, 4, 5]
    return go.Mesh3d(
        x=xs, y=ys, z=zs, i=i, j=j, k=k,
        color=color, opacity=opacity, name=name,
        showlegend=showlegend, hoverinfo="name",
    )

def make_sphere(cx, cy, cz, r, colorscale, name=None, showscale=False):
    """3D sphere as a go.Surface, colored by the chosen colorscale."""
    theta = np.linspace(0, 2 * np.pi, 30)
    phi = np.linspace(0, np.pi, 15)
    theta, phi = np.meshgrid(theta, phi)
    x = cx + r * np.sin(phi) * np.cos(theta)
    y = cy + r * np.sin(phi) * np.sin(theta)
    z = cz + r * np.cos(phi)
    return go.Surface(
        x=x, y=y, z=z,
        surfacecolor=z,  # color by height
        colorscale=colorscale,
        cmin=cz - r, cmax=cz + r,
        showscale=showscale, name=name, hoverinfo="name",
    )

def colorscale_preview(name):
    """A thin horizontal strip showing the colorscale gradient."""
    z = np.linspace(0, 1, 100).reshape(1, -1)
    fig = go.Figure(go.Heatmap(z=z, colorscale=name, showscale=False))
    fig.update_layout(
        height=40, margin=dict(l=0, r=0, t=0, b=0),
        xaxis=dict(visible=False), yaxis=dict(visible=False),
    )
    return fig

# ============================================================
# SIDEBAR — VISUALIZATION CONTROLS
# ============================================================
with st.sidebar:
    st.markdown("## ⚙️ Visualization Controls")

    # ---- Colormap ----
    st.markdown("### 🎨 Color Map")
    cur_cs_label = next(
        (lbl for lbl, val in COLORSCALE_OPTIONS if val == st.session_state.colorscale),
        "Viridis",
    )
    cs_label = st.selectbox(
        f"Select from {len(COLORSCALE_OPTIONS)} colormaps",
        COLORSCALE_LABELS,
        index=COLORSCALE_LABELS.index(cur_cs_label),
        help="Applies to 3D surfaces, the contour/heatmap plots, the laser-spot "
             "sphere, and the top-down coverage heatmap.",
    )
    st.session_state.colorscale = next(
        val for lbl, val in COLORSCALE_OPTIONS if lbl == cs_label
    )
    st.plotly_chart(
        colorscale_preview(st.session_state.colorscale),
        use_container_width=True,
    )

    # ---- Sketch style ----
    st.markdown("### 📐 Sketch Style")
    style_options = list(SKETCH_STYLES.keys())
    cur_style_idx = (
        list(SKETCH_STYLES.values()).index(st.session_state.sketch_style)
        if st.session_state.sketch_style in SKETCH_STYLES.values() else 1
    )
    style_label = st.selectbox(
        "Schematic rendering mode",
        style_options,
        index=cur_style_idx,
        help="Pick how the process schematic is drawn: 2D classic, 3D isometric, "
             "exploded multi-layer, wireframe technical, or top-down heatmap.",
    )
    st.session_state.sketch_style = SKETCH_STYLES[style_label]

    # ---- Display toggles ----
    st.markdown("### 🏷️ Display Toggles")
    st.session_state.show_labels = st.checkbox(
        "Show text labels", value=st.session_state.show_labels,
        help="Toggle every text annotation (P, v, hatch, layer-thickness, etc.).",
    )
    st.session_state.show_dimensions = st.checkbox(
        "Show dimension lines", value=st.session_state.show_dimensions,
        help="Toggle dimension arrows and measure lines.",
    )
    st.session_state.show_legend = st.checkbox(
        "Show legend", value=st.session_state.show_legend,
    )
    st.session_state.n_scan_tracks = st.slider(
        "Scan-track count (schematic)", 3, 12, st.session_state.n_scan_tracks,
    )

    # ---- 3D preference ----
    st.markdown("### 🧊 Visualization Mode")
    st.session_state.prefer_3d = st.checkbox(
        "Prefer 3D figures for trend & process-window",
        value=st.session_state.prefer_3d,
        help="When on, the 3D tabs are placed first and the 2D-only plots "
             "are moved to the back.",
    )

    st.markdown("---")
    st.markdown(
        '<div class="sidebar-info">All controls apply live. Toggle the labels '
        "off for a clean schematic, on for an annotated engineering drawing.</div>",
        unsafe_allow_html=True,
    )

# ============================================================
# CURRENT PARAMETER READ-OUT
# ============================================================
P = st.session_state.laser_power_slider
v = st.session_state.scan_speed_slider
h_um = st.session_state.hatch_spacing_slider
t_um = st.session_state.layer_thickness_slider
cs = st.session_state.colorscale
show_labels = st.session_state.show_labels
show_dims = st.session_state.show_dimensions
show_legend = st.session_state.show_legend
n_tracks = st.session_state.n_scan_tracks

# ============================================================
# SCHEMATIC — 2D CLASSIC (Top + Side)
# ============================================================
def create_schematic_2d(P, v, h_um, t_um, show_labels, show_dims,
                        show_legend, n_tracks):
    h_mm = h_um / 1000.0
    t_mm = t_um / 1000.0
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("📐 Top View: Scan Strategy",
                        "🔍 Side View: Layer Geometry"),
        horizontal_spacing=0.12,
    )

    # ---- TOP VIEW ----
    fig.add_trace(go.Scatter(
        x=[0, 10, 10, 0, 0], y=[0, 0, 8, 8, 0],
        mode="lines", fill="toself", fillcolor="rgba(241,245,249,0.6)",
        line=dict(color="#94a3b8", width=3),
        name="Build Plate", hoverinfo="skip", showlegend=show_legend,
    ), row=1, col=1)

    y_tracks = np.linspace(1.6, 6.4, n_tracks)
    for i, y in enumerate(y_tracks):
        fig.add_trace(go.Scatter(
            x=[1, 9], y=[y, y], mode="lines",
            line=dict(color="#6366f1", width=2.5),
            name="Scan Track" if i == 0 else None,
            showlegend=(show_legend and i == 0), hoverinfo="skip",
        ), row=1, col=1)
        if show_dims:
            if i % 2 == 0:
                fig.add_annotation(
                    x=8.5, y=y + 0.18, ax=1.5, ay=y + 0.18,
                    showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=2,
                    arrowcolor="#4338ca", row=1, col=1,
                )
            else:
                fig.add_annotation(
                    x=1.5, y=y + 0.18, ax=8.5, ay=y + 0.18,
                    showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=2,
                    arrowcolor="#4338ca", row=1, col=1,
                )

    if show_dims and len(y_tracks) >= 2:
        y1, y2 = y_tracks[0], y_tracks[1]
        fig.add_trace(go.Scatter(
            x=[9.5, 9.5], y=[y1, y2], mode="lines",
            line=dict(color="#10b981", width=2), hoverinfo="skip",
            showlegend=False,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=[9.3, 9.7], y=[y1, y1], mode="lines",
            line=dict(color="#10b981", width=2), hoverinfo="skip",
            showlegend=False,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=[9.3, 9.7], y=[y2, y2], mode="lines",
            line=dict(color="#10b981", width=2), hoverinfo="skip",
            showlegend=False,
        ), row=1, col=1)
        fig.add_annotation(
            x=10.1, y=(y1 + y2) / 2, text=f"<b>l<sub>h</sub></b>={h_um:.0f} μm",
            showarrow=False, font=dict(color="#059669", size=11),
            row=1, col=1,
        )

    theta = np.linspace(0, 2 * np.pi, 60)
    cx, cy, r = 5.0, y_tracks[len(y_tracks) // 2], 0.55
    fig.add_trace(go.Scatter(
        x=cx + r * np.cos(theta), y=cy + r * np.sin(theta),
        mode="lines", fill="toself", fillcolor="rgba(239,68,68,0.20)",
        line=dict(color="#dc2626", width=2),
        name="Laser Spot", hoverinfo="skip", showlegend=show_legend,
    ), row=1, col=1)
    if show_labels:
        fig.add_annotation(
            x=cx, y=cy, text=f"<b>{P:.0f} W</b>",
            showarrow=False, font=dict(size=10, color="#991b1b"),
            row=1, col=1,
        )
        fig.add_annotation(
            x=5, y=7.5, text=f"<b>v<sub>scan</sub></b> = {v:.0f} mm/s",
            showarrow=False, font=dict(color="#4338ca", size=12),
            row=1, col=1,
        )

    # ---- SIDE VIEW ----
    t_vis = max(0.6, t_mm * 25)
    fig.add_trace(go.Scatter(
        x=[0, 10, 10, 0, 0], y=[0, 0, 3, 3, 0],
        mode="lines", fill="toself", fillcolor="#64748b",
        line=dict(color="#475569", width=2),
        name="Substrate", hoverinfo="skip", showlegend=show_legend,
    ), row=1, col=2)
    if show_labels:
        fig.add_annotation(
            x=5, y=1.5, text="Substrate / Prior Layers",
            showarrow=False, font=dict(color="white", size=12),
            row=1, col=2,
        )

    fig.add_trace(go.Scatter(
        x=[0, 10, 10, 0, 0], y=[3, 3, 3 + t_vis, 3 + t_vis, 3],
        mode="lines", fill="toself", fillcolor="rgba(251,191,36,0.85)",
        line=dict(color="#d97706", width=2),
        name="Powder Layer", hoverinfo="skip", showlegend=show_legend,
    ), row=1, col=2)
    if show_labels:
        fig.add_annotation(
            x=5, y=3 + t_vis / 2, text="Current Layer",
            showarrow=False, font=dict(color="#92400e", size=12),
            row=1, col=2,
        )

    beam_h = 3.5
    fig.add_trace(go.Scatter(
        x=[4.2, 5.0, 5.8, 4.2],
        y=[3 + t_vis + beam_h, 3 + t_vis, 3 + t_vis + beam_h, 3 + t_vis + beam_h],
        mode="lines", fill="toself", fillcolor="rgba(239,68,68,0.08)",
        line=dict(color="#dc2626", width=1, dash="dot"),
        name="Laser Beam", hoverinfo="skip", showlegend=show_legend,
    ), row=1, col=2)

    r2 = 0.25
    fig.add_trace(go.Scatter(
        x=5.0 + r2 * np.cos(theta),
        y=3 + t_vis + 0.25 * r2 * np.sin(theta),
        mode="lines", fill="toself", fillcolor="rgba(239,68,68,0.35)",
        line=dict(color="#dc2626", width=2),
        showlegend=False, hoverinfo="skip",
    ), row=1, col=2)

    if show_dims:
        fig.add_trace(go.Scatter(
            x=[-0.6, -0.6], y=[3, 3 + t_vis], mode="lines",
            line=dict(color="#7c3aed", width=2), hoverinfo="skip",
            showlegend=False,
        ), row=1, col=2)
        fig.add_trace(go.Scatter(
            x=[-0.8, -0.4], y=[3, 3], mode="lines",
            line=dict(color="#7c3aed", width=2), hoverinfo="skip",
            showlegend=False,
        ), row=1, col=2)
        fig.add_trace(go.Scatter(
            x=[-0.8, -0.4], y=[3 + t_vis, 3 + t_vis], mode="lines",
            line=dict(color="#7c3aed", width=2), hoverinfo="skip",
            showlegend=False,
        ), row=1, col=2)
        fig.add_annotation(
            x=-1.3, y=3 + t_vis / 2, text=f"<b>l<sub>t</sub></b>={t_um:.0f} μm",
            showarrow=False, font=dict(color="#6d28d9", size=11),
            textangle=-90, row=1, col=2,
        )

    if show_labels:
        fig.add_annotation(
            x=5, y=3 + t_vis + beam_h + 0.4,
            text=f"<b>P<sub>l</sub></b> = {P:.0f} W",
            showarrow=False, font=dict(color="#991b1b", size=12),
            row=1, col=2,
        )

    fig.update_layout(
        height=480, showlegend=show_legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="center", x=0.5, font=dict(size=10)),
        margin=dict(l=10, r=10, t=60, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial, sans-serif"),
    )
    for c in [1, 2]:
        fig.update_xaxes(visible=False, range=[-2, 12], row=1, col=c)
        fig.update_yaxes(visible=False, range=[-1, 10], row=1, col=c,
                         scaleanchor="x", scaleratio=1)
    return fig

# ============================================================
# SCHEMATIC — 3D ISOMETRIC
# ============================================================
def create_schematic_3d_iso(P, v, h_um, t_um, show_labels, show_dims,
                            show_legend, n_tracks, colorscale):
    t_mm = t_um / 1000.0
    t_vis = max(0.4, t_mm * 12)

    fig = go.Figure()

    # Substrate (solid block at bottom)
    fig.add_trace(mesh_box(0, 10, 0, 8, -1.0, 0, color="#475569",
                           opacity=0.6, name="Substrate",
                           showlegend=show_legend))
    # Powder layer (thin slab)
    fig.add_trace(mesh_box(0, 10, 0, 8, 0, t_vis, color="#fbbf24",
                           opacity=0.32, name="Powder Layer",
                           showlegend=show_legend))

    # Scan tracks on top of powder (alternating direction)
    y_tracks = np.linspace(1.5, 6.5, n_tracks)
    for i, y in enumerate(y_tracks):
        direction = 1 if i % 2 == 0 else -1
        x_s = 1 if direction == 1 else 9
        x_e = 9 if direction == 1 else 1
        fig.add_trace(go.Scatter3d(
            x=[x_s, x_e], y=[y, y], z=[t_vis + 0.02, t_vis + 0.02],
            mode="lines",
            line=dict(color="#6366f1", width=5),
            name="Scan Track" if i == 0 else None,
            showlegend=(show_legend and i == 0),
        ))
        if show_dims:
            fig.add_trace(go.Cone(
                x=[x_e - 0.3 * direction], y=[y], z=[t_vis + 0.02],
                u=[0.5 * direction], v=[0], w=[0],
                sizemode="absolute", sizeref=0.4, anchor="tip",
                colorscale=[[0, "#4338ca"], [1, "#4338ca"]],
                showscale=False, showlegend=False,
            ))

    # Hatch-spacing dimension
    if show_dims and len(y_tracks) >= 2:
        y1, y2 = y_tracks[0], y_tracks[1]
        fig.add_trace(go.Scatter3d(
            x=[10.5, 10.5], y=[y1, y2],
            z=[t_vis + 0.02, t_vis + 0.02],
            mode="lines", line=dict(color="#10b981", width=3),
            showlegend=False,
        ))
        if show_labels:
            fig.add_trace(go.Scatter3d(
                x=[11], y=[(y1 + y2) / 2], z=[t_vis + 0.02],
                mode="text", text=[f"l_h = {h_um:.0f} μm"],
                textfont=dict(color="#059669", size=13), showlegend=False,
            ))

    # Laser spot (colored sphere) and beam cone
    cx, cy = 5.0, y_tracks[len(y_tracks) // 2]
    fig.add_trace(make_sphere(cx, cy, t_vis + 0.4, 0.4, colorscale,
                              name="Laser Spot", showscale=False))
    fig.add_trace(go.Cone(
        x=[cx], y=[cy], z=[t_vis + 3],
        u=[0], v=[0], w=[-2.5],
        sizemode="absolute", sizeref=0.8, anchor="tip",
        colorscale=[[0, "rgba(239,68,68,0.6)"], [1, "rgba(239,68,68,0.2)"]],
        showscale=False, name="Laser Beam", showlegend=show_legend,
    ))

    # Text labels
    if show_labels:
        fig.add_trace(go.Scatter3d(
            x=[5], y=[7.8], z=[t_vis + 0.5],
            mode="text", text=[f"v_scan = {v:.0f} mm/s"],
            textfont=dict(color="#4338ca", size=14), showlegend=False,
        ))
        fig.add_trace(go.Scatter3d(
            x=[cx + 1.5], y=[cy], z=[t_vis + 0.4],
            mode="text", text=[f"P_l = {P:.0f} W"],
            textfont=dict(color="#991b1b", size=14), showlegend=False,
        ))
        fig.add_trace(go.Scatter3d(
            x=[5], y=[4], z=[-0.7],
            mode="text", text=["Substrate / Prior Layers"],
            textfont=dict(color="#f1f5f9", size=12), showlegend=False,
        ))
        fig.add_trace(go.Scatter3d(
            x=[0.5], y=[4], z=[t_vis / 2],
            mode="text", text=["Current Powder Layer"],
            textfont=dict(color="#92400e", size=12), showlegend=False,
        ))

    # Layer-thickness dimension on the left
    if show_dims:
        fig.add_trace(go.Scatter3d(
            x=[-0.5, -0.5], y=[4, 4], z=[0, t_vis],
            mode="lines", line=dict(color="#7c3aed", width=4),
            showlegend=False,
        ))
        if show_labels:
            fig.add_trace(go.Scatter3d(
                x=[-1.5], y=[4], z=[t_vis / 2],
                mode="text", text=[f"l_t = {t_um:.0f} μm"],
                textfont=dict(color="#6d28d9", size=13), showlegend=False,
            ))

    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False, range=[-3, 13]),
            yaxis=dict(visible=False, range=[-2, 10]),
            zaxis=dict(visible=False, range=[-1.5, 5]),
            camera=dict(eye=dict(x=1.6, y=-1.6, z=1.0)),
            aspectmode="data",
        ),
        height=560, showlegend=show_legend,
        margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="center", x=0.5, font=dict(size=10)),
    )
    return fig

# ============================================================
# SCHEMATIC — 3D EXPLODED MULTI-LAYER
# ============================================================
def create_schematic_3d_exploded(P, v, h_um, t_um, show_labels, show_dims,
                                 show_legend, n_tracks, colorscale):
    t_mm = t_um / 1000.0
    t_vis = max(0.4, t_mm * 10)
    gap = 0.9

    fig = go.Figure()

    # Substrate
    fig.add_trace(mesh_box(0, 10, 0, 8, 0, 1.0, color="#475569",
                           opacity=0.6, name="Substrate",
                           showlegend=show_legend))

    n_layers = 4
    top_z0 = 1.0 + gap + (n_layers - 1) * (t_vis + gap)
    top_z1 = top_z0 + t_vis

    for li in range(n_layers):
        z0 = 1.0 + gap + li * (t_vis + gap)
        z1 = z0 + t_vis
        opacity = 0.22 + 0.08 * (n_layers - li)
        layer_num = n_layers - li
        fig.add_trace(mesh_box(
            0, 10, 0, 8, z0, z1, color="#fbbf24", opacity=opacity,
            name=f"Layer {layer_num}", showlegend=show_legend,
        ))
        # Scan tracks on each layer
        tracks = np.linspace(1.5, 6.5, max(3, n_tracks - 1))
        for j, y in enumerate(tracks):
            direction = 1 if (li + j) % 2 == 0 else -1
            x_s = 1 if direction == 1 else 9
            x_e = 9 if direction == 1 else 1
            fig.add_trace(go.Scatter3d(
                x=[x_s, x_e], y=[y, y], z=[z1 + 0.02, z1 + 0.02],
                mode="lines", line=dict(color="#6366f1", width=3),
                showlegend=False,
            ))
        if show_labels:
            fig.add_trace(go.Scatter3d(
                x=[0.5], y=[4], z=[(z0 + z1) / 2],
                mode="text", text=[f"Layer {layer_num}"],
                textfont=dict(color="#92400e", size=11), showlegend=False,
            ))

    # Laser on the top layer
    cx, cy = 5.0, 4.0
    fig.add_trace(make_sphere(cx, cy, top_z1 + 0.4, 0.4, colorscale,
                              name="Laser Spot", showscale=False))
    fig.add_trace(go.Cone(
        x=[cx], y=[cy], z=[top_z1 + 3.5],
        u=[0], v=[0], w=[-2.5],
        sizemode="absolute", sizeref=0.8, anchor="tip",
        colorscale=[[0, "rgba(239,68,68,0.6)"], [1, "rgba(239,68,68,0.2)"]],
        showscale=False, name="Laser Beam", showlegend=show_legend,
    ))

    if show_labels:
        fig.add_trace(go.Scatter3d(
            x=[cx + 1.5], y=[cy], z=[top_z1 + 0.4],
            mode="text", text=[f"P_l = {P:.0f} W"],
            textfont=dict(color="#991b1b", size=14), showlegend=False,
        ))
        fig.add_trace(go.Scatter3d(
            x=[5], y=[7.8], z=[top_z1 + 0.3],
            mode="text", text=[f"v_scan = {v:.0f} mm/s"],
            textfont=dict(color="#4338ca", size=14), showlegend=False,
        ))

    # Per-layer thickness dimension on the left
    if show_dims:
        dim_x = -1.0
        z0 = 1.0 + gap
        z1 = z0 + t_vis
        fig.add_trace(go.Scatter3d(
            x=[dim_x, dim_x], y=[4, 4], z=[z0, z1],
            mode="lines", line=dict(color="#7c3aed", width=3),
            showlegend=False,
        ))
        if show_labels:
            fig.add_trace(go.Scatter3d(
                x=[dim_x - 0.5], y=[4], z=[(z0 + z1) / 2],
                mode="text", text=[f"l_t = {t_um:.0f} μm"],
                textfont=dict(color="#6d28d9", size=13), showlegend=False,
            ))

    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False, range=[-3, 13]),
            yaxis=dict(visible=False, range=[-2, 10]),
            zaxis=dict(visible=False),
            camera=dict(eye=dict(x=1.9, y=-1.9, z=0.7)),
            aspectmode="data",
        ),
        height=560, showlegend=show_legend,
        margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="center", x=0.5, font=dict(size=10)),
    )
    return fig

# ============================================================
# SCHEMATIC — 3D WIREFRAME TECHNICAL
# ============================================================
def create_schematic_3d_wireframe(P, v, h_um, t_um, show_labels, show_dims,
                                  show_legend, n_tracks, colorscale):
    t_mm = t_um / 1000.0
    t_vis = max(0.4, t_mm * 12)

    fig = go.Figure()

    def wire_box_edges(x0, x1, y0, y1, z0, z1):
        """Yield the 12 edges of a box as (xs, ys, zs) triples."""
        yield ([x0, x1], [y0, y0], [z0, z0])
        yield ([x1, x1], [y0, y1], [z0, z0])
        yield ([x1, x0], [y1, y1], [z0, z0])
        yield ([x0, x0], [y1, y0], [z0, z0])
        yield ([x0, x1], [y0, y0], [z1, z1])
        yield ([x1, x1], [y0, y1], [z1, z1])
        yield ([x1, x0], [y1, y1], [z1, z1])
        yield ([x0, x0], [y1, y0], [z1, z1])
        yield ([x0, x0], [y0, y0], [z0, z1])
        yield ([x1, x1], [y0, y0], [z0, z1])
        yield ([x1, x1], [y1, y1], [z0, z1])
        yield ([x0, x0], [y1, y1], [z0, z1])

    def add_wire_box(x0, x1, y0, y1, z0, z1, color, width=2, name=None,
                     showlegend=False):
        for ex, ey, ez in wire_box_edges(x0, x1, y0, y1, z0, z1):
            fig.add_trace(go.Scatter3d(
                x=ex, y=ey, z=ez, mode="lines",
                line=dict(color=color, width=width), showlegend=False,
                hoverinfo="skip",
            ))
        if name and showlegend:
            # Single legend placeholder
            fig.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None], mode="lines",
                line=dict(color=color, width=4), name=name, showlegend=True,
            ))

    add_wire_box(0, 10, 0, 8, -1, 0, "#475569", width=2,
                 name="Substrate", showlegend=show_legend)
    add_wire_box(0, 10, 0, 8, 0, t_vis, "#d97706", width=2,
                 name="Powder Layer", showlegend=show_legend)

    # Scan tracks
    y_tracks = np.linspace(1.5, 6.5, n_tracks)
    for i, y in enumerate(y_tracks):
        fig.add_trace(go.Scatter3d(
            x=[1, 9], y=[y, y], z=[t_vis + 0.02, t_vis + 0.02],
            mode="lines", line=dict(color="#6366f1", width=3),
            name="Scan Track" if i == 0 else None,
            showlegend=(show_legend and i == 0),
        ))

    # Wireframe sphere for the laser spot
    theta = np.linspace(0, 2 * np.pi, 24)
    phi = np.linspace(0, np.pi, 12)
    cx, cy, cz, r = 5.0, y_tracks[len(y_tracks) // 2], t_vis + 0.4, 0.4
    for p in phi:
        fig.add_trace(go.Scatter3d(
            x=cx + r * np.sin(p) * np.cos(theta),
            y=cy + r * np.sin(p) * np.sin(theta),
            z=cz + r * np.cos(p) * np.ones_like(theta),
            mode="lines", line=dict(color="#dc2626", width=1),
            showlegend=False, hoverinfo="skip",
        ))
    for th in theta:
        fig.add_trace(go.Scatter3d(
            x=cx + r * np.sin(phi) * np.cos(th),
            y=cy + r * np.sin(phi) * np.sin(th),
            z=cz + r * np.cos(phi),
            mode="lines", line=dict(color="#dc2626", width=1),
            showlegend=False, hoverinfo="skip",
        ))
    if show_legend:
        fig.add_trace(go.Scatter3d(
            x=[None], y=[None], z=[None], mode="lines",
            line=dict(color="#dc2626", width=4), name="Laser Spot",
            showlegend=True,
        ))

    if show_labels:
        fig.add_trace(go.Scatter3d(
            x=[5], y=[7.8], z=[t_vis + 0.5],
            mode="text", text=[f"v_scan = {v:.0f} mm/s"],
            textfont=dict(color="#4338ca", size=14), showlegend=False,
        ))
        fig.add_trace(go.Scatter3d(
            x=[cx + 1.5], y=[cy], z=[cz],
            mode="text", text=[f"P_l = {P:.0f} W"],
            textfont=dict(color="#991b1b", size=14), showlegend=False,
        ))

    if show_dims:
        fig.add_trace(go.Scatter3d(
            x=[-0.5, -0.5], y=[4, 4], z=[0, t_vis],
            mode="lines", line=dict(color="#7c3aed", width=4),
            showlegend=False,
        ))
        if show_labels:
            fig.add_trace(go.Scatter3d(
                x=[-1.5], y=[4], z=[t_vis / 2],
                mode="text", text=[f"l_t = {t_um:.0f} μm"],
                textfont=dict(color="#6d28d9", size=13), showlegend=False,
            ))

    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False, range=[-3, 13]),
            yaxis=dict(visible=False, range=[-2, 10]),
            zaxis=dict(visible=False, range=[-1.5, 4]),
            camera=dict(eye=dict(x=1.6, y=-1.6, z=1.0)),
            aspectmode="data",
        ),
        height=560, showlegend=show_legend,
        margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="center", x=0.5, font=dict(size=10)),
    )
    return fig

# ============================================================
# SCHEMATIC — 3D TOP-DOWN HEATMAP
# ============================================================
def create_schematic_3d_topdown(P, v, h_um, t_um, show_labels, show_dims,
                                show_legend, n_tracks, colorscale):
    nx, ny = 60, 48
    x = np.linspace(0, 10, nx)
    y = np.linspace(0, 8, ny)
    X, Y = np.meshgrid(x, y)

    # Track-coverage field (Gaussian ridges at each scan track)
    y_tracks = np.linspace(1.5, 6.5, n_tracks)
    intensity = np.zeros_like(X)
    sigma = max(0.18, (h_um / 1000.0) * 2)  # wider for bigger hatch
    for yt in y_tracks:
        intensity += np.exp(-((Y - yt) ** 2) / (2 * sigma ** 2))
    intensity = np.clip(intensity, 0, 1)

    fig = go.Figure()
    fig.add_trace(go.Surface(
        x=x, y=y, z=intensity * 0.6,
        surfacecolor=intensity,
        colorscale=colorscale,
        cmin=0, cmax=1,
        showscale=True,
        colorbar=dict(title=dict(text="Track Coverage"),
                      tickfont=dict(size=9)),
        name="Build Plate Coverage",
        hovertemplate=("x=%{x:.1f}<br>y=%{y:.1f}<br>"
                       "coverage=%{z:.2f}<extra></extra>"),
    ))

    # Scan tracks as bright lines
    for i, yt in enumerate(y_tracks):
        fig.add_trace(go.Scatter3d(
            x=[1, 9], y=[yt, yt], z=[0.66, 0.66],
            mode="lines", line=dict(color="#ffffff", width=4),
            name="Scan Track" if i == 0 else None,
            showlegend=(show_legend and i == 0),
        ))

    # Laser spot
    cx, cy = 5.0, y_tracks[len(y_tracks) // 2]
    fig.add_trace(go.Scatter3d(
        x=[cx], y=[cy], z=[0.75],
        mode="markers",
        marker=dict(color="#ef4444", size=14, symbol="circle",
                    line=dict(color="#ffffff", width=2)),
        name="Laser Spot", showlegend=show_legend,
    ))

    if show_labels:
        fig.add_trace(go.Scatter3d(
            x=[5], y=[7.5], z=[0.95],
            mode="text",
            text=[f"P={P:.0f}W  v={v:.0f}mm/s  l_h={h_um:.0f}μm"],
            textfont=dict(color="#1e293b", size=14), showlegend=False,
        ))

    # Top-down-ish camera (slightly tilted for 3D feel)
    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False, range=[0, 10]),
            yaxis=dict(visible=False, range=[0, 8]),
            zaxis=dict(visible=False, range=[0, 1.2]),
            camera=dict(eye=dict(x=0.1, y=-0.1, z=2.4)),
            aspectmode="auto",
        ),
        height=560, showlegend=show_legend,
        margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="center", x=0.5, font=dict(size=10)),
    )
    return fig

# ============================================================
# SCHEMATIC DISPATCHER
# ============================================================
def create_schematic(P, v, h_um, t_um):
    style = st.session_state.sketch_style
    common = dict(
        P=P, v=v, h_um=h_um, t_um=t_um,
        show_labels=show_labels, show_dims=show_dims,
        show_legend=show_legend, n_tracks=n_tracks,
    )
    if style == "2d_classic":
        return create_schematic_2d(**common)
    if style == "3d_iso":
        return create_schematic_3d_iso(**common, colorscale=cs)
    if style == "3d_exploded":
        return create_schematic_3d_exploded(**common, colorscale=cs)
    if style == "3d_wireframe":
        return create_schematic_3d_wireframe(**common, colorscale=cs)
    if style == "3d_topdown":
        return create_schematic_3d_topdown(**common, colorscale=cs)
    return create_schematic_3d_iso(**common, colorscale=cs)

# ============================================================
# HEADER
# ============================================================
st.markdown('<div class="header">⚡ Laser Energy Density Calculator</div>',
            unsafe_allow_html=True)
st.markdown("""
<div class="subtitle">
    Calculate <b>Linear (LED)</b>, <b>Areal (AED)</b>, and <b>Volumetric (VED)</b>
    Energy Density for Laser Powder Bed Fusion (LPBF) and directed energy
    deposition processes.<br>
    <small>Expanded edition:
    <span class="pill">94 colormaps</span>
    <span class="pill">5 sketch styles</span>
    <span class="pill">3D figures</span>
    <span class="pill">toggleable labels</span></small>
</div>
""", unsafe_allow_html=True)

# ============================================================
# 1️⃣ SCHEMATIC HERO
# ============================================================
with st.container(border=True):
    st.markdown('<div class="section-title">📐 Process Schematic</div>',
                unsafe_allow_html=True)
    st.caption(
        f"Style: {style_label}  |  Color map: {cs.title()}  |  "
        f"Labels: {'ON' if show_labels else 'OFF'}  |  "
        f"Dimensions: {'ON' if show_dims else 'OFF'}  |  "
        f"Legend: {'ON' if show_legend else 'OFF'}"
    )
    st.plotly_chart(create_schematic(P, v, h_um, t_um),
                    use_container_width=True)

# ============================================================
# 2️⃣ PARAMETERS & RESULTS
# ============================================================
col_inputs, col_results = st.columns([1, 1.15], gap="large")

with col_inputs:
    st.markdown('<div class="section-title">🔧 Process Parameters</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<p style="color:#64748b; font-size:0.9em; margin-bottom:15px;">'
        "Number inputs and sliders are synchronized. Edit either one.</p>",
        unsafe_allow_html=True,
    )

    params_meta = [
        ("laser_power", "Power", 100.0, 1000.0, 10.0, "W",
         "Laser Power", r"P_l"),
        ("scan_speed", "Speed", 100.0, 1500.0, 10.0, "mm/s",
         "Scan Speed", r"v_{\text{scan}}"),
        ("hatch_spacing", "Hatch", 10.0, 200.0, 5.0, "μm",
         "Hatch Spacing", r"l_h"),
        ("layer_thickness", "Thickness", 10.0, 100.0, 5.0, "μm",
         "Layer Thickness", r"l_t"),
    ]

    for key, short_label, min_v, max_v, step, unit, long_label, latex_sym in params_meta:
        with st.container(border=True):
            st.markdown(
                f'<div class="param-label">{long_label}</div>',
                unsafe_allow_html=True,
            )
            c1, c2 = st.columns([1, 3])
            with c1:
                st.number_input(
                    f"{short_label} ({unit})", min_value=min_v,
                    max_value=max_v, step=step,
                    key=f"{key}_num", on_change=sync_num_to_slider,
                    args=(key,), help=f"{long_label} in {unit}",
                    label_visibility="collapsed",
                )
            with c2:
                st.slider(
                    long_label, min_value=min_v, max_value=max_v, step=step,
                    key=f"{key}_slider", on_change=sync_slider_to_num,
                    args=(key,), help=f"Adjust {long_label.lower()}",
                    label_visibility="collapsed",
                )
            val = st.session_state[f"{key}_slider"]
            st.latex(f"{latex_sym} = {val:.2f} \\text{{ {unit} }}")

with col_results:
    st.markdown('<div class="section-title">📈 Energy Density Results</div>',
                unsafe_allow_html=True)

    h_mm = h_um / 1000.0
    t_mm = t_um / 1000.0
    led = P / v
    aed = P / (v * h_mm)
    ved = P / (v * h_mm * t_mm)

    st.markdown("**Current Parameter Summary**")
    st.latex(
        rf"P_l={P:.1f}\,\text{{W}},\; v_{{\text{{scan}}}}={v:.1f}\,"
        rf"\text{{mm/s}},\; l_h={h_um:.1f}\,\mu\text{{m}},\; "
        rf"l_t={t_um:.1f}\,\mu\text{{m}}"
    )
    st.divider()

    with st.container(border=True):
        st.markdown("#### 🔵 Linear Energy Density (LED)")
        st.caption("Energy per unit length along the scan direction")
        st.latex(r"\text{LED} = \frac{P_l}{v_{\text{scan}}} \quad [\text{J/mm}]")
        st.latex(
            rf"\text{{LED}} = \frac{{{P:.1f}}}{{{v:.1f}}} "
            rf"\approx {led:.4f}\,\text{{J/mm}}"
        )
        st.metric("Computed LED", f"{led:.4f} J/mm")

    with st.container(border=True):
        st.markdown("#### 🔴 Areal Energy Density (AED)")
        st.caption("Energy per unit area of the scanned surface")
        st.latex(
            r"\text{AED} = \frac{P_l}{v_{\text{scan}} \cdot l_h} "
            r"\quad [\text{J/mm}^2]"
        )
        st.latex(
            rf"\text{{AED}} = \frac{{{P:.1f}}}{{{v:.1f} \times "
            rf"{h_mm:.4f}}} \approx {aed:.4f}\,\text{{J/mm}}^2"
        )
        st.metric("Computed AED", f"{aed:.4f} J/mm²")

    with st.container(border=True):
        st.markdown("#### 🟢 Volumetric Energy Density (VED)")
        st.caption("Energy per unit volume of the deposited layer")
        st.latex(
            r"\text{VED} = \frac{P_l}{v_{\text{scan}} \cdot l_h \cdot l_t} "
            r"\quad [\text{J/mm}^3]"
        )
        st.latex(
            rf"\text{{VED}} = \frac{{{P:.1f}}}{{{v:.1f} \times "
            rf"{h_mm:.4f} \times {t_mm:.4f}}} \approx "
            rf"{ved:.4f}\,\text{{J/mm}}^3"
        )
        st.metric("Computed VED", f"{ved:.4f} J/mm³")

# ============================================================
# PARAMETER REFERENCE
# ============================================================
with st.expander("📋 Parameter Reference & Typical LPBF Ranges"):
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("🔦 Laser Power", f"{P:.1f} W",
                  help="Optical power delivered by the laser source.")
    with c2:
        st.metric("⚡ Scan Speed", f"{v:.1f} mm/s",
                  help="Velocity of laser beam movement.")
    with c3:
        st.metric("↔️ Hatch Spacing", f"{h_um:.1f} μm",
                  help="Distance between adjacent scan tracks.")
    with c4:
        st.metric("📏 Layer Thickness", f"{t_um:.1f} μm",
                  help="Powder layer thickness per build cycle.")

# ============================================================
# VISUALIZATIONS
# ============================================================
st.markdown('<div class="section-title">📊 Energy Density Visualization</div>',
            unsafe_allow_html=True)

# When "prefer 3D" is on, the 3D tabs come first; otherwise the original
# 2D tabs come first.
if st.session_state.prefer_3d:
    tab_titles = [
        "🧊 3D VED Surface",
        "🎢 3D Multi-Metric Surfaces",
        "🗺️ 2D Process Window (VED)",
        "📉 2D Trends vs Scan Speed",
    ]
else:
    tab_titles = [
        "📉 2D Trends vs Scan Speed",
        "🗺️ 2D Process Window (VED)",
        "🧊 3D VED Surface",
        "🎢 3D Multi-Metric Surfaces",
    ]
tab_a, tab_b, tab_c, tab_d = st.tabs(tab_titles)

# Each `with` block below opens the tab whose title contains a given
# substring, so the order of the blocks is independent of the tab order
# (which changes when "Prefer 3D" is toggled).

# ---- 2D Trends ----
with next(t for tt, t in zip(tab_titles, [tab_a, tab_b, tab_c, tab_d])
          if "2D Trends" in tt):
    st.markdown(
        "Compare how each metric evolves with scanning speed. "
        "Your current speed is marked."
    )
    scan_speeds = np.linspace(100, 1500, 200)
    powers = [200, 350, 500]
    colors = ["#6366f1", "#10b981", "#f59e0b"]

    fig_trends = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        subplot_titles=("Linear Energy Density  (J/mm)",
                        "Areal Energy Density  (J/mm²)",
                        "Volumetric Energy Density  (J/mm³)"),
    )
    for p, color in zip(powers, colors):
        led_vals = p / scan_speeds
        aed_vals = p / (scan_speeds * h_mm)
        ved_vals = p / (scan_speeds * h_mm * t_mm)
        fig_trends.add_trace(go.Scatter(
            x=scan_speeds, y=led_vals, mode="lines", name=f"{p} W",
            line=dict(color=color, width=2.5), legendgroup=str(p),
            showlegend=True,
            hovertemplate="%{x:.0f} mm/s<br>%{y:.4f} J/mm<extra></extra>",
        ), row=1, col=1)
        fig_trends.add_trace(go.Scatter(
            x=scan_speeds, y=aed_vals, mode="lines", name=f"{p} W",
            line=dict(color=color, width=2.5, dash="dash"),
            legendgroup=str(p), showlegend=False,
            hovertemplate="%{x:.0f} mm/s<br>%{y:.4f} J/mm²<extra></extra>",
        ), row=2, col=1)
        fig_trends.add_trace(go.Scatter(
            x=scan_speeds, y=ved_vals, mode="lines", name=f"{p} W",
            line=dict(color=color, width=2.5, dash="dot"),
            legendgroup=str(p), showlegend=False,
            hovertemplate="%{x:.0f} mm/s<br>%{y:.4f} J/mm³<extra></extra>",
        ), row=3, col=1)
    for r in [1, 2, 3]:
        fig_trends.add_vline(x=v, line=dict(color="black", width=1, dash="dot"),
                             row=r, col=1)
    fig_trends.update_layout(
        height=720, template="plotly_white", hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1, title="Laser Power"),
    )
    fig_trends.update_xaxes(title_text="Scanning Speed (mm/s)", row=3, col=1)
    st.plotly_chart(fig_trends, use_container_width=True)

# ---- 2D Process Window ----
with next(t for tt, t in zip(tab_titles, [tab_a, tab_b, tab_c, tab_d])
          if "2D Process Window" in tt):
    st.markdown(
        f"Interactive VED process map colored with the **{cs.title()}** "
        "color map. The white **×** marks your current settings."
    )
    power_range = np.linspace(100, 500, 80)
    speed_range = np.linspace(100, 1500, 80)
    P_grid, V_grid = np.meshgrid(power_range, speed_range)
    VED_grid = P_grid / (V_grid * h_mm * t_mm)
    fig2 = go.Figure(data=go.Contour(
        z=VED_grid, x=power_range, y=speed_range,
        colorscale=cs, ncontours=20,
        contours=dict(coloring="heatmap", showlabels=True,
                      labelfont=dict(size=10, color="white")),
        colorbar=dict(title=dict(text="VED (J/mm³)", side="right"),
                      tickfont=dict(size=10)),
        hovertemplate=("Power: %{x:.0f} W<br>Speed: %{y:.0f} mm/s<br>"
                       "VED: %{z:.2f} J/mm³<extra></extra>"),
    ))
    fig2.add_trace(go.Scatter(
        x=[P], y=[v], mode="markers+text",
        marker=dict(color="white", size=14, symbol="x",
                    line=dict(color="black", width=2)),
        text=["Current"], textposition="top center", name="Current Setting",
    ))
    fig2.update_layout(
        xaxis_title="Laser Power (W)", yaxis_title="Scan Speed (mm/s)",
        height=550, template="plotly_white",
    )
    st.plotly_chart(fig2, use_container_width=True)

# ---- 3D VED Surface ----
with next(t for tt, t in zip(tab_titles, [tab_a, tab_b, tab_c, tab_d])
          if "3D VED Surface" in tt):
    st.markdown(
        f"3D VED surface — **{cs.title()}** colormap. The white marker "
        "shows your current operating point."
    )
    power_range = np.linspace(100, 500, 60)
    speed_range = np.linspace(100, 1500, 60)
    P_grid, V_grid = np.meshgrid(power_range, speed_range)
    VED_grid = P_grid / (V_grid * h_mm * t_mm)
    fig3 = go.Figure(data=go.Surface(
        x=power_range, y=speed_range, z=VED_grid,
        colorscale=cs,
        colorbar=dict(title=dict(text="VED (J/mm³)"),
                      tickfont=dict(size=10)),
        hovertemplate=("P: %{x:.0f} W<br>v: %{y:.0f} mm/s<br>"
                       "VED: %{z:.2f} J/mm³<extra></extra>"),
        name="VED Surface",
    ))
    current_ved = P / (v * h_mm * t_mm)
    fig3.add_trace(go.Scatter3d(
        x=[P], y=[v], z=[current_ved],
        mode="markers+text",
        marker=dict(color="white", size=8, symbol="x",
                    line=dict(color="black", width=2)),
        text=["Current"], textposition="top center", name="Current Setting",
    ))
    fig3.update_layout(
        scene=dict(
            xaxis=dict(title=dict(text="Laser Power (W)")),
            yaxis=dict(title=dict(text="Scan Speed (mm/s)")),
            zaxis=dict(title=dict(text="VED (J/mm³)")),
            camera=dict(eye=dict(x=1.5, y=-1.5, z=1.0)),
        ),
        height=600, template="plotly_white",
    )
    st.plotly_chart(fig3, use_container_width=True)

# ---- 3D Multi-Metric Surfaces ----
with next(t for tt, t in zip(tab_titles, [tab_a, tab_b, tab_c, tab_d])
          if "3D Multi-Metric" in tt):
    st.markdown(
        f"Three 3D surfaces side-by-side: LED, AED, VED — all using the "
        f"current **{cs.title()}** color map."
    )
    power_range = np.linspace(100, 500, 40)
    speed_range = np.linspace(100, 1500, 40)
    P_grid, V_grid = np.meshgrid(power_range, speed_range)
    LED_grid = P_grid / V_grid
    AED_grid = P_grid / (V_grid * h_mm)
    VED_grid = P_grid / (V_grid * h_mm * t_mm)

    fig4 = make_subplots(
        rows=1, cols=3,
        specs=[[{"is_3d": True}, {"is_3d": True}, {"is_3d": True}]],
        subplot_titles=("LED (J/mm)", "AED (J/mm²)", "VED (J/mm³)"),
        horizontal_spacing=0.02,
    )
    fig4.add_trace(go.Surface(
        x=power_range, y=speed_range, z=LED_grid,
        colorscale=cs, showscale=False,
        hovertemplate=("P: %{x:.0f}<br>v: %{y:.0f}<br>LED: %{z:.3f}"
                       "<extra></extra>"),
    ), row=1, col=1)
    fig4.add_trace(go.Surface(
        x=power_range, y=speed_range, z=AED_grid,
        colorscale=cs, showscale=False,
        hovertemplate=("P: %{x:.0f}<br>v: %{y:.0f}<br>AED: %{z:.3f}"
                       "<extra></extra>"),
    ), row=1, col=2)
    fig4.add_trace(go.Surface(
        x=power_range, y=speed_range, z=VED_grid,
        colorscale=cs, showscale=True,
        colorbar=dict(title=dict(text="Value"), tickfont=dict(size=9),
                      x=1.02),
        hovertemplate=("P: %{x:.0f}<br>v: %{y:.0f}<br>VED: %{z:.3f}"
                       "<extra></extra>"),
    ), row=1, col=3)
    fig4.update_layout(
        height=520, template="plotly_white",
        margin=dict(l=0, r=20, t=40, b=0),
    )
    st.plotly_chart(fig4, use_container_width=True)

# ============================================================
# INSIGHTS
# ============================================================
st.markdown(
    '<div class="section-title">💡 Process Optimization Insights</div>',
    unsafe_allow_html=True,
)
c1, c2, c3 = st.columns(3)
with c1:
    st.info(f"""
    **📏 Linear Energy Density (LED)**
    **Current:** `{led:.4f} J/mm`

    • ∝ 1 / v_scan
    • Typical Al alloys: **0.25 – 0.9 J/mm**
    • Too high → keyholing
    • Too low → lack of fusion
    """)
with c2:
    st.warning(f"""
    **🔲 Areal Energy Density (AED)**
    **Current:** `{aed:.4f} J/mm²`

    • Accounts for hatch spacing
    • Optimal AlSiMg: **60 – 140 J/mm²**
    • Controls overlap & finish
    • Minimizes balling defects
    """)
with c3:
    st.success(f"""
    **🧊 Volumetric Energy Density (VED)**
    **Current:** `{ved:.4f} J/mm³`

    • Most predictive for bulk properties
    • Target >99.5% density: **55 – 95 J/mm³**
    • Balance: porosity vs. grain growth
    • Material-specific optimization
    """)

# ============================================================
# EXPORT & FOOTER
# ============================================================
st.markdown("---")
c1, c2, c3 = st.columns([1, 1, 2])

with c1:
    if st.button("🔄 Reset to Defaults", use_container_width=True,
                 type="secondary"):
        for k, val in _defaults.items():
            st.session_state[k] = val
        st.rerun()

with c2:
    export_data = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "parameters": {
            "laser_power_W": P,
            "scan_speed_mm_s": v,
            "hatch_spacing_um": h_um,
            "layer_thickness_um": t_um,
        },
        "results": {
            "LED_J_per_mm": round(led, 6),
            "AED_J_per_mm2": round(aed, 6),
            "VED_J_per_mm3": round(ved, 6),
        },
        "units": {"LED": "J/mm", "AED": "J/mm²", "VED": "J/mm³"},
        "visualization": {
            "colorscale": cs,
            "sketch_style": st.session_state.sketch_style,
            "show_labels": show_labels,
            "show_dimensions": show_dims,
            "show_legend": show_legend,
            "n_scan_tracks": n_tracks,
            "prefer_3d": st.session_state.prefer_3d,
        },
        "material_context": "AlSiMg1.4Zr alloy (reference)",
    }
    st.download_button(
        label="📥 Export Results (JSON)",
        data=json.dumps(export_data, indent=2),
        file_name=f"laser_energy_{P:.0f}W_{v:.0f}mms.json",
        mime="application/json", use_container_width=True,
    )

with c3:
    st.markdown("""
    <div style="text-align: right; color: #64748b; font-size: 0.9em; line-height: 1.6;">
        <b>📚 Reference:</b><br>
        Wang, X., Geng, Y., Oliinyk, Y., Zhang, Z., & Kunwar, A. (2025).<br>
        <em>Multiscale computational and experimental insights into thermal history and composition based study of strength–ductility synergy in Zr-enhanced AlSiMg alloys.</em><br>
        <em>Materials Science and Engineering: A</em>, 944, 148865.<br>
        <a href="https://doi.org/10.1016/j.msea.2025.148865" target="_blank" style="color: #4f46e5; text-decoration: none; font-weight: 500;">
            https://doi.org/10.1016/j.msea.2025.148865 🔗
        </a>
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<div class="footer">
    ⚡ <b>Laser Energy Density Calculator</b> — Expanded Edition
    | Built with Streamlit & Plotly | Optimized for AM research
</div>
""", unsafe_allow_html=True)
