"""
Laser Energy Density Calculator — Expanded Edition
====================================================
Streamlit app for computing Linear (LED), Areal (AED), and Volumetric
Energy Density (VED) for Laser Powder Bed Fusion (LPBF) and directed
energy deposition processes.

Expanded features
-----------------
* 94 Plotly built-in colormaps selectable from the sidebar
* Color-mapped materials (substrate / powder layers) and a gradient
  laser ray/beam, all driven by the chosen colormap
* 5 distinct sketch styles:
    - 2D Classic (Top + Side)
    - 3D Isometric
    - 3D Exploded Multi-Layer
    - 3D Wireframe Technical
    - 3D Top-Down Heatmap
* Toggleable text labels with selective per-label visibility, dimension
  lines, legend
* Proper mathematical subscripts (P_l, v_scan, l_h, l_t) in every label
* 3D VED surface, 3D multi-metric surfaces, plus the original 2D views
* Configurable scan-track count
"""

import json
from datetime import datetime
from io import BytesIO

import numpy as np
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots
import streamlit as st

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Laser Energy Density Calculator — Scientific Visualisation Studio",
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
# LABEL CATALOG — per-label selective visibility
# ============================================================
# Every text annotation in the schematics is keyed here. When the master
# "Show text labels" toggle is ON, all keys are visible. When it is OFF,
# only the keys selected in the sidebar multiselect are drawn, so the user
# can selectively surface one or more labels on an otherwise clean figure.
LABEL_CATALOG = {
    "power":      "Laser Power  (P_l)",
    "speed":      "Scan Speed  (v_scan)",
    "hatch":      "Hatch Spacing  (l_h)  [requires dimension lines]",
    "thickness":  "Layer Thickness  (l_t)  [requires dimension lines]",
    "substrate":  "Substrate material label",
    "powder":     "Powder / current-layer material label",
    "layers":     "Per-layer number labels (exploded view)",
    "spot":       "Laser-spot inline power label",
}
LABEL_KEYS = list(LABEL_CATALOG.keys())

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
    "visual_profile": "Publication",
    "font_family": "Arial",
    "title_font_size": 24,
    "axis_title_font_size": 20,
    "tick_font_size": 16,
    "annotation_font_size": 18,
    "dimension_font_size": 16,
    "material_font_size": 16,
    "legend_font_size": 15,
    "colorbar_font_size": 14,
    "subplot_font_size": 20,
    "line_width": 2.8,
    "camera_preset": "Isometric",
    "camera_projection": "orthographic",
    "annotation_mode": "External callouts",
    "panel_layout": "Vertical",
    "figure_width_mm": 180.0,
    "figure_height_mm": 140.0,
    "export_dpi": 600,
    "export_background": "White",
    "annotation_offset_x": 1.0,
    "annotation_offset_y": 0.8,
    "annotation_offset_z": 0.4,
    "show_panel_labels": True,
    "visible_labels_sel": [],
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
def mesh_box(x0, x1, y0, y1, z0, z1, color=None, colorscale=None, opacity=0.5,
             name=None, showlegend=False, showscale=False,
             intensity_lo=0.0, intensity_hi=1.0):
    """Rectangular box as a Mesh3d trace (8 verts, 12 triangles).

    Vertex order: (x0,y0,z0), (x0,y1,z0), (x1,y1,z0), (x1,y0,z0),
                  (x0,y0,z1), (x0,y1,z1), (x1,y1,z1), (x1,y0,z1)

    If ``colorscale`` is given the box is coloured by a vertical (z-based)
    intensity gradient mapped into the ``[intensity_lo, intensity_hi]`` sub-
    range of the chosen colormap — this is what gives the substrate, powder
    layer and exploded layers their colour-mapped appearance. Otherwise a
    flat ``color`` is used (backwards compatible).
    """
    xs = [x0, x0, x1, x1, x0, x0, x1, x1]
    ys = [y0, y1, y1, y0, y0, y1, y1, y0]
    zs = [z0, z0, z0, z0, z1, z1, z1, z1]
    i = [7, 0, 0, 0, 2, 2, 1, 3, 4, 4, 5, 6]
    j = [0, 7, 1, 2, 6, 3, 5, 7, 5, 6, 6, 7]
    k = [3, 4, 2, 3, 7, 6, 7, 4, 1, 5, 4, 5]
    if colorscale:
        z_min, z_max = min(z0, z1), max(z0, z1)
        if z_max - z_min < 1e-9:
            t_vals = [0.5] * 8
        else:
            t_vals = [(z - z_min) / (z_max - z_min) for z in zs]
        intensity = [intensity_lo + t * (intensity_hi - intensity_lo)
                     for t in t_vals]
        return go.Mesh3d(
            x=xs, y=ys, z=zs, i=i, j=j, k=k,
            intensity=intensity, intensitymode="vertex",
            colorscale=colorscale, cmin=0, cmax=1,
            showscale=showscale,
            opacity=opacity, name=name,
            showlegend=showlegend, hoverinfo="name",
        )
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

def make_beam(cx, cy, z_source, z_target, colorscale, name=None,
              showlegend=False, n_around=28, r_source=0.55, r_target=0.10,
              opacity=0.62):
    """Tapered laser ray as a Mesh3d truncated cone coloured by height.

    The ray runs from ``z_source`` (laser head, bright end of the colormap,
    wider radius ``r_source``) down to ``z_target`` (powder surface, dim end,
    narrow radius ``r_target``). Vertex intensities are interpolated across
    each face, producing a smooth colour-mapped gradient along the beam — the
    colour-mapped equivalent of the old solid-red cone. Returns a single trace.
    """
    theta = np.linspace(0, 2 * np.pi, n_around)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    top_x = (cx + r_source * cos_t).tolist()
    top_y = (cy + r_source * sin_t).tolist()
    bot_x = (cx + r_target * cos_t).tolist()
    bot_y = (cy + r_target * sin_t).tolist()
    x = top_x + bot_x
    y = top_y + bot_y
    z = [z_source] * n_around + [z_target] * n_around
    i_idx, j_idx, k_idx = [], [], []
    for a in range(n_around):
        b = (a + 1) % n_around
        # Two triangles per side quad (top ring index a, bottom ring a+n_around).
        i_idx += [a, b]
        j_idx += [b, n_around + b]
        k_idx += [n_around + a, n_around + a]
    # Bright (1.0) at the source, dim (0.0) at the target.
    intensity = [1.0] * n_around + [0.0] * n_around
    return go.Mesh3d(
        x=x, y=y, z=z, i=i_idx, j=j_idx, k=k_idx,
        intensity=intensity, intensitymode="vertex",
        colorscale=colorscale, cmin=0, cmax=1,
        showscale=False, opacity=opacity,
        name=name, showlegend=showlegend, hoverinfo="name",
    )

def make_beam_2d(cx, z_source, z_target, half_width_top, colorscale,
                 n_slices=10, name=None, showlegend=False):
    """2D (side-view) laser ray as a gradient triangular cone.

    Returns a list of ``go.Scatter`` polygon slices that together form the
    beam, each filled with a colour sampled from the chosen colormap so the
    ray shows the same colour map as the 3D views.
    """
    slices = []
    zs = np.linspace(z_target, z_source, n_slices + 1)
    samples = np.linspace(0.0, 1.0, n_slices)
    colors = sample_colorscale(colorscale, samples)
    span = z_source - z_target
    for idx in range(n_slices):
        z_lo = zs[idx]
        z_hi = zs[idx + 1]
        hw_lo = half_width_top * (z_lo - z_target) / span if span else 0.0
        hw_hi = half_width_top * (z_hi - z_target) / span if span else 0.0
        slices.append(go.Scatter(
            x=[cx - hw_lo, cx + hw_lo, cx + hw_hi, cx - hw_hi, cx - hw_lo],
            y=[z_lo, z_lo, z_hi, z_hi, z_lo],
            mode="lines", fill="toself", fillcolor=colors[idx],
            line=dict(color=colors[idx], width=0.5),
            opacity=0.9,
            name=name if idx == 0 else None,
            showlegend=(showlegend and idx == 0),
            hoverinfo="skip",
        ))
    return slices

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
             "sphere, the top-down coverage heatmap, the colour-mapped materials "
             "(substrate & powder layers) and the gradient laser ray/beam.",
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
        help="Master switch for every text annotation. When ON, all labels "
             "are drawn. When OFF, only the labels you pick below are drawn — "
             "so you can selectively surface one or more labels on an "
             "otherwise clean schematic.",
    )
    if st.session_state.show_labels:
        # Master toggle ON → every label is visible; remember any prior
        # selection so it is restored if the user toggles back off.
        visible_labels = set(LABEL_KEYS)
        st.caption(
            "All labels are shown. Uncheck **Show text labels** above to "
            "selectively pick which labels appear."
        )
    else:
        st.markdown("**Selectively show labels**")
        selected = st.multiselect(
            "Labels to display",
            options=LABEL_KEYS,
            format_func=lambda key: LABEL_CATALOG[key],
            default=st.session_state.visible_labels_sel,
            help="Pick one or more labels to display while the master label "
                 "toggle is off. Dimension labels (l_h, l_t) additionally "
                 "require 'Show dimension lines' to be on.",
        )
        st.session_state.visible_labels_sel = list(selected)
        visible_labels = set(selected)
        if not visible_labels:
            st.caption("No labels selected — the schematic is fully clean.")
    st.session_state.visible_labels = visible_labels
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

    # ---- Scientific Visualisation Studio ----
    st.markdown("---")
    st.markdown("## 🧪 Scientific Visualisation Studio")
    st.session_state.visual_profile = st.selectbox(
        "Visualisation profile",
        ["Interactive", "Presentation", "Publication"],
        index=["Interactive", "Presentation", "Publication"].index(
            st.session_state.visual_profile),
        help="Profiles set sensible defaults; all typography remains independently adjustable.",
    )
    _ui_profile_values = {
        "Interactive": {
            "title_font_size": 20, "axis_title_font_size": 16,
            "tick_font_size": 12, "annotation_font_size": 13,
            "dimension_font_size": 12, "material_font_size": 12,
            "legend_font_size": 11, "colorbar_font_size": 10,
            "subplot_font_size": 16, "line_width": 2.0,
        },
        "Presentation": {
            "title_font_size": 26, "axis_title_font_size": 21,
            "tick_font_size": 16, "annotation_font_size": 18,
            "dimension_font_size": 16, "material_font_size": 16,
            "legend_font_size": 15, "colorbar_font_size": 14,
            "subplot_font_size": 21, "line_width": 2.8,
        },
        "Publication": {
            "title_font_size": 24, "axis_title_font_size": 20,
            "tick_font_size": 16, "annotation_font_size": 18,
            "dimension_font_size": 16, "material_font_size": 16,
            "legend_font_size": 15, "colorbar_font_size": 14,
            "subplot_font_size": 20, "line_width": 2.8,
        },
    }
    if st.session_state.get("_applied_profile") != st.session_state.visual_profile:
        for _profile_key, _profile_value in _ui_profile_values[
            st.session_state.visual_profile
        ].items():
            st.session_state[_profile_key] = _profile_value
            if _profile_key != "line_width":
                st.session_state[f"ui_{_profile_key}"] = _profile_value
        st.session_state["_applied_profile"] = st.session_state.visual_profile
    st.session_state.font_family = st.selectbox(
        "Font family",
        ["Arial", "Helvetica", "Times New Roman", "Georgia",
         "Computer Modern", "DejaVu Sans"],
        index=["Arial", "Helvetica", "Times New Roman", "Georgia",
               "Computer Modern", "DejaVu Sans"].index(st.session_state.font_family),
    )

    with st.expander("Typography — independent controls", expanded=True):
        font_controls = [
            ("title_font_size", "Figure title", 12, 36),
            ("axis_title_font_size", "Axis titles", 10, 30),
            ("tick_font_size", "Axis tick labels", 8, 26),
            ("annotation_font_size", "Main annotations", 8, 30),
            ("dimension_font_size", "Dimension labels", 8, 28),
            ("material_font_size", "Material labels", 8, 28),
            ("legend_font_size", "Legend", 8, 26),
            ("colorbar_font_size", "Colour-bar labels", 8, 24),
            ("subplot_font_size", "Panel / subplot titles", 10, 30),
        ]
        for key, label, low, high in font_controls:
            st.session_state[key] = st.slider(
                label, low, high, int(st.session_state[key]), 1, key=f"ui_{key}"
            )
        st.session_state.line_width = st.slider(
            "Plot line width", 0.8, 5.0, float(st.session_state.line_width), 0.2
        )

    with st.expander("Annotations and 3D geometry", expanded=False):
        st.session_state.annotation_mode = st.selectbox(
            "Annotation placement",
            ["Geometry anchored", "External callouts", "Numbered annotations"],
            index=["Geometry anchored", "External callouts", "Numbered annotations"].index(
                st.session_state.annotation_mode),
        )
        st.session_state.camera_preset = st.selectbox(
            "3D camera preset",
            ["Isometric", "Front", "Top", "Side"],
            index=["Isometric", "Front", "Top", "Side"].index(
                st.session_state.camera_preset),
        )
        st.session_state.camera_projection = st.selectbox(
            "Camera projection", ["orthographic", "perspective"],
            index=["orthographic", "perspective"].index(
                st.session_state.camera_projection),
        )
        st.session_state.annotation_offset_x = st.slider(
            "3D label offset — X", 0.2, 3.0,
            float(st.session_state.get("annotation_offset_x", 1.0)), 0.1
        )
        st.session_state.annotation_offset_y = st.slider(
            "3D label offset — Y", 0.2, 3.0,
            float(st.session_state.get("annotation_offset_y", 0.8)), 0.1
        )
        st.session_state.annotation_offset_z = st.slider(
            "3D label offset — Z", 0.1, 2.0,
            float(st.session_state.get("annotation_offset_z", 0.4)), 0.1
        )

    with st.expander("2D panel arrangement", expanded=False):
        st.session_state.show_panel_labels = st.checkbox(
            "Show panel labels (a), (b), (c)",
            value=st.session_state.show_panel_labels,
        )
        st.session_state.panel_layout = st.radio(
            "LED / AED / VED layout", ["Vertical", "Horizontal"],
            index=["Vertical", "Horizontal"].index(st.session_state.panel_layout),
            horizontal=True,
        )

    st.markdown("---")
    st.markdown("### 📤 Publication export")
    st.session_state.figure_width_mm = st.number_input(
        "Figure width (mm)", min_value=50.0, max_value=400.0,
        value=float(st.session_state.figure_width_mm), step=5.0,
    )
    st.session_state.figure_height_mm = st.number_input(
        "Figure height (mm)", min_value=40.0, max_value=400.0,
        value=float(st.session_state.figure_height_mm), step=5.0,
    )
    st.session_state.export_dpi = st.selectbox(
        "Raster resolution (DPI)", [300, 600, 1200],
        index=[300, 600, 1200].index(st.session_state.export_dpi),
    )
    st.session_state.export_background = st.selectbox(
        "Export background", ["White", "Transparent"],
        index=["White", "Transparent"].index(st.session_state.export_background),
    )

    st.markdown("---")
    st.markdown(
        '<div class="sidebar-info">All controls apply live. Toggle the labels '
        "off for a clean schematic, on for an annotated engineering drawing.</div>",
        unsafe_allow_html=True,
    )

# ============================================================
# CENTRAL PUBLICATION STYLE / CAMERA CONFIGURATION
# ============================================================
_PROFILE_DEFAULTS = {
    "Interactive": dict(title=20, axis=16, tick=12, annotation=13,
                        dimension=12, material=12, legend=11, colorbar=10,
                        subplot=16, line=2.0),
    "Presentation": dict(title=26, axis=21, tick=16, annotation=18,
                         dimension=16, material=16, legend=15, colorbar=14,
                         subplot=21, line=2.8),
    "Publication": dict(title=24, axis=20, tick=16, annotation=18,
                        dimension=16, material=16, legend=15, colorbar=14,
                        subplot=20, line=2.8),
}
_profile = _PROFILE_DEFAULTS[st.session_state.visual_profile]
FONT_FAMILY = st.session_state.font_family
FONT_COLOR = "#202124" if st.session_state.visual_profile == "Publication" else "#263238"
CAMERA_EYES = {
    "Isometric": dict(x=1.7, y=-1.7, z=1.15),
    "Front": dict(x=2.4, y=0.01, z=0.55),
    "Top": dict(x=0.01, y=0.01, z=2.6),
    "Side": dict(x=0.01, y=-2.6, z=0.55),
}
CAMERA_CONFIG = dict(
    eye=CAMERA_EYES[st.session_state.camera_preset],
    projection=dict(type=st.session_state.camera_projection),
)
PLOT_STYLE = {
    "title_size": st.session_state.title_font_size,
    "axis_title_size": st.session_state.axis_title_font_size,
    "tick_size": st.session_state.tick_font_size,
    "annotation_size": st.session_state.annotation_font_size,
    "dimension_size": st.session_state.dimension_font_size,
    "material_size": st.session_state.material_font_size,
    "legend_size": st.session_state.legend_font_size,
    "colorbar_size": st.session_state.colorbar_font_size,
    "subplot_size": st.session_state.subplot_font_size,
    "line_width": st.session_state.line_width,
}
# Store every displayed figure for the publication export manager.
FIGURES = {}

def apply_publication_style(fig, height=None):
    """Apply consistent typography, contrast, axes and margins to 2D/3D figures."""
    bg = "#FFFFFF"
    fig.update_layout(
        template="plotly_white",
        font=dict(family=FONT_FAMILY, size=PLOT_STYLE["tick_size"], color=FONT_COLOR),
        title_font=dict(family=FONT_FAMILY, size=PLOT_STYLE["title_size"],
                        color=FONT_COLOR),
        paper_bgcolor=bg,
        plot_bgcolor=bg,
        legend=dict(font=dict(family=FONT_FAMILY, size=PLOT_STYLE["legend_size"],
                              color=FONT_COLOR)),
        margin=dict(l=78, r=58, t=76, b=68),
    )
    if height is not None:
        fig.update_layout(height=height)
    fig.update_xaxes(
        title_font=dict(family=FONT_FAMILY, size=PLOT_STYLE["axis_title_size"],
                        color=FONT_COLOR),
        tickfont=dict(family=FONT_FAMILY, size=PLOT_STYLE["tick_size"],
                      color=FONT_COLOR),
        showline=True, linewidth=1.3, linecolor="#343A40",
        showgrid=True, gridcolor="#E6E9ED", gridwidth=0.7,
        ticks="outside", tickwidth=1.2, tickcolor="#343A40",
        zeroline=False,
    )
    fig.update_yaxes(
        title_font=dict(family=FONT_FAMILY, size=PLOT_STYLE["axis_title_size"],
                        color=FONT_COLOR),
        tickfont=dict(family=FONT_FAMILY, size=PLOT_STYLE["tick_size"],
                      color=FONT_COLOR),
        showline=True, linewidth=1.3, linecolor="#343A40",
        showgrid=True, gridcolor="#E6E9ED", gridwidth=0.7,
        ticks="outside", tickwidth=1.2, tickcolor="#343A40",
        zeroline=False,
    )
    # Apply independent scene typography and a reproducible camera to every 3D scene.
    fig.update_scenes(
        camera=CAMERA_CONFIG,
        xaxis_title_font=dict(family=FONT_FAMILY, size=PLOT_STYLE["axis_title_size"]),
        yaxis_title_font=dict(family=FONT_FAMILY, size=PLOT_STYLE["axis_title_size"]),
        zaxis_title_font=dict(family=FONT_FAMILY, size=PLOT_STYLE["axis_title_size"]),
        xaxis_tickfont=dict(family=FONT_FAMILY, size=PLOT_STYLE["tick_size"]),
        yaxis_tickfont=dict(family=FONT_FAMILY, size=PLOT_STYLE["tick_size"]),
        zaxis_tickfont=dict(family=FONT_FAMILY, size=PLOT_STYLE["tick_size"]),
        aspectmode="manual",
        aspectratio=dict(x=1.35, y=1.05, z=0.72),
        bgcolor="#FFFFFF",
    )
    # Increase subplot-title readability without changing data labels.
    for ann in fig.layout.annotations:
        if ann.text and ("Linear Energy" in ann.text or "Areal Energy" in ann.text
                         or "Volumetric Energy" in ann.text
                         or "LED (" in ann.text or "AED (" in ann.text
                         or "VED (" in ann.text):
            ann.font = dict(family=FONT_FAMILY, size=PLOT_STYLE["subplot_size"],
                            color=FONT_COLOR)
    return fig


def apply_annotation_engine(fig):
    """Place 3D text labels and optionally draw leader lines to their anchors."""
    mode = st.session_state.annotation_mode
    if mode == "Geometry anchored":
        return fig

    if mode == "External callouts":
        dx = st.session_state.annotation_offset_x
        dy = st.session_state.annotation_offset_y
        dz = st.session_state.annotation_offset_z
        leader_traces = []
        label_index = 0
        for trace in list(fig.data):
            if getattr(trace, "type", None) != "scatter3d":
                continue
            trace_mode = str(getattr(trace, "mode", "") or "")
            text_values = getattr(trace, "text", None)
            if "text" not in trace_mode or text_values is None:
                continue
            xs = list(trace.x) if trace.x is not None else []
            ys = list(trace.y) if trace.y is not None else []
            zs = list(trace.z) if trace.z is not None else []
            if not xs or not ys or not zs:
                continue
            new_x, new_y, new_z = [], [], []
            for x0, y0, z0 in zip(xs, ys, zs):
                if x0 is None or y0 is None or z0 is None:
                    new_x.append(x0); new_y.append(y0); new_z.append(z0)
                    continue
                # Alternate offsets to reduce label collisions in dense scenes.
                sign = 1 if label_index % 2 == 0 else -1
                x1 = x0 + sign * dx
                y1 = y0 + (dy if label_index % 3 else -dy)
                z1 = z0 + dz
                leader_traces.append(go.Scatter3d(
                    x=[x0, x1], y=[y0, y1], z=[z0, z1],
                    mode="lines",
                    line=dict(color="#4B5563", width=2, dash="dot"),
                    showlegend=False, hoverinfo="skip",
                ))
                new_x.append(x1); new_y.append(y1); new_z.append(z1)
                label_index += 1
            trace.x, trace.y, trace.z = new_x, new_y, new_z
        for leader in leader_traces:
            fig.add_trace(leader)

    elif mode == "Numbered annotations":
        # Retain the scientific label text while prefixing a numbered callout
        # marker; this keeps the annotation tied to its source feature.
        number = 1
        for trace in fig.data:
            if getattr(trace, "type", None) == "scatter3d" and "text" in str(trace.mode):
                if trace.text:
                    trace.text = [f"({number}) {value}" for value in trace.text]
                    number += len(trace.text)

    # Improve 2D annotation contrast without obscuring plotted data.
    for ann in fig.layout.annotations:
        if ann.text:
            ann.bgcolor = "rgba(255,255,255,0.88)"
            ann.bordercolor = "rgba(100,116,139,0.35)"
            ann.borderwidth = 0.5
            ann.borderpad = 3
    return fig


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
# Resolved per-label visibility: all labels when the master toggle is on,
# otherwise the user's multiselect selection. Schematic functions read this
# set instead of the boolean show_labels flag.
visible_labels = st.session_state.get("visible_labels", set(LABEL_KEYS))

# ============================================================
# SCHEMATIC — 2D CLASSIC (Top + Side)
# ============================================================
def create_schematic_2d(P, v, h_um, t_um, visible_labels, show_dims,
                        show_legend, n_tracks, colorscale):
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
            line=dict(color="#6366f1", width=PLOT_STYLE["line_width"]),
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
        if "hatch" in visible_labels:
            fig.add_annotation(
                x=10.1, y=(y1 + y2) / 2, text=f"<b>l<sub>h</sub></b>={h_um:.0f} μm",
                showarrow=False, font=dict(color="#059669", size=PLOT_STYLE["dimension_size"], family=FONT_FAMILY),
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
    if "spot" in visible_labels:
        fig.add_annotation(
            x=cx, y=cy, text=f"<b>P<sub>l</sub></b> = {P:.0f} W",
            showarrow=False, font=dict(size=PLOT_STYLE["annotation_size"], color="#991b1b", family=FONT_FAMILY),
            row=1, col=1,
        )
    if "speed" in visible_labels:
        fig.add_annotation(
            x=5, y=7.5, text=f"<b>v<sub>scan</sub></b> = {v:.0f} mm/s",
            showarrow=False, font=dict(color="#4338ca", size=PLOT_STYLE["annotation_size"], family=FONT_FAMILY),
            row=1, col=1,
        )

    # ---- SIDE VIEW ----
    t_vis = max(0.6, t_mm * 25)

    # Substrate: colour-mapped material (vertical gradient through the chosen
    # colormap) with an outline drawn on top.
    x_sub = np.linspace(0, 10, 60)
    y_sub = np.linspace(0, 3, 30)
    _Xs, Ys = np.meshgrid(x_sub, y_sub)
    z_sub = Ys / 3.0  # 0 at the bottom, 1 at the top of the substrate
    fig.add_trace(go.Heatmap(
        x=x_sub, y=y_sub, z=z_sub,
        colorscale=colorscale, zmin=0, zmax=1,
        showscale=False, opacity=0.92, hoverinfo="skip",
        name="Substrate", showlegend=show_legend,
    ), row=1, col=2)
    fig.add_trace(go.Scatter(
        x=[0, 10, 10, 0, 0], y=[0, 0, 3, 3, 0],
        mode="lines", fill="none",
        line=dict(color="#475569", width=2),
        hoverinfo="skip", showlegend=False,
    ), row=1, col=2)
    if "substrate" in visible_labels:
        fig.add_annotation(
            x=5, y=1.5, text="Substrate / Prior Layers",
            showarrow=False, font=dict(color="white", size=PLOT_STYLE["material_size"], family=FONT_FAMILY),
            row=1, col=2,
        )

    # Powder layer: colour-mapped material occupying the upper half of the
    # colormap so it is visually distinct from the substrate below it.
    y_pow = np.linspace(3, 3 + t_vis, 18)
    _Xp, Yp = np.meshgrid(x_sub, y_pow)
    z_pow = 0.5 + 0.5 * (Yp - 3) / t_vis  # 0.5 → 1.0 across the layer
    fig.add_trace(go.Heatmap(
        x=x_sub, y=y_pow, z=z_pow,
        colorscale=colorscale, zmin=0, zmax=1,
        showscale=False, opacity=0.9, hoverinfo="skip",
        name="Powder Layer", showlegend=show_legend,
    ), row=1, col=2)
    fig.add_trace(go.Scatter(
        x=[0, 10, 10, 0, 0], y=[3, 3, 3 + t_vis, 3 + t_vis, 3],
        mode="lines", fill="none",
        line=dict(color="#d97706", width=2),
        hoverinfo="skip", showlegend=False,
    ), row=1, col=2)
    if "powder" in visible_labels:
        fig.add_annotation(
            x=5, y=3 + t_vis / 2, text="Current Layer",
            showarrow=False, font=dict(color="#1e293b", size=PLOT_STYLE["material_size"], family=FONT_FAMILY),
            row=1, col=2,
        )

    # Laser ray: gradient cone built from colour-mapped polygon slices.
    beam_h = 3.5
    beam_traces = make_beam_2d(
        cx=5.0, z_source=3 + t_vis + beam_h, z_target=3 + t_vis,
        half_width_top=0.8, colorscale=colorscale, n_slices=12,
        name="Laser Beam", showlegend=show_legend,
    )
    for tr in beam_traces:
        fig.add_trace(tr, row=1, col=2)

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
        if "thickness" in visible_labels:
            fig.add_annotation(
                x=-1.3, y=3 + t_vis / 2, text=f"<b>l<sub>t</sub></b>={t_um:.0f} μm",
                showarrow=False, font=dict(color="#6d28d9", size=PLOT_STYLE["dimension_size"], family=FONT_FAMILY),
                textangle=-90, row=1, col=2,
            )

    if "power" in visible_labels:
        fig.add_annotation(
            x=5, y=3 + t_vis + beam_h + 0.4,
            text=f"<b>P<sub>l</sub></b> = {P:.0f} W",
            showarrow=False, font=dict(color="#991b1b", size=PLOT_STYLE["annotation_size"], family=FONT_FAMILY),
            row=1, col=2,
        )

    fig.update_layout(
        height=480, showlegend=show_legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="center", x=0.5, font=dict(size=PLOT_STYLE["legend_size"], family=FONT_FAMILY)),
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
def create_schematic_3d_iso(P, v, h_um, t_um, visible_labels, show_dims,
                            show_legend, n_tracks, colorscale):
    t_mm = t_um / 1000.0
    t_vis = max(0.4, t_mm * 12)

    fig = go.Figure()

    # Substrate: colour-mapped block occupying the lower half of the colormap.
    fig.add_trace(mesh_box(0, 10, 0, 8, -1.0, 0, colorscale=colorscale,
                           opacity=0.72, name="Substrate",
                           showlegend=show_legend,
                           intensity_lo=0.0, intensity_hi=0.45))
    # Powder layer: colour-mapped slab occupying the upper half of the colormap
    # so it is visually distinct from the substrate beneath it.
    fig.add_trace(mesh_box(0, 10, 0, 8, 0, t_vis, colorscale=colorscale,
                           opacity=0.55, name="Powder Layer",
                           showlegend=show_legend,
                           intensity_lo=0.45, intensity_hi=1.0))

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
        if "hatch" in visible_labels:
            fig.add_trace(go.Scatter3d(
                x=[11], y=[(y1 + y2) / 2], z=[t_vis + 0.02],
                mode="text", text=[f"l<sub>h</sub> = {h_um:.0f} μm"],
                textfont=dict(color="#059669", size=PLOT_STYLE["dimension_size"], family=FONT_FAMILY), showlegend=False,
            ))

    # Laser spot (colour-mapped sphere) and gradient ray
    cx, cy = 5.0, y_tracks[len(y_tracks) // 2]
    fig.add_trace(make_sphere(cx, cy, t_vis + 0.4, 0.4, colorscale,
                              name="Laser Spot", showscale=False))
    fig.add_trace(make_beam(
        cx, cy, z_source=t_vis + 3.2, z_target=t_vis + 0.4,
        colorscale=colorscale, name="Laser Beam", showlegend=show_legend,
    ))

    # Text labels
    if "speed" in visible_labels:
        fig.add_trace(go.Scatter3d(
            x=[5], y=[7.8], z=[t_vis + 0.5],
            mode="text", text=[f"v<sub>scan</sub> = {v:.0f} mm/s"],
            textfont=dict(color="#4338ca", size=PLOT_STYLE["annotation_size"], family=FONT_FAMILY), showlegend=False,
        ))
    if "power" in visible_labels:
        fig.add_trace(go.Scatter3d(
            x=[cx + 1.5], y=[cy], z=[t_vis + 0.4],
            mode="text", text=[f"P<sub>l</sub> = {P:.0f} W"],
            textfont=dict(color="#991b1b", size=PLOT_STYLE["annotation_size"], family=FONT_FAMILY), showlegend=False,
        ))
    if "substrate" in visible_labels:
        fig.add_trace(go.Scatter3d(
            x=[5], y=[4], z=[-0.7],
            mode="text", text=["Substrate / Prior Layers"],
            textfont=dict(color="#f1f5f9", size=PLOT_STYLE["material_size"], family=FONT_FAMILY), showlegend=False,
        ))
    if "powder" in visible_labels:
        fig.add_trace(go.Scatter3d(
            x=[0.5], y=[4], z=[t_vis / 2],
            mode="text", text=["Current Powder Layer"],
            textfont=dict(color="#1e293b", size=PLOT_STYLE["material_size"], family=FONT_FAMILY), showlegend=False,
        ))

    # Layer-thickness dimension on the left
    if show_dims:
        fig.add_trace(go.Scatter3d(
            x=[-0.5, -0.5], y=[4, 4], z=[0, t_vis],
            mode="lines", line=dict(color="#7c3aed", width=4),
            showlegend=False,
        ))
        if "thickness" in visible_labels:
            fig.add_trace(go.Scatter3d(
                x=[-1.5], y=[4], z=[t_vis / 2],
                mode="text", text=[f"l<sub>t</sub> = {t_um:.0f} μm"],
                textfont=dict(color="#6d28d9", size=PLOT_STYLE["dimension_size"], family=FONT_FAMILY), showlegend=False,
            ))

    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False, range=[-3, 13]),
            yaxis=dict(visible=False, range=[-2, 10]),
            zaxis=dict(visible=False, range=[-1.5, 5]),
            camera=CAMERA_CONFIG,
            aspectmode="data",
        ),
        height=560, showlegend=show_legend,
        margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="center", x=0.5, font=dict(size=PLOT_STYLE["legend_size"], family=FONT_FAMILY)),
    )
    return fig

# ============================================================
# SCHEMATIC — 3D EXPLODED MULTI-LAYER
# ============================================================
def create_schematic_3d_exploded(P, v, h_um, t_um, visible_labels, show_dims,
                                 show_legend, n_tracks, colorscale):
    t_mm = t_um / 1000.0
    t_vis = max(0.4, t_mm * 10)
    gap = 0.9

    fig = go.Figure()

    # Substrate: colour-mapped, lower portion of the colormap.
    fig.add_trace(mesh_box(0, 10, 0, 8, 0, 1.0, colorscale=colorscale,
                           opacity=0.72, name="Substrate",
                           showlegend=show_legend,
                           intensity_lo=0.0, intensity_hi=0.35))

    n_layers = 4
    top_z0 = 1.0 + gap + (n_layers - 1) * (t_vis + gap)
    top_z1 = top_z0 + t_vis

    # Each deposited layer maps to its own sub-range of the colormap so the
    # stack reads as a colour-mapped gradient from bottom (dim) to top (bright).
    layer_span = (0.35, 1.0)
    for li in range(n_layers):
        z0 = 1.0 + gap + li * (t_vis + gap)
        z1 = z0 + t_vis
        opacity = 0.45 + 0.10 * (n_layers - li)
        layer_num = n_layers - li
        i_lo = layer_span[0] + (li / n_layers) * (layer_span[1] - layer_span[0])
        i_hi = layer_span[0] + ((li + 1) / n_layers) * (layer_span[1] - layer_span[0])
        fig.add_trace(mesh_box(
            0, 10, 0, 8, z0, z1, colorscale=colorscale, opacity=opacity,
            name=f"Layer {layer_num}", showlegend=show_legend,
            intensity_lo=i_lo, intensity_hi=i_hi,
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
        if "layers" in visible_labels:
            fig.add_trace(go.Scatter3d(
                x=[0.5], y=[4], z=[(z0 + z1) / 2],
                mode="text", text=[f"Layer {layer_num}"],
                textfont=dict(color="#1e293b", size=PLOT_STYLE["material_size"], family=FONT_FAMILY), showlegend=False,
            ))

    # Laser on the top layer: colour-mapped spot + gradient ray
    cx, cy = 5.0, 4.0
    fig.add_trace(make_sphere(cx, cy, top_z1 + 0.4, 0.4, colorscale,
                              name="Laser Spot", showscale=False))
    fig.add_trace(make_beam(
        cx, cy, z_source=top_z1 + 3.7, z_target=top_z1 + 0.4,
        colorscale=colorscale, name="Laser Beam", showlegend=show_legend,
    ))

    if "power" in visible_labels:
        fig.add_trace(go.Scatter3d(
            x=[cx + 1.5], y=[cy], z=[top_z1 + 0.4],
            mode="text", text=[f"P<sub>l</sub> = {P:.0f} W"],
            textfont=dict(color="#991b1b", size=PLOT_STYLE["annotation_size"], family=FONT_FAMILY), showlegend=False,
        ))
    if "speed" in visible_labels:
        fig.add_trace(go.Scatter3d(
            x=[5], y=[7.8], z=[top_z1 + 0.3],
            mode="text", text=[f"v<sub>scan</sub> = {v:.0f} mm/s"],
            textfont=dict(color="#4338ca", size=PLOT_STYLE["annotation_size"], family=FONT_FAMILY), showlegend=False,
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
        if "thickness" in visible_labels:
            fig.add_trace(go.Scatter3d(
                x=[dim_x - 0.5], y=[4], z=[(z0 + z1) / 2],
                mode="text", text=[f"l<sub>t</sub> = {t_um:.0f} μm"],
                textfont=dict(color="#6d28d9", size=PLOT_STYLE["dimension_size"], family=FONT_FAMILY), showlegend=False,
            ))

    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False, range=[-3, 13]),
            yaxis=dict(visible=False, range=[-2, 10]),
            zaxis=dict(visible=False),
            camera=CAMERA_CONFIG,
            aspectmode="data",
        ),
        height=560, showlegend=show_legend,
        margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="center", x=0.5, font=dict(size=PLOT_STYLE["legend_size"], family=FONT_FAMILY)),
    )
    return fig

# ============================================================
# SCHEMATIC — 3D WIREFRAME TECHNICAL
# ============================================================
def create_schematic_3d_wireframe(P, v, h_um, t_um, visible_labels, show_dims,
                                  show_legend, n_tracks, colorscale):
    t_mm = t_um / 1000.0
    t_vis = max(0.4, t_mm * 12)

    fig = go.Figure()

    # Sample distinct colours from the chosen colormap so even the wireframe
    # boxes carry the colour-map identity: substrate from the lower range,
    # powder layer from the upper range.
    substrate_color = sample_colorscale(colorscale, [0.18])[0]
    powder_color = sample_colorscale(colorscale, [0.72])[0]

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

    add_wire_box(0, 10, 0, 8, -1, 0, substrate_color, width=2,
                 name="Substrate", showlegend=show_legend)
    add_wire_box(0, 10, 0, 8, 0, t_vis, powder_color, width=2,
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

    # Wireframe sphere for the laser spot, colour-mapped by latitude so the
    # gradient sphere matches the chosen colormap.
    theta = np.linspace(0, 2 * np.pi, 24)
    phi = np.linspace(0, np.pi, 12)
    cx, cy, cz, r = 5.0, y_tracks[len(y_tracks) // 2], t_vis + 0.4, 0.4
    lat_colors = sample_colorscale(colorscale, np.linspace(1.0, 0.0, len(phi)))
    lon_color = sample_colorscale(colorscale, [0.5])[0]
    for p_idx, p in enumerate(phi):
        fig.add_trace(go.Scatter3d(
            x=cx + r * np.sin(p) * np.cos(theta),
            y=cy + r * np.sin(p) * np.sin(theta),
            z=cz + r * np.cos(p) * np.ones_like(theta),
            mode="lines", line=dict(color=lat_colors[p_idx], width=1),
            showlegend=False, hoverinfo="skip",
        ))
    for th in theta:
        fig.add_trace(go.Scatter3d(
            x=cx + r * np.sin(phi) * np.cos(th),
            y=cy + r * np.sin(phi) * np.sin(th),
            z=cz + r * np.cos(phi),
            mode="lines", line=dict(color=lon_color, width=1),
            showlegend=False, hoverinfo="skip",
        ))
    if show_legend:
        fig.add_trace(go.Scatter3d(
            x=[None], y=[None], z=[None], mode="lines",
            line=dict(color=lon_color, width=4), name="Laser Spot",
            showlegend=True,
        ))

    # Gradient laser ray (colour-mapped truncated cone)
    fig.add_trace(make_beam(
        cx, cy, z_source=cz + 2.8, z_target=cz,
        colorscale=colorscale, name="Laser Beam", showlegend=show_legend,
    ))

    if "speed" in visible_labels:
        fig.add_trace(go.Scatter3d(
            x=[5], y=[7.8], z=[t_vis + 0.5],
            mode="text", text=[f"v<sub>scan</sub> = {v:.0f} mm/s"],
            textfont=dict(color="#4338ca", size=PLOT_STYLE["annotation_size"], family=FONT_FAMILY), showlegend=False,
        ))
    if "power" in visible_labels:
        fig.add_trace(go.Scatter3d(
            x=[cx + 1.5], y=[cy], z=[cz],
            mode="text", text=[f"P<sub>l</sub> = {P:.0f} W"],
            textfont=dict(color="#991b1b", size=PLOT_STYLE["annotation_size"], family=FONT_FAMILY), showlegend=False,
        ))

    if show_dims:
        fig.add_trace(go.Scatter3d(
            x=[-0.5, -0.5], y=[4, 4], z=[0, t_vis],
            mode="lines", line=dict(color="#7c3aed", width=4),
            showlegend=False,
        ))
        if "thickness" in visible_labels:
            fig.add_trace(go.Scatter3d(
                x=[-1.5], y=[4], z=[t_vis / 2],
                mode="text", text=[f"l<sub>t</sub> = {t_um:.0f} μm"],
                textfont=dict(color="#6d28d9", size=PLOT_STYLE["dimension_size"], family=FONT_FAMILY), showlegend=False,
            ))

    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False, range=[-3, 13]),
            yaxis=dict(visible=False, range=[-2, 10]),
            zaxis=dict(visible=False, range=[-1.5, 4]),
            camera=CAMERA_CONFIG,
            aspectmode="data",
        ),
        height=560, showlegend=show_legend,
        margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="center", x=0.5, font=dict(size=PLOT_STYLE["legend_size"], family=FONT_FAMILY)),
    )
    return fig

# ============================================================
# SCHEMATIC — 3D TOP-DOWN HEATMAP
# ============================================================
def create_schematic_3d_topdown(P, v, h_um, t_um, visible_labels, show_dims,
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
                      tickfont=dict(size=PLOT_STYLE["colorbar_size"], family=FONT_FAMILY)),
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

    # Laser spot — colour sampled from the bright end of the chosen colormap
    cx, cy = 5.0, y_tracks[len(y_tracks) // 2]
    spot_color = sample_colorscale(colorscale, [0.95])[0]
    fig.add_trace(go.Scatter3d(
        x=[cx], y=[cy], z=[0.75],
        mode="markers",
        marker=dict(color=spot_color, size=14, symbol="circle",
                    line=dict(color="#ffffff", width=2)),
        name="Laser Spot", showlegend=show_legend,
    ))

    # Split the former combined annotation into individually toggleable
    # labels (power / speed / hatch), each with proper subscripts.
    label_rows = [
        ("power",     7.6, f"P<sub>l</sub> = {P:.0f} W"),
        ("speed",     7.15, f"v<sub>scan</sub> = {v:.0f} mm/s"),
        ("hatch",     6.70, f"l<sub>h</sub> = {h_um:.0f} μm"),
    ]
    for key, ly, text in label_rows:
        if key in visible_labels:
            fig.add_trace(go.Scatter3d(
                x=[5], y=[ly], z=[0.95],
                mode="text", text=[text],
                textfont=dict(color="#1e293b", size=PLOT_STYLE["annotation_size"], family=FONT_FAMILY),
                showlegend=False,
            ))

    # Top-down-ish camera (slightly tilted for 3D feel)
    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False, range=[0, 10]),
            yaxis=dict(visible=False, range=[0, 8]),
            zaxis=dict(visible=False, range=[0, 1.2]),
            camera=CAMERA_CONFIG,
            aspectmode="auto",
        ),
        height=560, showlegend=show_legend,
        margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="center", x=0.5, font=dict(size=PLOT_STYLE["legend_size"], family=FONT_FAMILY)),
    )
    return fig

# ============================================================
# SCHEMATIC DISPATCHER
# ============================================================
def create_schematic(P, v, h_um, t_um):
    style = st.session_state.sketch_style
    common = dict(
        P=P, v=v, h_um=h_um, t_um=t_um,
        visible_labels=visible_labels, show_dims=show_dims,
        show_legend=show_legend, n_tracks=n_tracks, colorscale=cs,
    )
    if style == "2d_classic":
        return create_schematic_2d(**common)
    if style == "3d_iso":
        return create_schematic_3d_iso(**common)
    if style == "3d_exploded":
        return create_schematic_3d_exploded(**common)
    if style == "3d_wireframe":
        return create_schematic_3d_wireframe(**common)
    if style == "3d_topdown":
        return create_schematic_3d_topdown(**common)
    return create_schematic_3d_iso(**common)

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
    <span class="pill">color-mapped materials & ray</span>
    <span class="pill">5 sketch styles</span>
    <span class="pill">3D figures</span>
    <span class="pill">selective labels</span></small>
</div>
""", unsafe_allow_html=True)

# ============================================================
# 1️⃣ SCHEMATIC HERO
# ============================================================
with st.container(border=True):
    st.markdown('<div class="section-title">📐 Process Schematic</div>',
                unsafe_allow_html=True)
    if show_labels:
        labels_caption = "Labels: ALL"
    elif visible_labels:
        labels_caption = (
            "Labels: selective ("
            + ", ".join(LABEL_CATALOG[k] for k in LABEL_KEYS if k in visible_labels)
            + ")"
        )
    else:
        labels_caption = "Labels: OFF"
    st.caption(
        f"Style: {style_label}  |  Color map: {cs.title()}  |  "
        f"{labels_caption}  |  "
        f"Dimensions: {'ON' if show_dims else 'OFF'}  |  "
        f"Legend: {'ON' if show_legend else 'OFF'}"
    )
    schematic_fig = create_schematic(P, v, h_um, t_um)
    schematic_fig = apply_annotation_engine(schematic_fig)
    schematic_fig = apply_publication_style(schematic_fig, height=680)
    FIGURES["Process schematic"] = schematic_fig
    st.plotly_chart(schematic_fig, use_container_width=True)
    st.caption(
        f"Annotation mode: {st.session_state.annotation_mode}. "
        "External callouts reposition 3D labels and add leader lines; offsets "
        "are adjustable in the sidebar. Numbered mode prefixes labels for compact scenes."
    )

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

    horizontal_panels = st.session_state.panel_layout == "Horizontal"
    panel_titles = ("Linear Energy Density  (J/mm)",
                    "Areal Energy Density  (J/mm²)",
                    "Volumetric Energy Density  (J/mm³)")
    if horizontal_panels:
        fig_trends = make_subplots(
            rows=1, cols=3, shared_yaxes=False, horizontal_spacing=0.10,
            subplot_titles=panel_titles,
        )
    else:
        fig_trends = make_subplots(
            rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08,
            subplot_titles=panel_titles,
        )
    for p, color in zip(powers, colors):
        led_vals = p / scan_speeds
        aed_vals = p / (scan_speeds * h_mm)
        ved_vals = p / (scan_speeds * h_mm * t_mm)
        fig_trends.add_trace(go.Scatter(
            x=scan_speeds, y=led_vals, mode="lines", name=f"{p} W",
            line=dict(color=color, width=PLOT_STYLE["line_width"]), legendgroup=str(p),
            showlegend=True,
            hovertemplate="%{x:.0f} mm/s<br>%{y:.4f} J/mm<extra></extra>",
        ), row=(1 if horizontal_panels else 1), col=(1 if horizontal_panels else 1))
        fig_trends.add_trace(go.Scatter(
            x=scan_speeds, y=aed_vals, mode="lines", name=f"{p} W",
            line=dict(color=color, width=PLOT_STYLE["line_width"], dash="dash"),
            legendgroup=str(p), showlegend=False,
            hovertemplate="%{x:.0f} mm/s<br>%{y:.4f} J/mm²<extra></extra>",
        ), row=(1 if horizontal_panels else 2), col=(2 if horizontal_panels else 1))
        fig_trends.add_trace(go.Scatter(
            x=scan_speeds, y=ved_vals, mode="lines", name=f"{p} W",
            line=dict(color=color, width=PLOT_STYLE["line_width"], dash="dot"),
            legendgroup=str(p), showlegend=False,
            hovertemplate="%{x:.0f} mm/s<br>%{y:.4f} J/mm³<extra></extra>",
        ), row=(1 if horizontal_panels else 3), col=(3 if horizontal_panels else 1))
    if horizontal_panels:
        for c in [1, 2, 3]:
            fig_trends.add_vline(x=v, line=dict(color="#30343B", width=1.5, dash="dot"),
                                 row=1, col=c)
            fig_trends.update_xaxes(title_text="Scanning Speed (mm/s)", row=1, col=c)
        trends_height = 520
    else:
        for r in [1, 2, 3]:
            fig_trends.add_vline(x=v, line=dict(color="#30343B", width=1.5, dash="dot"),
                                 row=r, col=1)
        fig_trends.update_xaxes(title_text="Scanning Speed (mm/s)", row=3, col=1)
        trends_height = 780
    if st.session_state.show_panel_labels:
        if horizontal_panels:
            panel_positions = [(0.01, 1.03), (0.35, 1.03), (0.69, 1.03)]
        else:
            panel_positions = [(0.01, 0.99), (0.01, 0.65), (0.01, 0.31)]
        for label, (px, py) in zip(["(a)", "(b)", "(c)"], panel_positions):
            fig_trends.add_annotation(
                x=px, y=py, xref="paper", yref="paper", text=f"<b>{label}</b>",
                showarrow=False, font=dict(family=FONT_FAMILY,
                    size=PLOT_STYLE["subplot_size"], color="#202124"),
                bgcolor="rgba(255,255,255,0.9)", bordercolor="#CBD5E1",
                borderwidth=0.6, borderpad=3,
            )
    fig_trends.update_layout(
        height=trends_height, template="plotly_white", hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1, title="Laser Power"),
    )
    apply_publication_style(fig_trends, height=trends_height)
    FIGURES["2D energy-density trends"] = fig_trends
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
                      labelfont=dict(size=PLOT_STYLE["tick_size"], color="#FFFFFF", family=FONT_FAMILY)),
        colorbar=dict(title=dict(text="VED (J/mm³)", side="right"),
                      tickfont=dict(size=PLOT_STYLE["colorbar_size"], family=FONT_FAMILY)),
        hovertemplate=("Power: %{x:.0f} W<br>Speed: %{y:.0f} mm/s<br>"
                       "VED: %{z:.2f} J/mm³<extra></extra>"),
    ))
    fig2.add_trace(go.Scatter(
        x=[P], y=[v], mode="markers+text",
        marker=dict(color="white", size=14, symbol="x",
                    line=dict(color="black", width=2)),
        text=["Current"], textposition="top center",
        textfont=dict(family=FONT_FAMILY, size=PLOT_STYLE["annotation_size"],
                      color="#202124"),
        name="Current Setting",
    ))
    fig2.update_layout(
        xaxis_title="Laser Power (W)", yaxis_title="Scan Speed (mm/s)",
        height=550, template="plotly_white",
    )
    apply_publication_style(fig2, height=620)
    FIGURES["2D VED process window"] = fig2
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
                      tickfont=dict(size=PLOT_STYLE["colorbar_size"], family=FONT_FAMILY)),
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
        text=["Current"], textposition="top center",
        textfont=dict(family=FONT_FAMILY, size=PLOT_STYLE["annotation_size"],
                      color="#202124"),
        name="Current Setting",
    ))
    fig3.update_layout(
        scene=dict(
            xaxis=dict(title=dict(text="Laser Power (W)")),
            yaxis=dict(title=dict(text="Scan Speed (mm/s)")),
            zaxis=dict(title=dict(text="VED (J/mm³)")),
            camera=CAMERA_CONFIG,
        ),
        height=600, template="plotly_white",
    )
    apply_annotation_engine(fig3)
    apply_publication_style(fig3, height=680)
    FIGURES["3D VED surface"] = fig3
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
        colorbar=dict(title=dict(text="Value"), tickfont=dict(size=PLOT_STYLE["colorbar_size"], family=FONT_FAMILY),
                      x=1.02),
        hovertemplate=("P: %{x:.0f}<br>v: %{y:.0f}<br>VED: %{z:.3f}"
                       "<extra></extra>"),
    ), row=1, col=3)
    if st.session_state.show_panel_labels:
        for label, px in zip(["(a)", "(b)", "(c)"], [0.01, 0.35, 0.69]):
            fig4.add_annotation(
                x=px, y=1.04, xref="paper", yref="paper", text=f"<b>{label}</b>",
                showarrow=False, font=dict(family=FONT_FAMILY,
                    size=PLOT_STYLE["subplot_size"], color="#202124"),
                bgcolor="rgba(255,255,255,0.9)", bordercolor="#CBD5E1",
                borderwidth=0.6, borderpad=3,
            )
    fig4.update_layout(
        height=520, template="plotly_white",
        margin=dict(l=0, r=20, t=40, b=0),
    )
    apply_publication_style(fig4, height=620)
    FIGURES["3D multi-metric surfaces"] = fig4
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
            "visible_labels": sorted(list(visible_labels)),
            "show_dimensions": show_dims,
            "show_legend": show_legend,
            "n_scan_tracks": n_tracks,
            "prefer_3d": st.session_state.prefer_3d,
            "color_mapped_materials": True,
            "color_mapped_laser_ray": True,
            "profile": st.session_state.visual_profile,
            "font_family": FONT_FAMILY,
            "typography": PLOT_STYLE,
            "camera_preset": st.session_state.camera_preset,
            "camera_projection": st.session_state.camera_projection,
            "annotation_mode": st.session_state.annotation_mode,
            "panel_layout": st.session_state.panel_layout,
            "show_panel_labels": st.session_state.show_panel_labels,
            "figure_dimensions_mm": [
                st.session_state.figure_width_mm,
                st.session_state.figure_height_mm,
            ],
            "export_dpi": st.session_state.export_dpi,
        },
        "material_context": "AlSiMg1.4Zr alloy (reference)",
    }
    st.download_button(
        label="📥 Export Results (JSON)",
        data=json.dumps(export_data, indent=2),
        file_name=f"laser_energy_{P:.0f}W_{v:.0f}mms.json",
        mime="application/json", use_container_width=True,
    )

    st.markdown("### 🖼️ Figure export manager")
    export_figure_name = st.selectbox(
        "Figure to export", list(FIGURES.keys()), key="export_figure_choice"
    )
    export_format = st.selectbox(
        "File format", ["SVG", "PDF", "PNG", "TIFF"], key="export_format_choice"
    )
    st.caption(
        f"Output canvas: {st.session_state.figure_width_mm:.0f} × "
        f"{st.session_state.figure_height_mm:.0f} mm · "
        f"{st.session_state.export_dpi} DPI for raster formats. "
        "SVG/PDF are vector formats; complex 3D surface rendering may contain raster elements."
    )
    if st.button("Prepare publication figure", use_container_width=True):
        try:
            target_fig = FIGURES[export_figure_name]
            px_per_mm = st.session_state.export_dpi / 25.4
            out_width = int(st.session_state.figure_width_mm * px_per_mm)
            out_height = int(st.session_state.figure_height_mm * px_per_mm)
            transparent = st.session_state.export_background == "Transparent"
            fmt = export_format.lower()
            if fmt == "tiff":
                png_bytes = target_fig.to_image(
                    format="png", width=out_width, height=out_height,
                    scale=1, engine="kaleido", validate=True,
                )
                from PIL import Image
                raster = Image.open(BytesIO(png_bytes)).convert("RGB")
                tiff_buffer = BytesIO()
                raster.save(tiff_buffer, format="TIFF",
                            dpi=(st.session_state.export_dpi,
                                 st.session_state.export_dpi),
                            compression="tiff_lzw")
                export_payload = tiff_buffer.getvalue()
                export_mime = "image/tiff"
                export_suffix = "tiff"
            else:
                export_payload = target_fig.to_image(
                    format=fmt, width=out_width, height=out_height,
                    scale=1, engine="kaleido",
                    **({"transparent": True} if transparent and fmt in ("png", "svg") else {}),
                )
                export_mime = {
                    "svg": "image/svg+xml", "pdf": "application/pdf",
                    "png": "image/png",
                }[fmt]
                export_suffix = fmt
            st.download_button(
                "⬇️ Download prepared figure",
                data=export_payload,
                file_name=f"{export_figure_name.lower().replace(' ', '_')}.{export_suffix}",
                mime=export_mime,
                use_container_width=True,
                key="download_publication_figure",
            )
            st.success("Figure rendered successfully.")
        except Exception as exc:
            st.error(
                "Figure export could not be rendered. Install/upgrade Kaleido "
                "and, for TIFF, Pillow: `pip install -U kaleido pillow`. "
                f"Renderer detail: {exc}"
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
