"""
Laser Heat Source Visualization Toolkit  —  Tabs + Multi-panel view
==================================================================
* Tab 1  Visualization  -> multi-panel grid (one 3D scene per selected model)
                           + optional summed surface (element-wise SigmaQ)
                           + formulae + image export (PNG/JPG/SVG/PDF)
* Tab 2  Customization  -> palette, layout, scale and per-model parameters

All compute functions use a unified make_grid(200) so every Q array shares the
same shape and can be overlaid / summed element-wise.

Run with:
    streamlit run Laser_Heat_Source_Visualization.py

Models in the palette:
    Gaussian, Super Gaussian (Flat Top), Ring, Bessel, Double Ellipsoid, Torus
    Gaussian (Real), Super Gaussian (Real), Ring (Real), Bessel (Real)
"""

import io
import math

import matplotlib
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['figure.dpi'] = 100

# --------------------------------------------------------------------------- #
#  Constants
# --------------------------------------------------------------------------- #
CMAPS = [
    'balance', 'bluered', 'hsv', 'jet', 'picnic', 'portland',
    'rainbow', 'rdylbu_r', 'spectral_r', 'turbo',
]

PALETTE = [
    'Gaussian', 'Super Gaussian (Flat Top)', 'Ring', 'Bessel',
    'Double Ellipsoid', 'Torus',
    'Gaussian (Real)', 'Super Gaussian (Real)', 'Ring (Real)', 'Bessel (Real)',
]

TITLES = {k: k for k in PALETTE}

# Distinct colorscales for the per-trace overlay (kept for compatibility).
OVERLAY_CMAPS = [
    'Viridis', 'Plasma', 'Cividis', 'Inferno', 'Magma',
    'Turbo', 'Jet', 'Portland', 'Picnic', 'RdBu',
]


# --------------------------------------------------------------------------- #
#  Grid + figure helpers
# --------------------------------------------------------------------------- #
def make_grid(n=200):
    x = np.linspace(-100e-6, 100e-6, n)
    y = np.linspace(-100e-6, 100e-6, n)
    return np.meshgrid(x, y)


def build_comparison_fig(
    model_Q,
    models_per_row=3,
    shared_scale=True,
    show_axes=True,
    show_colorbar=True,
    show_grid=True,
    show_titles=True,
    compact=False,
    eye=None,
):
    """
    Arrange each selected heat-source model in its own 3D scene.

    shared_scale=True  -> one common colour and z-axis range for all panels
                          (quantitative comparison of absolute intensity).
    shared_scale=False -> each panel autoscaled to its own shape.
    show_grid=False    -> hides the background panes and grid lines.
    show_titles=False  -> hides the per-panel model-name titles.
    compact=True       -> tight spacing + minimal margins so panels sit close
                          together in exported PNG/JPG/SVG/PDF images.
    """
    if not model_Q:
        return go.Figure()

    if eye is None:
        eye = dict(x=1.5, y=1.5, z=1.5)

    n_models = len(model_Q)
    cols = min(max(1, int(models_per_row)), n_models)
    rows = math.ceil(n_models / cols)

    titles = ([TITLES[name] for name in model_Q]
              if show_titles else [""] * n_models)

    # Spacing: compact brings panels flush; titles need a little vertical room.
    h_sp = 0.0 if compact else 0.035
    if show_titles:
        v_sp = 0.03 if compact else 0.09
    else:
        v_sp = 0.0 if compact else 0.03

    fig = make_subplots(
        rows=rows,
        cols=cols,
        specs=[[{"type": "surface"} for _ in range(cols)] for _ in range(rows)],
        subplot_titles=titles,
        horizontal_spacing=h_sp,
        vertical_spacing=v_sp,
    )

    if shared_scale:
        z_min = min(float(np.nanmin(Q)) for Q, _, _ in model_Q.values())
        z_max = max(float(np.nanmax(Q)) for Q, _, _ in model_Q.values())
        if np.isclose(z_min, z_max):
            z_max = z_min + 1.0
    else:
        z_min = z_max = None

    # Axis background / grid styling.
    if show_grid:
        axis_common = dict(
            showbackground=True,
            backgroundcolor="rgba(245,245,245,0.35)",
            gridcolor="rgba(120,120,120,0.25)",
            zerolinecolor="rgba(120,120,120,0.35)",
        )
    else:
        axis_common = dict(
            showbackground=False,
            showgrid=False,
            zeroline=False,
        )

    for index, (name, (Q, x, y)) in enumerate(model_Q.items()):
        row = index // cols + 1
        col = index % cols + 1

        surface_args = dict(
            x=x,
            y=y,
            z=Q,
            name=TITLES[name],
            colorscale="Turbo",
            showscale=False,
            showlegend=False,
            hovertemplate=(
                "X: %{x:.2e} m<br>"
                "Y: %{y:.2e} m<br>"
                "Q: %{z:.3e} W/m^2"
                f"<extra>{TITLES[name]}</extra>"
            ),
        )
        if shared_scale:
            surface_args.update(cmin=z_min, cmax=z_max)

        fig.add_trace(go.Surface(**surface_args), row=row, col=col)

        scene_name = "scene" if index == 0 else f"scene{index + 1}"
        fig.update_layout(**{
            scene_name: dict(
                xaxis=dict(
                    title="X (m)" if show_axes else "",
                    showticklabels=show_axes,
                    **axis_common,
                ),
                yaxis=dict(
                    title="Y (m)" if show_axes else "",
                    showticklabels=show_axes,
                    **axis_common,
                ),
                zaxis=dict(
                    title="Q (W/m^2)" if show_axes else "",
                    showticklabels=show_axes,
                    **axis_common,
                ),
                camera=dict(eye=eye),
                aspectmode="cube",
            )
        })

        if shared_scale:
            fig.update_scenes(
                row=row,
                col=col,
                zaxis=dict(range=[z_min, z_max]),
            )

    # A single colour bar on the first panel (only when shared + requested).
    if shared_scale and show_colorbar:
        fig.data[0].showscale = True
        fig.data[0].colorbar = dict(title="Q (W/m^2)", thickness=14, len=0.65)

    t_margin = 25 if compact else (55 if show_titles else 20)
    r_margin = 35 if show_colorbar else 5
    b_margin = 0 if compact else 5
    fig.update_layout(
        height=max(430, 390 * rows),
        autosize=True,
        margin=dict(l=5, r=r_margin, t=t_margin, b=b_margin),
        showlegend=False,
        title=dict(
            text=(
                "Multi-panel heat-source comparison"
                + (" - common intensity scale" if shared_scale
                   else " - independently scaled panels")
            ),
            x=0.01,
            xanchor="left",
        ),
    )
    return fig


def build_sum_fig(Q_sum, x, y, cmap_name, show_colorscale, show_axes, eye=None):
    """Single surface = element-wise sum of all selected models."""
    if eye is None:
        eye = dict(x=1.5, y=1.5, z=1.5)
    fig = go.Figure(data=[go.Surface(z=Q_sum, x=x, y=y, colorscale=cmap_name)])
    scene = (
        dict(xaxis_title='X', yaxis_title='Y', zaxis_title='SigmaQ Intensity')
        if show_axes else
        dict(xaxis=dict(title='', showticklabels=False),
             yaxis=dict(title='', showticklabels=False),
             zaxis=dict(title='', showticklabels=False))
    )
    fig.update_layout(scene_camera=dict(eye=eye), scene=scene,
                      width=1100, height=700, margin=dict(l=0, r=0, t=40, b=0))
    if show_colorscale:
        fig.update_traces(
            colorbar=dict(title='SigmaQ [W/m^2]'),
            colorbar_title_font=dict(size=16),
            colorbar_len=0.5, colorbar_thickness=20,
        )
    else:
        fig.update_traces(showscale=False)
    return fig


def build_matplotlib_comparison_fig(
    model_Q,
    models_per_row=3,
    shared_scale=True,
    show_axes=True,
    show_colorbar=True,
    show_grid=True,
    show_titles=True,
    compact=True,
    elev=30,
    azim=-60,
    figsize=None,
):
    """Publication-quality multi-panel 3D figure using Matplotlib + GridSpec.

    Produces tightly-packed panels with a single shared colour bar, a
    consistent camera angle, a uniform aspect ratio, progressive axis
    labelling, and axes displayed in micrometres. Use this for static,
    high-resolution export - it does not require kaleido.
    """
    if not model_Q:
        return None

    n_models = len(model_Q)
    cols = min(max(1, int(models_per_row)), n_models)
    rows = int(np.ceil(n_models / cols))

    if figsize is None:
        figsize = (cols * 4.0, rows * 3.2)

    fig = plt.figure(figsize=figsize, dpi=150)

    # wspace/hspace near zero -> panels sit flush against each other.
    wspace = 0.02 if compact else 0.10
    hspace = 0.05 if compact else 0.15
    gs = gridspec.GridSpec(rows, cols, figure=fig, wspace=wspace, hspace=hspace)

    if shared_scale:
        z_min = min(float(np.nanmin(Q)) for Q, _, _ in model_Q.values())
        z_max = max(float(np.nanmax(Q)) for Q, _, _ in model_Q.values())
        if np.isclose(z_min, z_max):
            z_max = z_min + 1.0
    else:
        z_min = z_max = None

    axes = []
    surf_list = []

    # 'turbo' was added in matplotlib 3.6; fall back to 'viridis' on older builds.
    safe_cmap = 'turbo' if 'turbo' in plt.colormaps() else 'viridis'

    for idx, (name, (Q, x, y)) in enumerate(model_Q.items()):
        row = idx // cols
        col = idx % cols
        ax = fig.add_subplot(gs[row, col], projection='3d')
        axes.append(ax)

        # Plot in micrometres for clean integer tick labels.
        surf = ax.plot_surface(
            x * 1e6, y * 1e6, Q,
            cmap=safe_cmap,
            vmin=z_min, vmax=z_max,
            linewidth=0, antialiased=True, edgecolor='none',
        )
        surf_list.append(surf)

        # Consistent view angle across every panel.
        ax.view_init(elev=elev, azim=azim)
        try:
            ax.set_box_aspect((1, 1, 0.8))   # uniform bounding box
        except Exception:
            pass   # older matplotlib versions

        # Progressive axis labelling: X on bottom row, Y on leftmost col,
        # Z on rightmost col. Hide ticks on interior panels to reduce clutter.
        if show_axes:
            if row == rows - 1:
                ax.set_xlabel(r'X ($\mu$m)', fontsize=9, labelpad=2)
            else:
                ax.tick_params(axis='x', labelbottom=False)
            if col == 0:
                ax.set_ylabel(r'Y ($\mu$m)', fontsize=9, labelpad=2)
            else:
                ax.tick_params(axis='y', labelleft=False)
            if col == cols - 1:
                ax.set_zlabel(r'Q (W/m$^2$)', fontsize=9, labelpad=2)
            else:
                ax.tick_params(axis='z', labelleft=False)
        else:
            ax.set_axis_off()

        if show_titles:
            ax.set_title(TITLES[name], fontsize=10, pad=2)

        # Pane / grid styling.
        if show_grid:
            ax.xaxis.pane.fill = True
            ax.yaxis.pane.fill = True
            ax.zaxis.pane.fill = True
            ax.xaxis.pane.set_facecolor((0.95, 0.95, 0.95, 0.6))
            ax.yaxis.pane.set_facecolor((0.95, 0.95, 0.95, 0.6))
            ax.zaxis.pane.set_facecolor((0.95, 0.95, 0.95, 0.6))
            ax.grid(True)
        else:
            ax.xaxis.pane.fill = False
            ax.yaxis.pane.fill = False
            ax.zaxis.pane.fill = False
            ax.xaxis.pane.set_edgecolor('lightgray')
            ax.yaxis.pane.set_edgecolor('lightgray')
            ax.zaxis.pane.set_edgecolor('lightgray')
            ax.grid(False)

    # One shared colour bar for the whole figure.
    if shared_scale and show_colorbar and surf_list:
        cbar = fig.colorbar(surf_list[0], ax=axes, shrink=0.8, aspect=30, pad=0.02)
        cbar.set_label(r'Intensity Q (W/m$^2$)', fontsize=10)

    if compact:
        # tight_layout warns for 3D axes but still trims the outer margin.
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fig.tight_layout(pad=0.5)

    return fig


# --------------------------------------------------------------------------- #
#  Pure compute functions (one per model) - faithful to the original equations.
#  All use make_grid(200) so every Q array is shape-compatible for stacking.
# --------------------------------------------------------------------------- #
@st.cache_data
def compute_gaussian(P, eta, r_G, A, Ca, Cb, factor=1.0):
    rG = r_G * 1.0e-6
    x, y = make_grid(200)
    r = (x ** 2 + y ** 2) ** 0.5
    F = np.where(r_G - r < 0, 0, 1) * factor
    Q = F * ((Ca * A * P * eta) / (np.pi * rG ** 2)) * np.exp(-Cb * (r ** 2 / rG ** 2))
    return Q, x, y


@st.cache_data
def compute_super_gaussian(P, eta, r_0, A, Ca, Cb, k, factor=1.0):
    r0 = r_0 * 1.0e-6
    x, y = make_grid(200)
    r = (x ** 2 + y ** 2) ** 0.5
    F = np.where(r_0 - r < 0, 0, 1) * factor
    Q = F * ((Ca ** (1 / k) * k * P * eta * A) / (np.pi * r0 ** 2 * math.gamma(1 / k))) * \
        np.exp(-Cb * (r ** 2 / r0 ** 2) ** k)
    return Q, x, y


@st.cache_data
def compute_ring(P, eta, r_0, r_t, A, Ca, Cb, factor=1.0):
    r0, rt = r_0 * 1.0e-6, r_t * 1.0e-6
    x, y = make_grid(200)
    r = (x ** 2 + y ** 2) ** 0.5
    F = np.where(r_0 + r_t - r < 0, 0, 1) * factor
    Y = np.exp(-2 * r0 ** 2 / (rt ** 2)) + (2 * r0 / rt) * (np.pi / 2) ** 0.5 * \
        math.erfc(-r0 * 2 ** 0.5 / (rt))
    Q = F * ((Ca * A * P * eta) / (np.pi * rt ** 2 * Y)) * \
        np.exp(-Cb * ((r - r0) ** 2 / (rt ** 2)))
    return Q, x, y


@st.cache_data
def compute_torus(P, eta, r_0, r_t, A, Ca, Cb):
    r0, rt = r_0 * 1.0e-6, r_t * 1.0e-6
    Y = 1
    x, y = make_grid(200)
    r = (x ** 2 + y ** 2) ** 0.5
    F = np.where(r_0 + r_t - r < 0, 0, 1)
    Q = F * ((Ca * A * P * eta) / (np.pi * rt ** 2 * Y)) * \
        np.exp(-Cb * ((r - r0) ** 2 / (rt ** 2)))
    return Q, x, y, Y


@st.cache_data
def compute_bessel(P, eta, r_g, rr_1, r_t1, rr_2, r_t2, rr_3, r_t3,
                   a0, a1, a2, k, A, C1, C2):
    rg = r_g * 1.0e-6
    rr1, rt1 = rr_1 * 1.0e-6, r_t1 * 1.0e-6
    rr2, rt2 = rr_2 * 1.0e-6, r_t2 * 1.0e-6
    rr3, rt3 = rr_3 * 1.0e-6, r_t3 * 1.0e-6
    a3 = 1 - a0 - a1 - a2

    x, y = make_grid(200)
    r = (x ** 2 + y ** 2) ** 0.5
    F = np.where(rr_3 + r_t3 - r < 0, 0, 1)
    Y1 = np.exp(-rr1 ** 2 / (2 * rt1 ** 2)) + (rr1 / rt1) * (np.pi / 2) ** 0.5 * \
        math.erfc(-rr1 / (rt1 * 2 ** 0.5))
    Y2 = np.exp(-rr2 ** 2 / (2 * rt2 ** 2)) + (rr2 / rt2) * (np.pi / 2) ** 0.5 * \
        math.erfc(-rr2 / (rt2 * 2 ** 0.5))
    Y3 = np.exp(-rr3 ** 2 / (2 * rt3 ** 2)) + (rr3 / rt3) * (np.pi / 2) ** 0.5 * \
        math.erfc(-rr3 / (rt3 * 2 ** 0.5))

    Q1 = F * ((C1 ** (1 / k) * k * eta * A * a0 * P) /
              (np.pi * rg ** 2 * math.gamma(1 / k))) * np.exp(-C2 * (r ** 2 / rg ** 2) ** k)
    Q2 = F * ((C1 * eta * A * a1 * P) / (np.pi * rt1 ** 2 * Y1)) * \
        np.exp(-C2 * ((r - rr1) ** 2 / (rt1 ** 2)))
    Q3 = F * ((C1 * eta * A * a2 * P) / (np.pi * rt2 ** 2 * Y2)) * \
        np.exp(-C2 * ((r - rr2) ** 2 / (rt2 ** 2)))
    Q4 = F * ((C1 * eta * A * a3 * P) / (np.pi * rt3 ** 2 * Y3)) * \
        np.exp(-C2 * ((r - rr3) ** 2 / (rt3 ** 2)))
    Q = Q1 + Q2 + Q3 + Q4
    return Q, x, y, (Q1, Q2, Q3, Q4)


@st.cache_data
def compute_double_ellipsoid(P, eta, a_f_um, a_r_um, b_um, A, Cb):
    a_f, a_r, b = a_f_um * 1e-6, a_r_um * 1e-6, b_um * 1e-6
    Ca = 6.0 * np.sqrt(3)
    f_f = 2 * a_f_um / (a_f_um + a_r_um)
    f_r = 2 * a_r_um / (a_f_um + a_r_um)

    x, y = make_grid(200)
    r = (x ** 2 + y ** 2) ** 0.5
    F = np.where((a_f_um + a_r_um) - r < 0, 0, 1)
    Qf = F * ((A * f_f * eta * P * Ca) / (a_f * b * (np.pi) ** 1.5)) * \
        np.exp(-Cb * (x ** 2 / a_f ** 2) - Cb * (y ** 2 / b ** 2))
    Qr = F * ((A * f_r * eta * P * Ca) / (a_r * b * (np.pi) ** 1.5)) * \
        np.exp(-Cb * (x ** 2 / a_r ** 2) - Cb * (y ** 2 / b ** 2))
    Q = Qf + Qr
    return Q, x, y


@st.cache_data
def compute_bessel_real(P, eta, r_g, rr_1, r_t1, rr_2, r_t2, A, C1, C2, a0, a1,
                        factor=1.0e-4):
    """Real-parameter Bessel: A is expected already scaled (A_eff) by the caller;
    `factor` (default 1e-4) is applied to the aperture mask F."""
    rg = r_g * 1.0e-6
    rr1, rt1 = rr_1 * 1.0e-6, r_t1 * 1.0e-6
    rr2, rt2 = rr_2 * 1.0e-6, r_t2 * 1.0e-6
    a2 = 1 - a0 - a1

    x, y = make_grid(200)
    r = (x ** 2 + y ** 2) ** 0.5
    F = np.where(rr_2 + r_t2 - r < 0, 0, 1) * factor
    Y1 = np.exp(-2 * rr1 ** 2 / (rt1 ** 2)) + (2 * rr1 / rt1) * (np.pi / 2) ** 0.5 * \
        math.erfc(-2 ** 0.5 * rr1 / (rt1))
    Y2 = np.exp(-2 * rr2 ** 2 / (rt2 ** 2)) + (2 * rr2 / rt2) * (np.pi / 2) ** 0.5 * \
        math.erfc(-2 ** 0.5 * rr2 / (rt2))

    Q0 = F * ((C1 * eta * A * a0 * P) / (np.pi * rg ** 2)) * np.exp(-C2 * (r ** 2 / rg ** 2))
    Q1 = F * ((C1 * eta * A * a1 * P) / (np.pi * rt1 ** 2 * Y1)) * \
        np.exp(-C2 * ((r - rr1) ** 2 / (rt1 ** 2)))
    Q2 = F * ((C1 * eta * A * a2 * P) / (np.pi * rt2 ** 2 * Y2)) * \
        np.exp(-C2 * ((r - rr2) ** 2 / (rt2 ** 2)))
    Q = Q0 + Q1 + Q2
    return Q, x, y, (Q0, Q1, Q2)


# --------------------------------------------------------------------------- #
#  Formula registry (rendered once, in a combined expander).
#  \mathrm{Y} is used instead of \text{Y} so MathJax renders it inside \frac.
# --------------------------------------------------------------------------- #
FORMULAE = {
    'Gaussian': [
        r"Q = \frac{C_a\,A\,P\,\eta}{\pi r_G^2}\,"
        r"\exp\!\left[-C_b\frac{r^2}{r_G^2}\right]",
    ],
    'Super Gaussian (Flat Top)': [
        r"Q = \frac{C_a^{1/k}\,k\,A\,P\,\eta}{\pi r_G^2\,\Gamma(1/k)}\,"
        r"\exp\!\left[-C_b\left(\frac{r^2}{r_G^2}\right)^{k}\right]",
        r"\Gamma(1/k) = \int_0^\infty t^{1/k-1}e^{-t}\,dt",
    ],
    'Ring': [
        r"Q = \frac{C_a\,A\,P\,\eta}{\pi r_t^2\,\mathrm{Y}(r_r,r_t)}\,"
        r"\exp\!\left[-C_b\frac{(r-r_r)^2}{r_t^2}\right]",
        r"\mathrm{Y}(r_r,r_t) = \exp\!\left(\frac{-2r_r^2}{r_t^2}\right) "
        r"+ \frac{2r_r}{r_t}\sqrt{\frac{\pi}{2}}\;\mathrm{erfc}\!\left(\frac{-\sqrt{2}\,r_r}{r_t}\right)",
    ],
    'Bessel': [
        r"Q = Q_G + \sum_{i=1}^{n} Q_{R_i}",
        r"Q_G = \frac{C_1^{1/k}\,k\,a_0 P\eta}{\pi r_G^2\,\Gamma(1/k)}\,"
        r"\exp\!\left[-C_2\left(\frac{r^2}{r_G^2}\right)^k\right]",
        r"Q_{R_n} = \frac{a_n P\eta C_1}{\pi r_{t_n}^2\,\mathrm{Y}(r_{r_n},r_{t_n})}\,"
        r"\exp\!\left[-C_2\frac{(r-r_{r_n})^2}{r_{t_n}^2}\right]",
    ],
    'Double Ellipsoid': [
        r"Q = Q_f + Q_r,\qquad f_{f|r}=\frac{2a_{f|r}}{a_f+a_r},\quad C_a=6\sqrt{3}",
        r"Q_f = \frac{C_a\,A\,P\eta f_f}{a_f\,b\,\pi\sqrt{\pi}}\,"
        r"\exp\!\left[-C_b\!\left(\frac{x^2}{a_f^2}+\frac{y^2}{b^2}\right)\right]",
        r"Q_r = \frac{C_a\,A\,P\eta f_r}{a_r\,b\,\pi\sqrt{\pi}}\,"
        r"\exp\!\left[-C_b\!\left(\frac{x^2}{a_r^2}+\frac{y^2}{b^2}\right)\right]",
    ],
    'Torus': [
        r"Q = \frac{C_a\,A\,P\,\eta}{\pi r_t^2\,\mathrm{Y}(r_r,r_t)}\,"
        r"\exp\!\left[-C_b\frac{(r-r_r)^2}{r_t^2}\right]",
        r"\mathrm{Y}(r_r,r_t) = \exp\!\left(\frac{-r_r^2}{2r_t^2}\right) "
        r"+ \frac{r_r}{r_t}\sqrt{\frac{\pi}{2}}\;\mathrm{erfc}\!\left(\frac{-r_r}{\sqrt{2}\,r_t}\right)",
    ],
}
FORMULAE['Gaussian (Real)'] = FORMULAE['Gaussian']
FORMULAE['Super Gaussian (Real)'] = FORMULAE['Super Gaussian (Flat Top)']
FORMULAE['Ring (Real)'] = FORMULAE['Ring']
FORMULAE['Bessel (Real)'] = FORMULAE['Bessel']


# --------------------------------------------------------------------------- #
#  UI
# --------------------------------------------------------------------------- #
def main():
    st.set_page_config(layout="wide")
    st.title("Laser Heat-Source Toolkit")

    tab_viz, tab_cust = st.tabs(["📊 Visualization", "⚙️ Customization"])

    # ===================================================================== #
    #  Customization tab  (first in code so all widget values exist before
    #  the Visualization tab reads them).
    # ===================================================================== #
    with tab_cust:
        st.header("Palette & view")
        c1, c2, c3 = st.columns(3)
        with c1:
            all_on = st.checkbox("Select ALL models", value=False)
        with c2:
            default_sel = list(PALETTE) if all_on else ['Gaussian']
            selected = st.multiselect(
                "Heat-source models", PALETTE, default=default_sel)
            if all_on:
                selected = list(PALETTE)
        with c3:
            cmap = st.selectbox("Colormap (for summed plot)", CMAPS, index=6)
            show_colorscale = st.checkbox("Show shared colour bar", value=True)
            show_axes = st.checkbox("Show axis labels", value=True)

        st.header("Comparison layout")
        lc1, lc2, lc3 = st.columns(3)
        with lc1:
            models_per_row = st.select_slider(
                "Models per row", options=[1, 2, 3, 4], value=3)
        with lc2:
            shared_scale = st.checkbox(
                "Use a common intensity scale", value=True,
                help=("A common scale supports quantitative comparison of "
                      "absolute intensity. Disable it to autoscale each panel "
                      "and compare spatial profiles."))
            show_titles = st.checkbox(
                "Show model names (subplot titles)", value=True)
        with lc3:
            show_grid = st.checkbox(
                "Show scene grid & background", value=True,
                help="Turn off for clean, grid-less 3D panels.")
            compact = st.checkbox(
                "Compact panels (tight spacing for image export)", value=False,
                help="Brings panels flush together and trims margins so the "
                     "exported PNG/JPG/SVG/PDF has the models close to each other.")
            show_sum_plot = st.checkbox(
                "Show optional summed surface (SigmaQ)", value=False,
                help=("Displays the element-wise sum of the selected model "
                      "fields as a separate surface."))

        st.header("Shared parameters")
        s1, s2, s3, s4, s5 = st.columns(5)
        P = s1.slider("Power P [W]", 1, 1000, 250, 1)
        eta = s2.slider("Efficiency \u03b7", 0.0, 1.0, 0.9, 0.01)
        A = s3.slider("Absorptivity A", 1e-5, 5.0, 1.0, 1e-3, format="%.4f")
        Ca = s4.slider("C_a", 1e-7, 4.0, 1.0, 0.01)
        Cb = s5.slider("C_b", 1e-7, 4.0, 1.0, 0.01)

        st.header("Per-model parameters")
        if not selected:
            st.warning("Pick at least one model from the palette above.")

        per_model_vals = {}
        for model in selected:
            with st.expander(f"▸ {TITLES[model]}", expanded=(len(selected) == 1)):
                if model in ('Gaussian', 'Gaussian (Real)'):
                    rG = st.slider("r_G [\u00b5m]", 10.0, 75.0, 50.0, 0.1, key=f"{model}_rG")
                    per_model_vals[model] = dict(rG=rG)

                elif model in ('Super Gaussian (Flat Top)', 'Super Gaussian (Real)'):
                    rG = st.slider("r_G [\u00b5m]", 10.0, 75.0, 50.0, 0.1, key=f"{model}_rG")
                    k = st.slider("k", 0.1, 10.0, 4.2, 0.1, key=f"{model}_k")
                    per_model_vals[model] = dict(rG=rG, k=k)

                elif model in ('Ring', 'Ring (Real)'):
                    rr = st.slider("r_r [\u00b5m]", 10.0, 75.0, 50.0, 0.1, key=f"{model}_rr")
                    rt = st.slider("r_t [\u00b5m]", 1.0, 25.0, 5.0, 0.1, key=f"{model}_rt")
                    per_model_vals[model] = dict(rr=rr, rt=rt)

                elif model == 'Torus':
                    rr = st.slider("r_r [\u00b5m]", 10.0, 75.0, 40.0, 0.1, key="Torus_rr")
                    rt = st.slider("r_t [\u00b5m]", 1.0, 25.0, 10.0, 0.1, key="Torus_rt")
                    per_model_vals[model] = dict(rr=rr, rt=rt)

                elif model == 'Double Ellipsoid':
                    af = st.slider("a_f [\u00b5m]", 1.0, 75.0, 50.0, 0.1, key="DE_af")
                    ar = st.slider("a_r [\u00b5m]", 1.0, 75.0, 15.0, 0.1, key="DE_ar")
                    b = st.slider("b [\u00b5m]", 1.0, 50.0, 35.0, 0.1, key="DE_b")
                    per_model_vals[model] = dict(af=af, ar=ar, b=b)

                elif model == 'Bessel':
                    rG = st.slider("r_G [\u00b5m]", 1.0, 75.0, 20.0, 0.1, key="B_rG")
                    rr1 = st.slider("Rr_1 [\u00b5m]", 1.0, 100.0, 35.0, 0.1, key="B_rr1")
                    rt1 = st.slider("rt_1 [\u00b5m]", 1.0, 50.0, 5.0, 0.01, key="B_rt1")
                    rr2 = st.slider("Rr_2 [\u00b5m]", 1.0, 100.0, 43.0, 0.1, key="B_rr2")
                    rt2 = st.slider("rt_2 [\u00b5m]", 1.0, 25.0, 3.0, 0.01, key="B_rt2")
                    rr3 = st.slider("Rr_3 [\u00b5m]", 1.0, 100.0, 48.0, 0.1, key="B_rr3")
                    rt3 = st.slider("rt_3 [\u00b5m]", 1.0, 15.0, 2.0, 0.01, key="B_rt3")
                    a0 = st.slider("a_0", 0.0, 1.0, 0.72, 0.01, key="B_a0")
                    a1 = st.slider("a_1", 0.0, a0, 0.16, 0.01, key="B_a1")
                    a2 = st.slider("a_2", 0.0, a1, 0.08, 0.01, key="B_a2")
                    k = st.slider("k", 0.1, 10.0, 1.0, 0.1, key="B_k")
                    C1 = st.slider("C_1", 1e-7, 4.0, 1.0, 0.1, key="B_C1")
                    C2 = st.slider("C_2", 1e-7, 4.0, 1.0, 0.1, key="B_C2")
                    per_model_vals[model] = dict(
                        rG=rG, rr1=rr1, rt1=rt1, rr2=rr2, rt2=rt2,
                        rr3=rr3, rt3=rt3, a0=a0, a1=a1, a2=a2, k=k, C1=C1, C2=C2)

                elif model == 'Bessel (Real)':
                    rG = st.slider("r_G [\u00b5m]", 1.0, 75.0, 35.0, 0.1, key="BR_rG")
                    r1 = st.slider("Rr_1 [\u00b5m]", 1.0, 100.0, 40.0, 0.1, key="BR_r1")
                    rT1 = st.slider("rt_1 [\u00b5m]", 1.0, 50.0, 10.0, 0.01, key="BR_rT1")
                    r2 = st.slider("Rr_2 [\u00b5m]", 1.0, 100.0, 50.0, 0.1, key="BR_r2")
                    rT2 = st.slider("rt_2 [\u00b5m]", 1.0, 25.0, 5.0, 0.01, key="BR_rT2")
                    a0 = st.slider("a_0", 0.0, 1.0, 0.69, 0.01, key="BR_a0")
                    a1 = st.slider("a_1", 0.0, a0, 0.23, 0.01, key="BR_a1")
                    C1 = st.slider("C_1", 1e-7, 4.0, 1.595769122, 0.1, key="BR_C1")
                    C2 = st.slider("C_2", 1e-7, 4.0, 2.0, 0.1, key="BR_C2")
                    per_model_vals[model] = dict(
                        rG=rG, r1=r1, rT1=rT1, r2=r2, rT2=rT2,
                        a0=a0, a1=a1, C1=C1, C2=C2)

    # ===================================================================== #
    #  Visualization tab
    # ===================================================================== #
    with tab_viz:
        if not selected:
            st.info("Go to the Customization tab and pick at least one model.")
            st.stop()

        # ---- compute Q for every selected model on the shared grid --------
        model_Q = {}     # name -> (Q, x, y)
        for model in selected:
            v = per_model_vals[model]
            A_eff = A * (1e7 / 1e6) if 'Real' in model else A
            factor = 1e-4 if 'Real' in model else 1.0

            if model in ('Gaussian', 'Gaussian (Real)'):
                Q, x, y = compute_gaussian(P, eta, v['rG'], A_eff, Ca, Cb, factor)
            elif model in ('Super Gaussian (Flat Top)', 'Super Gaussian (Real)'):
                Q, x, y = compute_super_gaussian(
                    P, eta, v['rG'], A_eff, Ca, Cb, v['k'], factor)
            elif model in ('Ring', 'Ring (Real)'):
                Q, x, y = compute_ring(P, eta, v['rr'], v['rt'], A_eff, Ca, Cb, factor)
            elif model == 'Torus':
                Q, x, y, _ = compute_torus(P, eta, v['rr'], v['rt'], A, Ca, Cb)
            elif model == 'Double Ellipsoid':
                Q, x, y = compute_double_ellipsoid(P, eta, v['af'], v['ar'], v['b'], A, Cb)
            elif model == 'Bessel':
                Q, x, y, _ = compute_bessel(
                    P, eta, v['rG'], v['rr1'], v['rt1'], v['rr2'], v['rt2'],
                    v['rr3'], v['rt3'], v['a0'], v['a1'], v['a2'], v['k'],
                    A, v['C1'], v['C2'])
            elif model == 'Bessel (Real)':
                Q, x, y, _ = compute_bessel_real(
                    P, eta, v['rG'], v['r1'], v['rT1'], v['r2'], v['rT2'],
                    A_eff, v['C1'], v['C2'], v['a0'], v['a1'])
            model_Q[model] = (Q, x, y)

        # ---- multi-panel comparison: one independent 3D scene per model ----
        st.subheader("Multi-panel comparison")
        st.caption(
            f"{len(model_Q)} model(s) displayed in a grid with "
            f"{models_per_row} model(s) per row.")
        if not shared_scale:
            st.info(
                "Each panel is independently autoscaled. This is useful for "
                "comparing spatial profiles, but the apparent heights and "
                "colours should not be used to compare absolute intensities.")

        render_engine = st.radio(
            "Rendering engine",
            ["Interactive (Plotly)", "Publication-ready (Matplotlib)"],
            horizontal=True,
            help="Plotly for interactive 3D exploration; Matplotlib for tight, "
                 "publication-quality multi-panel images with a shared colour bar.")

        if render_engine == "Interactive (Plotly)":
            fig_comparison = build_comparison_fig(
                model_Q=model_Q,
                models_per_row=models_per_row,
                shared_scale=shared_scale,
                show_axes=show_axes,
                show_colorbar=show_colorscale,
                show_grid=show_grid,
                show_titles=show_titles,
                compact=compact,
            )
            st.plotly_chart(
                fig_comparison,
                width="stretch",
                config={"responsive": True, "displaylogo": False},
            )

            with st.expander("Export figure (PNG / JPG / SVG / PDF)", expanded=False):
                fmt = st.selectbox("Image format", ["PNG", "JPG", "SVG", "PDF"], index=0)
                scale = st.select_slider("Resolution scale", options=[1, 2, 3], value=2)
                try:
                    img_h = int(fig_comparison.layout.height or 700)
                    img_w = max(1200, int(models_per_row) * 460)
                    img_bytes = fig_comparison.to_image(
                        format=fmt.lower(), width=img_w, height=img_h, scale=scale)
                    mime = {
                        "PNG": "image/png", "JPG": "image/jpeg",
                        "SVG": "image/svg+xml", "PDF": "application/pdf",
                    }[fmt]
                    st.download_button(
                        f"Download {fmt}", img_bytes,
                        file_name=f"heat_sources.{fmt.lower()}", mime=mime)
                    if compact:
                        st.caption("Compact spacing is ON - panels will be flush in the exported image.")
                    else:
                        st.caption("Tip: turn on 'Compact panels' to bring the models close together.")
                except Exception:
                    st.info(
                        "Image export needs the `kaleido` package "
                        "(`pip install kaleido`). You can still use the camera "
                        "icon in the plot toolbar to download a PNG.")

        else:
            # Publication-ready Matplotlib view.
            st.caption(
                "Matplotlib view: tight GridSpec spacing, single shared colour "
                "bar, consistent camera, and axes in micrometres.")
            fig_mpl = build_matplotlib_comparison_fig(
                model_Q=model_Q,
                models_per_row=models_per_row,
                shared_scale=shared_scale,
                show_axes=show_axes,
                show_colorbar=show_colorscale,
                show_grid=show_grid,
                show_titles=show_titles,
                compact=compact,
            )
            if fig_mpl is not None:
                try:
                    st.pyplot(fig_mpl, use_container_width=True)

                    with st.expander("Export high-resolution image (PNG / PDF / SVG)", expanded=False):
                        fmt = st.selectbox("Image format", ["PNG", "PDF", "SVG"], index=0)
                        dpi = st.select_slider("Resolution (DPI)", options=[150, 300, 600], value=300)
                        buf = io.BytesIO()
                        fig_mpl.savefig(buf, format=fmt.lower(), dpi=dpi,
                                        bbox_inches="tight", pad_inches=0.1)
                        buf.seek(0)
                        mime = {"PNG": "image/png", "PDF": "application/pdf",
                                "SVG": "image/svg+xml"}[fmt]
                        st.download_button(
                            f"Download {fmt}", buf.getvalue(),
                            file_name=f"heat_sources_mpl.{fmt.lower()}", mime=mime)
                        if compact:
                            st.caption("Compact spacing is ON - panels are flush.")
                        else:
                            st.caption("Tip: turn on 'Compact panels' for tightest packing.")
                finally:
                    plt.close(fig_mpl)

        # ---- optional summed surface -------------------------------------
        if show_sum_plot:
            Q_sum = np.sum([Q for Q, _, _ in model_Q.values()], axis=0)
            _, x0, y0 = next(iter(model_Q.values()))
            st.subheader("Summed heat input (SigmaQ)")
            st.metric("Peak SigmaQ [W/m^2]", f"{np.max(Q_sum):.3e}")
            st.caption(
                "This is an element-wise sum of the selected model fields; "
                "it is physically meaningful only when the selected fields "
                "represent additive contributions.")
            fig_sum = build_sum_fig(Q_sum, x0, y0, cmap, show_colorscale, show_axes)
            st.plotly_chart(fig_sum, width="stretch")

        # ---- combined formulae note --------------------------------------
        st.markdown("---")
        with st.expander("📐  Formulae for the selected models", expanded=True):
            for model in selected:
                st.markdown(f"**{TITLES[model]}**")
                for eq in FORMULAE[model]:
                    st.latex(eq)
                st.markdown("")


if __name__ == '__main__':
    main()
