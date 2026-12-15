"""
Laser Heat Source Visualization Toolkit  —  Multi-panel comparison
==================================================================
Two tabs:
    * Visualization  -> primary: configurable grid of independent 3-D panels
                        (one per selected model). Optional modes: superimposed
                        overlay and summed SigmaQ.
    * Customization  -> palette, view options, shared & per-model sliders.

All compute functions use a unified make_grid(200) so every Q array shares the
same shape and x/y extent, which makes the multi-panel comparison fair.

Run with:
    streamlit run Laser_Heat_Source_Visualization.py

Models in the palette:
    Gaussian, Super Gaussian (Flat Top), Ring, Bessel, Double Ellipsoid, Torus
    Gaussian (Real), Super Gaussian (Real), Ring (Real), Bessel (Real)
"""

import math

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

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

# Distinct colorscales for the per-trace overlay mode.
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


def build_comparison_fig(model_Q, cmap_name, cols_per_row, shared_scale,
                         show_axes, show_colorscale, show_titles, sync_camera):
    """Unified multi-panel 3-D figure: one independent surface per selected model,
    arranged in a configurable rows x cols grid."""
    n = len(model_Q)
    if n == 0:
        return go.Figure()

    cols = min(cols_per_row, n)
    rows = math.ceil(n / cols)
    total = rows * cols

    names = list(model_Q.keys())
    if show_titles:
        titles = [TITLES[nm] for nm in names] + [""] * (total - n)
    else:
        titles = [""] * total

    specs = [[{"type": "surface"} for _ in range(cols)] for _ in range(rows)]
    fig = make_subplots(
        rows=rows, cols=cols, specs=specs, subplot_titles=titles,
        horizontal_spacing=0.05, vertical_spacing=0.05,
    )

    # Shared intensity range (color + z-axis height) across every panel.
    if shared_scale:
        all_vals = np.concatenate([Q.ravel() for Q, _, _ in model_Q.values()])
        cmin = float(np.min(all_vals))
        cmax = float(np.max(all_vals))
    else:
        cmin = cmax = None

    # Shared x/y extent (all models use the same grid, but set it explicitly so
    # every panel axis is identical).
    x0, y0 = model_Q[names[0]][1], model_Q[names[0]][2]
    xrange = [float(np.min(x0)), float(np.max(x0))]
    yrange = [float(np.min(y0)), float(np.max(y0))]

    camera = dict(eye=dict(x=1.5, y=1.5, z=1.5))

    for idx, (nm, (Q, x, y)) in enumerate(model_Q.items()):
        r, c = idx // cols + 1, idx % cols + 1
        # With a shared scale, show a single colorbar on the first panel only;
        # with individual scales, each panel carries its own (thin) colorbar.
        if shared_scale:
            showscale = show_colorscale and idx == 0
        else:
            showscale = show_colorscale
        kw = dict(z=Q, x=x, y=y, colorscale=cmap_name, showscale=showscale)
        if shared_scale:
            kw["cmin"] = cmin
            kw["cmax"] = cmax
        if showscale:
            kw["colorbar"] = dict(title="Q [W/m^2]", len=0.85, thickness=11)
        fig.add_trace(go.Surface(**kw), row=r, col=c)

    # Per-subplot scene configuration.
    for idx in range(total):
        scene_key = "scene" if idx == 0 else f"scene{idx + 1}"
        if show_axes:
            scene = dict(
                xaxis_title="X", yaxis_title="Y", zaxis_title="Intensity",
                xaxis=dict(title="X", range=xrange),
                yaxis=dict(title="Y", range=yrange),
            )
        else:
            scene = dict(
                xaxis=dict(title="", showticklabels=False, range=xrange),
                yaxis=dict(title="", showticklabels=False, range=yrange),
                zaxis=dict(title="", showticklabels=False),
            )
        if shared_scale:
            scene["zaxis"] = dict(
                title="Intensity" if show_axes else "",
                showticklabels=show_axes,
                range=[cmin, cmax],
            )
        if sync_camera:
            scene["camera"] = camera
        scene["aspectmode"] = "auto"
        fig.update_layout(**{scene_key: scene})

    fig.update_annotations(font_size=12)
    height = max(440, rows * 440)
    fig.update_layout(
        width=1100, height=height,
        margin=dict(l=0, r=0, t=40 if show_titles else 10, b=0),
    )
    return fig


def build_overlay_fig(model_Q, show_colorscale, show_axes, eye=None):
    """Superimposed comparison: one figure, one semi-transparent surface trace
    per selected model (Mode 2)."""
    if eye is None:
        eye = dict(x=1.5, y=1.5, z=1.5)
    fig = go.Figure()
    for i, (name, (Q, x, y)) in enumerate(model_Q.items()):
        cs = OVERLAY_CMAPS[i % len(OVERLAY_CMAPS)]
        first = (i == 0)
        fig.add_trace(go.Surface(
            z=Q, x=x, y=y, name=TITLES[name],
            colorscale=cs, opacity=0.55,
            showscale=(show_colorscale and first),
            colorbar=dict(title="Q [W/m^2]", len=0.5, thickness=18) if first else None,
        ))
    scene = (
        dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Intensity")
        if show_axes else
        dict(xaxis=dict(title="", showticklabels=False),
             yaxis=dict(title="", showticklabels=False),
             zaxis=dict(title="", showticklabels=False))
    )
    fig.update_layout(
        scene_camera=dict(eye=eye), scene=scene,
        width=1100, height=700, margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1),
    )
    return fig


def build_sum_fig(Q_sum, x, y, cmap_name, show_colorscale, show_axes, eye=None):
    """Summed heat input: single surface = element-wise sum of all selected
    models (Mode 3)."""
    if eye is None:
        eye = dict(x=1.5, y=1.5, z=1.5)
    fig = go.Figure(data=[go.Surface(z=Q_sum, x=x, y=y, colorscale=cmap_name)])
    scene = (
        dict(xaxis_title="X", yaxis_title="Y", zaxis_title="SigmaQ Intensity")
        if show_axes else
        dict(xaxis=dict(title="", showticklabels=False),
             yaxis=dict(title="", showticklabels=False),
             zaxis=dict(title="", showticklabels=False))
    )
    fig.update_layout(scene_camera=dict(eye=eye), scene=scene,
                      width=1100, height=700, margin=dict(l=0, r=0, t=40, b=0))
    if show_colorscale:
        fig.update_traces(
            colorbar=dict(title="SigmaQ [W/m^2]"),
            colorbar_title_font=dict(size=16),
            colorbar_len=0.5, colorbar_thickness=20,
        )
    else:
        fig.update_traces(showscale=False)
    return fig


# --------------------------------------------------------------------------- #
#  Pure compute functions (one per model) - faithful to the original equations.
#  All use make_grid(200) so every Q array is shape-compatible for stacking.
# --------------------------------------------------------------------------- #
def compute_gaussian(P, eta, r_G, A, Ca, Cb, factor=1.0):
    rG = r_G * 1.0e-6
    x, y = make_grid(200)
    r = (x ** 2 + y ** 2) ** 0.5
    F = np.where(r_G - r < 0, 0, 1) * factor
    Q = F * ((Ca * A * P * eta) / (np.pi * rG ** 2)) * np.exp(-Cb * (r ** 2 / rG ** 2))
    return Q, x, y


def compute_super_gaussian(P, eta, r_0, A, Ca, Cb, k, factor=1.0):
    r0 = r_0 * 1.0e-6
    x, y = make_grid(200)
    r = (x ** 2 + y ** 2) ** 0.5
    F = np.where(r_0 - r < 0, 0, 1) * factor
    Q = F * ((Ca ** (1 / k) * k * P * eta * A) / (np.pi * r0 ** 2 * math.gamma(1 / k))) * \
        np.exp(-Cb * (r ** 2 / r0 ** 2) ** k)
    return Q, x, y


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


def compute_torus(P, eta, r_0, r_t, A, Ca, Cb):
    r0, rt = r_0 * 1.0e-6, r_t * 1.0e-6
    Y = 1
    x, y = make_grid(200)
    r = (x ** 2 + y ** 2) ** 0.5
    F = np.where(r_0 + r_t - r < 0, 0, 1)
    Q = F * ((Ca * A * P * eta) / (np.pi * rt ** 2 * Y)) * \
        np.exp(-Cb * ((r - r0) ** 2 / (rt ** 2)))
    return Q, x, y, Y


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
            viz_mode = st.selectbox(
                "Visualization mode",
                ["Multi-panel comparison", "Superimposed overlay", "Summed heat input"],
                index=0,
                help="Mode 1: independent 3-D panels. Mode 2: semi-transparent "
                     "overlay. Mode 3: element-wise sum (SigmaQ).")

        st.header("View options")
        v1, v2, v3, v4 = st.columns(4)
        with v1:
            cmap = st.selectbox("Colormap", CMAPS, index=6)
            show_colorscale = st.checkbox("Show colorbar", value=True)
            show_axes = st.checkbox("Show axis labels", value=True)
        with v2:
            cols_per_row = st.select_slider(
                "Models per row", options=[1, 2, 3, 4], value=3)
            show_titles = st.checkbox("Show subplot titles", value=True)
        with v3:
            shared_scale = st.checkbox(
                "Common intensity scale", value=True,
                help="Share one color (and z-height) range across every panel "
                     "for quantitative comparison. Uncheck to auto-scale each "
                     "model so weaker distributions are still visible.")
            sync_camera = st.checkbox("Synchronised camera", value=True)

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

        # ---- Mode 1: multi-panel comparison (primary) ---------------------
        if viz_mode == "Multi-panel comparison":
            st.subheader("Heat-source model comparison")
            fig = build_comparison_fig(
                model_Q, cmap, cols_per_row, shared_scale,
                show_axes, show_colorscale, show_titles, sync_camera)
            st.plotly_chart(fig, width='stretch',
                            config={"responsive": True})

        # ---- Mode 2: superimposed overlay ---------------------------------
        elif viz_mode == "Superimposed overlay":
            st.subheader("Superimposed comparison (semi-transparent surfaces)")
            fig = build_overlay_fig(model_Q, show_colorscale, show_axes)
            st.plotly_chart(fig, width='stretch')

        # ---- Mode 3: summed heat input -----------------------------------
        elif viz_mode == "Summed heat input":
            Q_sum = np.sum([Q for Q, _, _ in model_Q.values()], axis=0)
            _, x0, y0 = next(iter(model_Q.values()))
            st.subheader("Summed heat input  SigmaQ")
            st.metric("Peak SigmaQ [W/m^2]", f"{np.max(Q_sum):.3e}")
            st.info(
                "Note: SigmaQ is the element-wise mathematical sum of the "
                "selected distributions. It represents a physically meaningful "
                "combined heat source only if the selected models are additive "
                "contributions.")
            fig = build_sum_fig(Q_sum, x0, y0, cmap, show_colorscale, show_axes)
            st.plotly_chart(fig, width='stretch')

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
