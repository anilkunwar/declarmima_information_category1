"""
Laser Heat Source Visualization Toolkit  —  Palette / Toggle view
=================================================================
A single Streamlit app that puts every laser heat-source model into a
multi-select *palette*, renders any subset of them side-by-side in a
responsive grid, and collects all their formulae into one combined note.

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

TITLES = {
    'Gaussian': 'Gaussian Heat Source',
    'Super Gaussian (Flat Top)': 'Super Gaussian | Flat Top Heat Source',
    'Ring': 'Ring Heat Source',
    'Bessel': 'Bessel Heat Source',
    'Double Ellipsoid': 'Double Ellipsoid Heat Source',
    'Torus': 'Torus Heat Source',
    'Gaussian (Real)': 'Gaussian Heat Source (Real)',
    'Super Gaussian (Real)': 'Super Gaussian | Flat Top Heat Source (Real)',
    'Ring (Real)': 'Ring Heat Source (Real)',
    'Bessel (Real)': 'Bessel Heat Source (Real)',
}


# --------------------------------------------------------------------------- #
#  Grid + figure helpers
# --------------------------------------------------------------------------- #
def make_grid(n):
    x = np.linspace(-100e-6, 100e-6, n)
    y = np.linspace(-100e-6, 100e-6, n)
    return np.meshgrid(x, y)


def build_surface_fig(Q, x, y, cmap_name, show_colorscale, show_axes_labels, eye=None):
    """Compact 3-D surface sized for a multi-plot grid."""
    if eye is None:
        eye = dict(x=1.5, y=1.5, z=1.5)
    fig = go.Figure(data=[go.Surface(z=Q, x=x, y=y, colorscale=cmap_name)])

    if show_axes_labels:
        scene = dict(xaxis_title='X', yaxis_title='Y', zaxis_title='Intensity')
    else:
        scene = dict(
            xaxis=dict(title='', showticklabels=False),
            yaxis=dict(title='', showticklabels=False),
            zaxis=dict(title='', showticklabels=False),
        )

    fig.update_layout(
        scene_camera=dict(eye=eye), scene=scene,
        width=900, height=600, margin=dict(l=0, r=0, t=30, b=0),
    )

    if show_colorscale:
        fig.update_traces(
            colorbar=dict(title=r'Q [W/m^2]'),
            colorbar_title_font=dict(size=16, color='black'),
            colorbar_nticks=5,
            colorbar_len=0.5,
            colorbar_thickness=20,
            colorbar_tickfont=dict(size=12),
        )
    else:
        fig.update_traces(showscale=False)
    return fig


# --------------------------------------------------------------------------- #
#  Pure compute functions (one per model) - faithful to the original equations
# --------------------------------------------------------------------------- #
def compute_gaussian(P, eta, r_G, A, Ca, Cb, factor=1.0):
    rG = r_G * 1.0e-6
    x, y = make_grid(100)
    r = (x ** 2 + y ** 2) ** 0.5
    F = np.where(r_G - r < 0, 0, 1) * factor
    Q = F * ((Ca * A * P * eta) / (np.pi * rG ** 2)) * np.exp(-Cb * (r ** 2 / rG ** 2))
    return Q, x, y


def compute_super_gaussian(P, eta, r_0, A, Ca, Cb, k, factor=1.0):
    r0 = r_0 * 1.0e-6
    x, y = make_grid(100)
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

    x, y = make_grid(100)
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
# "(Real)" variants share the same formulae as their base model.
FORMULAE['Gaussian (Real)'] = FORMULAE['Gaussian']
FORMULAE['Super Gaussian (Real)'] = FORMULAE['Super Gaussian (Flat Top)']
FORMULAE['Ring (Real)'] = FORMULAE['Ring']
FORMULAE['Bessel (Real)'] = FORMULAE['Bessel']


# --------------------------------------------------------------------------- #
#  UI
# --------------------------------------------------------------------------- #
def main():
    st.set_page_config(layout="wide")
    st.title("Laser Heat-Source Palette")

    # -------- sidebar: palette + global toggles -----------------------------
    st.sidebar.header("1. Palette (toggle models)")
    all_on = st.sidebar.checkbox("Select ALL", value=False)
    default_sel = list(PALETTE) if all_on else ['Gaussian']
    selected = st.sidebar.multiselect(
        "Heat-source models", PALETTE, default=default_sel)
    if all_on and set(selected) != set(PALETTE):
        selected = list(PALETTE)

    st.sidebar.header("2. View options")
    cmap = st.sidebar.selectbox("Colormap", CMAPS, index=6)
    show_colorscale = st.sidebar.checkbox("Show colorbar", value=True)
    show_axes = st.sidebar.checkbox("Show axis labels", value=True)
    cols_per_row = st.sidebar.slider("Plots per row", 1, 3, 2)

    st.sidebar.header("3. Shared parameters")
    P = st.sidebar.slider("Power P [W]", 1, 1000, 250, 1)
    eta = st.sidebar.slider("Efficiency \u03b7", 0.0, 1.0, 0.9, 0.01)
    A = st.sidebar.slider("Absorptivity A", 1e-5, 5.0, 1.0, 1e-3, format="%.4f")
    Ca = st.sidebar.slider("C_a", 1e-7, 4.0, 1.0, 0.01)
    Cb = st.sidebar.slider("C_b", 1e-7, 4.0, 1.0, 0.01)

    if not selected:
        st.warning("Pick at least one model from the palette.")
        return

    # -------- render each selected model in a grid --------------------------
    grid = st.columns(cols_per_row)
    collected_formulae = []   # list of (title, [latex_strings])

    for i, model in enumerate(selected):
        with grid[i % cols_per_row]:
            st.subheader(TITLES[model])

            if model in ('Gaussian', 'Gaussian (Real)'):
                rG = st.slider("r_G [\u00b5m]", 10.0, 75.0, 50.0, 0.1, key=f"{model}_rG")
                A_eff = A * (1e7 / 1e6) if 'Real' in model else A
                Q, x, y = compute_gaussian(
                    P, eta, rG, A_eff, Ca, Cb,
                    factor=1e-4 if 'Real' in model else 1.0)

            elif model in ('Super Gaussian (Flat Top)', 'Super Gaussian (Real)'):
                rG = st.slider("r_G [\u00b5m]", 10.0, 75.0, 50.0, 0.1, key=f"{model}_rG")
                k = st.slider("k", 0.1, 10.0, 4.2, 0.1, key=f"{model}_k")
                A_eff = A * (1e7 / 1e6) if 'Real' in model else A
                Q, x, y = compute_super_gaussian(
                    P, eta, rG, A_eff, Ca, Cb, k,
                    factor=1e-4 if 'Real' in model else 1.0)

            elif model in ('Ring', 'Ring (Real)'):
                rr = st.slider("r_r [\u00b5m]", 10.0, 75.0, 50.0, 0.1, key=f"{model}_rr")
                rt = st.slider("r_t [\u00b5m]", 1.0, 25.0, 5.0, 0.1, key=f"{model}_rt")
                A_eff = A * (1e7 / 1e6) if 'Real' in model else A
                Q, x, y = compute_ring(
                    P, eta, rr, rt, A_eff, Ca, Cb,
                    factor=1e-4 if 'Real' in model else 1.0)

            elif model == 'Torus':
                rr = st.slider("r_r [\u00b5m]", 10.0, 75.0, 40.0, 0.1, key="Torus_rr")
                rt = st.slider("r_t [\u00b5m]", 1.0, 25.0, 10.0, 0.1, key="Torus_rt")
                Q, x, y, _ = compute_torus(P, eta, rr, rt, A, Ca, Cb)

            elif model == 'Double Ellipsoid':
                af = st.slider("a_f [\u00b5m]", 1.0, 75.0, 50.0, 0.1, key="DE_af")
                ar = st.slider("a_r [\u00b5m]", 1.0, 75.0, 15.0, 0.1, key="DE_ar")
                b = st.slider("b [\u00b5m]", 1.0, 50.0, 35.0, 0.1, key="DE_b")
                Q, x, y = compute_double_ellipsoid(P, eta, af, ar, b, A, Cb)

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
                Q, x, y, _ = compute_bessel(
                    P, eta, rG, rr1, rt1, rr2, rt2, rr3, rt3,
                    a0, a1, a2, k, A, C1, C2)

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
                A_eff = A * 1e7 / 1e6
                Q, x, y, _ = compute_bessel_real(
                    P, eta, rG, r1, rT1, r2, rT2, A_eff, C1, C2, a0, a1)

            st.metric("Q_peak [W/m^2]", f"{np.max(Q):.3e}")
            eye = (dict(x=1.5, y=0.5, z=1.5)
                   if model in ('Bessel', 'Bessel (Real)', 'Double Ellipsoid')
                   else None)
            fig = build_surface_fig(Q, x, y, cmap, show_colorscale, show_axes, eye=eye)
            st.plotly_chart(fig, width='stretch')

            collected_formulae.append((TITLES[model], FORMULAE[model]))

    # -------- single combined formula note ----------------------------------
    st.markdown("---")
    with st.expander("Formulae for the selected models", expanded=True):
        for title, eqs in collected_formulae:
            st.markdown(f"**{title}**")
            for eq in eqs:
                st.latex(eq)
            st.markdown("")   # spacer


if __name__ == '__main__':
    main()
