"""
Laser Heat Source Visualization Toolkit
=======================================
Unified Streamlit app that places every laser heat-source model into a single
selectable *palette*, with global toggles for the colorscale (colorbar) and the
axis labels.

Run with:
    streamlit run Laser_Heat_Source_Visualization.py

Models included (palette):
    1. Gaussian
    2. Super Gaussian (Flat Top)
    3. Ring
    4. Bessel
    5. Double Ellipsoid
    6. Torus
    7. Gaussian (Real)
    8. Super Gaussian (Real)
    9. Ring (Real)
   10. Bessel (Real)
"""

import math

import numpy as np
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------------------------------- #
#  Common colormap palette
# --------------------------------------------------------------------------- #
CMAPS = [
    'balance', 'bluered', 'hsv', 'jet', 'picnic', 'portland',
    'rainbow', 'rdylbu_r', 'spectral_r', 'turbo',
]

PALETTE = [
    'Gaussian',
    'Super Gaussian (Flat Top)',
    'Ring',
    'Bessel',
    'Double Ellipsoid',
    'Torus',
    'Gaussian (Real)',
    'Super Gaussian (Real)',
    'Ring (Real)',
    'Bessel (Real)',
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
    """Build a Plotly 3D surface with optional colorbar and axis labels."""
    if eye is None:
        eye = dict(x=1.5, y=1.5, z=1.5)
    camera = dict(eye=eye)
    fig = go.Figure(data=[go.Surface(z=Q, x=x, y=y, colorscale=cmap_name)])

    if show_axes_labels:
        scene = dict(
            xaxis_title='X-axis', yaxis_title='Y-axis', zaxis_title='Intensity'
        )
    else:
        scene = dict(
            xaxis=dict(title='', showticklabels=False),
            yaxis=dict(title='', showticklabels=False),
            zaxis=dict(title='', showticklabels=False),
        )

    fig.update_layout(scene_camera=camera, scene=scene, width=2000, height=1000)

    if show_colorscale:
        fig.update_traces(
            colorbar=dict(title=r'Q W/m^2'),
            colorbar_title_font=dict(size=30, color='black'),
            colorbar_exponentformat='B',
            colorbar_nticks=6,
            colorbar_len=0.5,
            colorbar_borderwidth=0.0,
            colorbar_thickness=70,
            colorbar_orientation='v',
            colorbar_tickfont=dict(family='Sans', color='black', size=25),
        )
    else:
        fig.update_traces(showscale=False)
    return fig


# --------------------------------------------------------------------------- #
#  Pure compute functions (one per model) - kept faithful to the originals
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


def compute_bessel_real(P, eta, r_g, rr_1, r_t1, rr_2, r_t2, A, C1, C2, a0, a1):
    rg = r_g * 1.0e-6
    rr1, rt1 = rr_1 * 1.0e-6, r_t1 * 1.0e-6
    rr2, rt2 = rr_2 * 1.0e-6, r_t2 * 1.0e-6
    A_eff = A * 1e7 / 1e6
    factor = 1.0e-4
    a2 = 1 - a0 - a1

    x, y = make_grid(200)
    r = (x ** 2 + y ** 2) ** 0.5
    F = np.where(rr_2 + r_t2 - r < 0, 0, 1) * factor
    Y1 = np.exp(-2 * rr1 ** 2 / (rt1 ** 2)) + (2 * rr1 / rt1) * (np.pi / 2) ** 0.5 * \
        math.erfc(-2 ** 0.5 * rr1 / (rt1))
    Y2 = np.exp(-2 * rr2 ** 2 / (rt2 ** 2)) + (2 * rr2 / rt2) * (np.pi / 2) ** 0.5 * \
        math.erfc(-2 ** 0.5 * rr2 / (rt2))

    Q0 = F * ((C1 * eta * A_eff * a0 * P) / (np.pi * rg ** 2)) * np.exp(-C2 * (r ** 2 / rg ** 2))
    Q1 = F * ((C1 * eta * A_eff * a1 * P) / (np.pi * rt1 ** 2 * Y1)) * \
        np.exp(-C2 * ((r - rr1) ** 2 / (rt1 ** 2)))
    Q2 = F * ((C1 * eta * A_eff * a2 * P) / (np.pi * rt2 ** 2 * Y2)) * \
        np.exp(-C2 * ((r - rr2) ** 2 / (rt2 ** 2)))
    Q = Q0 + Q1 + Q2
    return Q, x, y, (Q0, Q1, Q2)


# --------------------------------------------------------------------------- #
#  UI
# --------------------------------------------------------------------------- #
def main():
    st.set_page_config(layout="wide")

    inline_css = """div[data-testid="stExpander"] div[role="button"] p {font-size: 3rem;}"""
    st.markdown(f"<style>{inline_css}</style>", unsafe_allow_html=True)

    st.divider()

    # ---------------- Global controls (palette + toggles) ------------------- #
    st.sidebar.title('Visualization Controls')
    selected = st.sidebar.selectbox('Heat Source Palette', PALETTE, index=0)
    cmap = st.sidebar.selectbox('Colormap', CMAPS, index=6)
    show_colorscale = st.sidebar.checkbox('Show colorscale (colorbar)', value=True)
    show_axes_labels = st.sidebar.checkbox('Show axes labels', value=True)
    st.sidebar.caption(
        'Pick any heat source from the palette above. '
        'Toggle the colorbar and axis titles on/off with the checkboxes.'
    )

    st.title(TITLES[selected])

    cm1, cm2 = st.columns([0.2, 0.8])
    cm1.header('Parameters')

    # ----------------------------- Gaussian -------------------------------- #
    if selected == 'Gaussian':
        power = cm1.slider(r'''Power $$(P)$$''', 1, 500, 250, 1)
        eta = cm1.slider(r'''Efficiency $$(\eta)$$''', 0.0, 1.0, 0.9, 0.01)
        beam_radius = cm1.slider(r'''Beam Radius $$(r_G\ \mu m)$$''', 10.0, 75.0, 50.0, 0.1)
        A = cm1.slider(r'''Absorptivity $$(A)$$''', 0.00001, 5.0, 1.0, 0.1)
        Ca = cm1.slider(r'''Constant $$(C_a)$$''', 0.0000001, 4.0, 1.0, 0.1)
        Cb = cm1.slider(r'''Constant $$(C_b)$$''', 0.0000001, 4.0, 1.0, 0.1)

        Q, x, y = compute_gaussian(power, eta, beam_radius, A, Ca, Cb)
        cm1.write('Colormap: ' + cmap)
        cm1.write(r'$Q_{peak} =$  ' + f'{np.max(Q):.3e}' + r'  $W/m^2$')
        cm2.header(r'$Q =  \frac{C_aAP\eta}{\pi r_G^2 } \exp\left[-C_b(\frac{r^2}{r_G^2})\right]$')
        fig = build_surface_fig(Q, x, y, cmap, show_colorscale, show_axes_labels)
        cm2.plotly_chart(fig, width='stretch')

    # ------------------------ Super Gaussian (Flat Top) -------------------- #
    elif selected == 'Super Gaussian (Flat Top)':
        power = cm1.slider(r'''Power $$(P)$$''', 1, 500, 250, 1)
        eta = cm1.slider(r'''Efficiency $$(\eta)$$''', 0.0, 1.0, 0.9, 0.01)
        beam_radius = cm1.slider(r'''Beam Radius $$(r_G\ \mu m)$$''', 10.0, 75.0, 50.0, 0.1)
        A = cm1.slider(r'''Absorptivity $$(A)$$''', 0.00001, 5.0, 1.0, 0.1)
        Ca = cm1.slider(r'''Constant $$(C_a)$$''', 0.0000001, 4.0, 1.0, 0.1)
        Cb = cm1.slider(r'''Constant $$(C_b)$$''', 0.0000001, 4.0, 1.0, 0.1)
        k = cm1.slider(r'''Constant $$(k)$$''', 0.0000001, 10.0, 4.2, 0.1)

        Q, x, y = compute_super_gaussian(power, eta, beam_radius, A, Ca, Cb, k)
        cm1.write('Colormap: ' + cmap)
        cm1.write(r'$\Gamma(1/k) = $ ' + f'{math.gamma(1 / k):.3f}')
        cm1.write(r'$Q_{peak} =$  ' + f'{np.max(Q):.3e}' + r'  $W/m^2$')
        cm3, cm4 = cm2.columns([0.5, 0.5])
        cm3.header(r'$Q =  \frac{(C_a)^{1/k}kAP\eta}{\pi r_G^2 \Gamma(1/k)} \exp\left[-C(\frac{r^2}{r_G^2})^{k}\right]$')
        cm4.header(r'$\Gamma(1/k) =  \int_0^\infty t^{\frac{1}{k}-1} e^{-t} dt$')
        fig = build_surface_fig(Q, x, y, cmap, show_colorscale, show_axes_labels)
        cm2.plotly_chart(fig, width='stretch')

    # -------------------------------- Ring --------------------------------- #
    elif selected == 'Ring':
        power = cm1.slider(r'''Power $$(P)$$''', 1, 500, 250, 1)
        eta = cm1.slider(r'''Efficiency $$(\eta)$$''', 0.0, 1.0, 0.9, 0.01)
        beam_radius = cm1.slider(r'''Ring Radius $$(r_r\ \mu m)$$''', 10.0, 75.0, 50.0, 0.1)
        beam_half_thickness = cm1.slider(r'''Beam half thickness $$(r_t\ \mu m)$$''', 1.0, 25.0, 5.0, 0.1)
        A = cm1.slider(r'''Absorptivity $$(A)$$''', 0.00001, 5.0, 1.0, 0.1)
        Ca = cm1.slider(r'''Constant $$(C_a)$$''', 0.0000001, 4.0, 2.0, 0.1)
        Cb = cm1.slider(r'''Constant $$(C_b)$$''', 0.0000001, 4.0, 2.0, 0.1)

        Q, x, y = compute_ring(power, eta, beam_radius, beam_half_thickness, A, Ca, Cb)
        cm1.write('Cmap: ' + cmap)
        cm1.write(r'$Q_{peak} =$  ' + f'{np.max(Q):.3e}' + r'  $W/m^2$')
        cm2.header(r'$Q =  \frac{C_aAP\eta}{\pi r_t^2 \text{Y}(r_r,r_t)} \exp\left[-C_b\left(\frac{(r-r_r)^2}{r_t^2}\right)\right]$')
        cm2.write(r'$\text{Y}(r_r,r_t) =  \exp\left(\frac{-2r_r^2}{r_t^2}\right) +\frac{2r_r}{r_t}\sqrt{\frac{\pi}{2}}\, \text{erfc}(\frac{-\sqrt{2}r_r}{r_t}) $')
        fig = build_surface_fig(Q, x, y, cmap, show_colorscale, show_axes_labels)
        cm2.plotly_chart(fig, width='stretch')

    # ------------------------------- Bessel -------------------------------- #
    elif selected == 'Bessel':
        P = cm1.slider(r'Power [P]', 1, 1000, 250, 1)
        eta = cm1.slider(r'Efficiency $[\eta]$', 0.0, 1.0, 0.9, 0.0001)
        rG = cm1.slider(r'''Gaussian Beam Radius $$(r_G\ \mu m)$$''', 1.0, 75.0, 20.0, 0.1)
        rr1 = cm1.slider(r'''Ring 1 radius $$(Rr_1\ \mu m)$$''', 1.0, 100.0, 35.0, 0.1)
        rt1 = cm1.slider(r'''Ring 1 half thickness $$(r_{t1}\ \mu m)$$''', 1.0, 50.0, 5.0, 0.01)
        rr2 = cm1.slider(r'''Ring 2 radius $$(Rr_2\ \mu m)$$''', 1.0, 100.0, 43.0, 0.1)
        rt2 = cm1.slider(r'''Ring 2 half thickness $$(r_{t2}\ \mu m)$$''', 1.0, 25.0, 3.0, 0.01)
        rr3 = cm1.slider(r'''Ring 3 radius $$(Rr_3\ \mu m)$$''', 1.0, 100.0, 48.0, 0.1)
        rt3 = cm1.slider(r'''Ring 3 half thickness $$(r_{t3}\ \mu m)$$''', 1.0, 15.0, 2.0, 0.01)
        a0 = cm1.slider(r'P$_{G} \, proportion \, \, (a_0)$', 0.0, 1.0, 0.72, 0.01)
        a1 = cm1.slider(r'P$_{R1} \, proportion \, \, (a_1)$', 0.0, a0, 0.16, 0.01)
        a2 = cm1.slider(r'P$_{R2} \, proportion \, \, (a_2)$', 0.0, a1, 0.08, 0.01)
        k = cm1.slider(r'''SGaussian Order $$(k )$$''', 0.1, 10.0, 1.0, 0.1)
        A = cm1.slider(r'''Absorptivity $$(A )$$''', 0.00001, 5.0, 1.0, 0.1)
        C1 = cm1.slider(r'''Constant $$(C_1)$$''', 0.0000001, 4.0, 1.0, 0.1)
        C2 = cm1.slider(r'''Constant $$(C_2)$$''', 0.0000001, 4.0, 1.0, 0.1)

        Q, x, y, parts = compute_bessel(
            P, eta, rG, rr1, rt1, rr2, rt2, rr3, rt3, a0, a1, a2, k, A, C1, C2
        )
        Q1, Q2, Q3, Q4 = parts
        cm1.write('Cmap: ' + cmap)
        cm1.write(r'$a_0 + a_1 + a_2 + a_3 = 1$')
        cm1.write(r'Q$_G^{peak}$: ' + f'{np.max(Q1):.3e}' + r'  $W/m^2$')
        cm1.write(r'Q$_{R1}^{peak}$: ' + f'{np.max(Q2):.3e}' + r'  $W/m^2$')
        cm1.write(r'Q$_{R2}^{peak}$: ' + f'{np.max(Q3):.3e}' + r'  $W/m^2$')
        cm1.write(r'Q$_{R3}^{peak}$: ' + f'{np.max(Q4):.3e}' + r'  $W/m^2$')
        cm2.subheader(r'$Q = Q_G + \displaystyle \sum _{i=1}^{n} Q_{R_i}$')
        cm3, cm4 = cm2.columns([0.5, 0.5])
        cm3.subheader(r'$Q_G = \frac{A^{1/k}k}{\Gamma(1/k)} \frac{a_0P\eta C1}{\pi r_G^2} \exp\left[-C_2\left(\frac{r^2}{r_G^2}\right)^k\right]$')
        cm4.subheader(r'$Q_{R_n} =  \frac{a_nP\eta C_1}{\pi r_{t_n}^2 \text{Y}(r_{r_n},r_{t_n})} \exp\left[-C_2\left(\frac{(r-r_{r_n})^2}{r_{t_n}^2}\right)\right]$')
        fig = build_surface_fig(Q, x, y, cmap, show_colorscale, show_axes_labels,
                                eye=dict(x=1.5, y=0.5, z=1.5))
        cm2.plotly_chart(fig, width='stretch')

    # ------------------------- Double Ellipsoid ---------------------------- #
    elif selected == 'Double Ellipsoid':
        power = cm1.slider(r'''Power $$(P)$$''', 1, 500, 250, 1)
        eta = cm1.slider(r'''Efficiency $$(\eta)$$''', 0.0, 1.0, 0.9, 0.1)
        a_f = cm1.slider(r'$a_f \, \, [\mu m]$', 1.0, 75.0, 50.0, 0.1)
        a_r = cm1.slider(r'$a_r \, \, [\mu m]$', 1.0, 75.0, 15.0, 0.1)
        b = cm1.slider(r'$b \,\, [\mu m]$', 1.0, 50.0, 35.0, 0.1)
        A = cm1.slider(r'''Absorptivity $$(A)$$''', 0.00001, 5.0, 1.0, 0.1)
        Cb = cm1.slider(r'''Constant $$(C_b)$$''', 0.0000001, 4.0, 3.0, 0.1)
        k = cm1.slider(r'''Constant $$(k)$$''', 0.0000001, 10.0, 4.2, 0.1)  # kept for parity with original UI

        Q, x, y = compute_double_ellipsoid(power, eta, a_f, a_r, b, A, Cb)
        cm1.write('Cmap: ' + cmap)
        cm1.write(r'$Q_{peak} =$  ' + f'{np.max(Q):.3e}' + r'  $W/m^2$')
        cm3, cm4, cm5 = cm2.columns([0.2, 0.4, 0.4])
        cm3.subheader(r'$Q = Q_f + Q_r $')
        cm4.subheader(r'''$$Q_f =  \frac{C_a AP\eta f_f}{a_f b \pi \sqrt{\pi} } \exp\left[-C_b\left(\frac{x^2}{a_f^2} + \frac{y^2}{b^2}\right)\right]   $$''')
        cm5.subheader(r'''$$Q_r =  \frac{C_a AP\eta f_r}{a_r b \pi \sqrt{\pi} } \exp\left[-C_b\left(\frac{x^2}{a_r^2} + \frac{y^2}{b^2}\right)\right]   $$''')
        cm3.subheader(r'$f_{f|r} = \frac{2a_{f|r}}{a_f + a_r}$')
        cm4.write(r'$C_a = 6\sqrt{3}$')
        fig = build_surface_fig(Q, x, y, cmap, show_colorscale, show_axes_labels,
                                eye=dict(x=1.5, y=0.5, z=1.5))
        cm2.plotly_chart(fig, width='stretch')

    # ------------------------------- Torus --------------------------------- #
    elif selected == 'Torus':
        power = cm1.slider(r'''Power $$(P)$$''', 1, 500, 250, 1)
        eta = cm1.slider(r'''Efficiency $$(\eta)$$''', 0.0, 1.0, 0.9, 0.01)
        beam_radius = cm1.slider(r'''Ring Radius $$(r_r\ \mu m)$$''', 10.0, 75.0, 40.0, 0.1)
        beam_half_thickness = cm1.slider(r'''Beam half thickness $$(r_t\ \mu m)$$''', 1.0, 25.0, 10.0, 0.1)
        A = cm1.slider(r'''Absorptivity $$(A)$$''', 0.00001, 5.0, 1.0, 0.1)
        Ca = cm1.slider(r'''Constant $$(C_a)$$''', 0.0000001, 4.0, 1.0, 0.1)
        Cb = cm1.slider(r'''Constant $$(C_b)$$''', 0.0000001, 4.0, 1.0, 0.1)

        Q, x, y, Y = compute_torus(power, eta, beam_radius, beam_half_thickness, A, Ca, Cb)
        cm1.write('Cmap: ' + cmap)
        cm1.write(r'$Q_{peak} =$  ' + f'{np.max(Q):.3e}' + r'  $W/m^2$')
        cm1.write(r'Y =  ' + f'{Y:.3f}')
        cm2.header(r'$Q =  \frac{C_aAP\eta}{\pi r_t^2 \text{Y}(r_r,r_t)} \exp\left[-C_b\left(\frac{(r-r_r)^2}{r_t^2}\right)\right]$')
        cm2.write(r'$\text{Y}(r_r,r_t) =  \exp\left(\frac{-r_r^2}{2r_t^2}\right) +\frac{r_r}{r_t}\sqrt{\frac{\pi}{2}}\, \text{erfc}(\frac{-r_r}{\sqrt{2}r_t}) $')
        fig = build_surface_fig(Q, x, y, cmap, show_colorscale, show_axes_labels)
        cm2.plotly_chart(fig, width='stretch')

    # --------------------------- Gaussian (Real) --------------------------- #
    elif selected == 'Gaussian (Real)':
        power = cm1.slider(r'''Power $$(P) \, W $$''', 1, 500, 250, 1)
        eta = cm1.slider(r'''Efficiency $$(\eta)$$''', 0.0, 1.0, 0.8, 0.01)
        beam_radius = cm1.slider(r'''Beam Radius $$(r_G\ \mu m)$$''', 10.0, 75.0, 50.0, 0.1)
        A = cm1.slider(r'''Absorptivity $$(A \times 10^7/m)$$''', 0.00001, 20.0, 8.50, 0.1)
        Ca = cm1.slider(r'''Constant $$(C_a)$$''', 0.0000001, 4.0, 1.595769122, 0.1)
        Cb = cm1.slider(r'''Constant $$(C_b)$$''', 0.0000001, 4.0, 2.0, 0.1)

        A_eff = A * 1e7 / 1e6
        Q, x, y = compute_gaussian(power, eta, beam_radius, A_eff, Ca, Cb, factor=1.0e-4)
        cm1.write('Colormap: ' + cmap)
        cm1.write(r'$Q_{peak} =$  ' + f'{np.max(Q):.3e}' + r'  $W/m^2$')
        cm2.header(r'$Q =  \frac{C_aAP\eta}{\pi r_G^2 } \exp\left[-C_b(\frac{r^2}{r_G^2})\right]$')
        fig = build_surface_fig(Q, x, y, cmap, show_colorscale, show_axes_labels)
        cm2.plotly_chart(fig, width='stretch')

    # --------------------- Super Gaussian (Real) --------------------------- #
    elif selected == 'Super Gaussian (Real)':
        power = cm1.slider(r'''Power $$(P) \, W $$''', 1, 500, 250, 1)
        eta = cm1.slider(r'''Efficiency $$(\eta)$$''', 0.0, 1.0, 0.8, 0.01)
        beam_radius = cm1.slider(r'''Beam Radius $$(r_G\ \mu m)$$''', 10.0, 75.0, 50.0, 0.1)
        A = cm1.slider(r'''Absorptivity $$(A \times 10^7/m)$$''', 0.00001, 20.0, 8.50, 0.1)
        Ca = cm1.slider(r'''Constant $$(C_a)$$''', 0.0000001, 4.0, 1.595769122, 0.1)
        Cb = cm1.slider(r'''Constant $$(C_b)$$''', 0.0000001, 4.0, 2.0, 0.1)
        k = cm1.slider(r'''Constant $$(k)$$''', 0.0000001, 10.0, 4.2, 0.1)

        A_eff = A * 1e7 / 1e6
        Q, x, y = compute_super_gaussian(power, eta, beam_radius, A_eff, Ca, Cb, k, factor=1.0e-4)
        cm1.write('Colormap: ' + cmap)
        cm1.write(r'$\Gamma(1/k) = $ ' + f'{math.gamma(1 / k):.3f}')
        cm1.write(r'$Q_{peak} =$  ' + f'{np.max(Q):.3e}' + r'  $W/m^2$')
        cm3, cm4 = cm2.columns([0.5, 0.5])
        cm3.header(r'$Q =  \frac{(C_a)^{1/k}kAP\eta}{\pi r_G^2 \Gamma(1/k)} \exp\left[-C(\frac{r^2}{r_G^2})^{k}\right]$')
        cm4.header(r'$\Gamma(1/k) =  \int_0^\infty t^{\frac{1}{k}-1} e^{-t} dt$')
        fig = build_surface_fig(Q, x, y, cmap, show_colorscale, show_axes_labels)
        cm2.plotly_chart(fig, width='stretch')

    # ----------------------------- Ring (Real) ----------------------------- #
    elif selected == 'Ring (Real)':
        power = cm1.slider(r'''Power $$(P) \, W $$''', 1.0, 500.0, 250.0, 1.0)
        eta = cm1.slider(r'''Efficiency $$(\eta)$$''', 0.0, 1.0, 0.8, 0.01)
        beam_radius = cm1.slider(r'''Ring Radius $$(r_r\ \mu m)$$''', 10.0, 75.0, 50.0, 0.1)
        beam_half_thickness = cm1.slider(r'''Ring Beam thickness $$(r_t\ \mu m)$$''', 1.0, 25.0, 5.0, 0.1)
        A = cm1.slider(r'''Absorptivity $$(A \times 10^7/m)$$''', 0.00001, 20.0, 8.50, 0.1)
        Ca = cm1.slider(r'''Constant $$(C_a)$$''', 0.0000001, 4.0, 1.595769122, 0.1)
        Cb = cm1.slider(r'''Constant $$(C_b)$$''', 0.0000001, 4.0, 2.0, 0.1)

        A_eff = A * 1e7 / 1e6
        Q, x, y = compute_ring(power, eta, beam_radius, beam_half_thickness,
                               A_eff, Ca, Cb, factor=1.0e-4)
        cm1.write('Cmap: ' + cmap)
        cm1.write(r'$Q_{peak} =$  ' + f'{np.max(Q):.3e}' + r'  $W/m^2$')
        cm2.header(r'$Q =  \frac{C_aAP\eta}{\pi r_t^2 \text{Y}(r_r,r_t)} \exp\left[-C_b\left(\frac{(r-r_r)^2}{r_t^2}\right)\right]$')
        cm2.write(r'$\text{Y}(r_r,r_t) =  \exp\left(\frac{-2r_r^2}{r_t^2}\right) +\frac{2r_r}{r_t}\sqrt{\frac{\pi}{2}}\, \text{erfc}(\frac{-\sqrt{2}r_r}{r_t}) $')
        fig = build_surface_fig(Q, x, y, cmap, show_colorscale, show_axes_labels)
        cm2.plotly_chart(fig, width='stretch')

    # ---------------------------- Bessel (Real) ---------------------------- #
    elif selected == 'Bessel (Real)':
        P = cm1.slider(r'Power [P] \, W ', 1.0, 1000.0, 250.0, 1.0)
        eta = cm1.slider(r'Efficiency $[\eta]$', 0.0, 1.0, 0.8, 0.0001)
        rG = cm1.slider(r'''Gaussian Beam Radius $$(r_G\ \mu m)$$''', 1.0, 75.0, 35.0, 0.1)
        r1 = cm1.slider(r'''Ring 1 radius $$(Rr_1\ \mu m)$$''', 1.0, 100.0, 40.0, 0.1)
        rT1 = cm1.slider(r'''Ring 1 half thickness $$(r_{t1}\ \mu m)$$''', 1.0, 50.0, 10.0, 0.01)
        r2 = cm1.slider(r'''Ring 2 radius $$(Rr_2\ \mu m)$$''', 1.0, 100.0, 50.0, 0.1)
        rT2 = cm1.slider(r'''Ring 2 half thickness $$(r_{t2}\ \mu m)$$''', 1.0, 25.0, 5.0, 0.01)
        a0 = cm1.slider(r'P$_{G} \, proportion \, \, (a_0)$', 0.0, 1.0, 0.69, 0.01)
        a1 = cm1.slider(r'P$_{R1} \, proportion \, \, (a_1)$', 0.0, a0, 0.23, 0.01)
        A = cm1.slider(r'''Absorptivity $$(A \times 10^7/m)$$''', 0.00001, 20.0, 8.50, 0.1)
        C1 = cm1.slider(r'''Constant $$(C_1)$$''', 0.0000001, 4.0, 1.595769122, 0.1)
        C2 = cm1.slider(r'''Constant $$(C_2)$$''', 0.0000001, 4.0, 2.0, 0.1)

        Q, x, y, parts = compute_bessel_real(P, eta, rG, r1, rT1, r2, rT2, A, C1, C2, a0, a1)
        Q0, Q1, Q2 = parts
        cm1.write('Cmap: ' + cmap)
        cm1.write(r'$a_0 + a_1 + a_2 = 1$')
        cm1.write(r'Q$_G^{peak}$: ' + f'{np.max(Q0):.3e}' + r'  $W/m^2$')
        cm1.write(r'Q$_{R1}^{peak}$: ' + f'{np.max(Q1):.3e}' + r'  $W/m^2$')
        cm1.write(r'Q$_{R2}^{peak}$: ' + f'{np.max(Q2):.3e}' + r'  $W/m^2$')
        cm2.subheader(r'$Q = Q_G + \displaystyle \sum _{i=1}^{n} Q_{R_i}$')
        cm3, cm4 = cm2.columns([0.5, 0.5])
        cm3.subheader(r'$Q_G = \frac{a_0P\eta C_1}{\pi r_G^2} \exp\left[-C_2\left(\frac{r^2}{r_G^2}\right)\right]$')
        cm4.subheader(r'$Q_{R_n} =  \frac{a_nP\eta C_1}{\pi r_{t_n}^2 \text{Y}(r_{r_n},r_{t_n})} \exp\left[-C_2\left(\frac{(r-r_{r_n})^2}{r_{t_n}^2}\right)\right]$')
        fig = build_surface_fig(Q, x, y, cmap, show_colorscale, show_axes_labels,
                                eye=dict(x=1.5, y=0.5, z=1.5))
        cm2.plotly_chart(fig, width='stretch')


if __name__ == '__main__':
    main()
