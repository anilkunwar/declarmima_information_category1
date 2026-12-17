"""Melt-pool temperature solver - FFT/DCT spectral (ETD1) with 3D visualization.
SINGLE-FILE build: publication rendering helpers (formerly viz.py) merged below.

Run:  streamlit run app.py
Deps: pip install numpy pandas streamlit plotly scipy matplotlib kaleido
      (scikit-image optional: watertight marching-cubes shells; kaleido optional: PNG/SVG export)

Self-contained: DCT-II diagonalizes the Neumann (adiabatic) Laplacian exactly, so
diffusion is integrated by an ETD1 exponential integrator -> unconditionally stable,
no CFL. Inconel-625 thermophysical constants and the LENS-style laser-deposition model
(surface flux + powder sink + apparent-cp latent heat) are hard-coded below.
"""
import itertools

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy.fft import dctn, idctn, rfft, rfftfreq

try:
    import matplotlib as _mpl
    _HAVE_MPL = True
except Exception:
    _HAVE_MPL = False

# optional: scikit-image gives watertight marching-cubes boundary meshes.
# Falls back to plotly Isosurface(isomin==isomax) if unavailable.
try:
    from skimage.measure import marching_cubes
    HAVE_SK = True
except Exception:
    HAVE_SK = False

# --------------------------- physical constants ---------------------------
RHO, CS, CL, LM = 8440.0, 600.0, 750.0, 2.9e5   # density, cp_s, cp_l, latent heat
TS, TL, T0, SIG = 1290.0, 1350.0, 25.0, 5.67e-8  # solidus, liquidus, ambient, Stefan-Boltzmann


# --------------------------- rendering helpers (merged viz.py) ------------
# 50+ colormaps (matplotlib names; "_r" reverses)
CM_GROUPS = {
    "Perceptual (print-safe)": ["viridis", "plasma", "inferno", "magma", "cividis"],
    "Classic / rainbow": ["rainbow", "jet", "turbo", "nipy_spectral", "gist_rainbow",
                          "hsv", "prism", "twilight", "twilight_shifted"],
    "Heat / metal / diverging": ["hot", "coolwarm", "bwr", "seismic", "RdBu", "RdYlBu",
                                 "Spectral", "RdYlGn", "brg", "copper", "bone", "gray",
                                 "ocean", "terrain", "gist_earth", "gist_heat",
                                 "gist_stern", "gnuplot", "gnuplot2"],
    "Matplotlib sequential": ["Blues", "Reds", "Greens", "Oranges", "YlOrRd", "YlGnBu",
                              "PuBuGn", "BuPu", "OrRd", "YlOrBr", "YlGn", "PuRd",
                              "RdPu", "PuBu", "GnBu", "BuGn"],
    "Old-school": ["cool", "spring", "summer", "autumn", "winter", "binary", "gray_r"],
}
CM_NAMES = [n for g in CM_GROUPS.values() for n in g]
CM_LABELS = [f"{n}  ({g.split(' ')[0]})" for g, ns in CM_GROUPS.items() for n in ns]


def colorscale(name, n=256):
    """matplotlib colormap -> plotly list-of-lists. Falls back to plotly built-in."""
    if _HAVE_MPL:
        base = name[:-2] if name.endswith("_r") else name
        if base in _mpl.colormaps:
            cmap = _mpl.colormaps[base]
            if name.endswith("_r"):
                cmap = cmap.reversed()
            rgba = cmap(np.linspace(0, 1, n))
            return [[i / (n - 1), f"rgb({int(r*255)},{int(g*255)},{int(b*255)})"]
                    for i, (r, g, b, _) in enumerate(rgba)]
    return name


def cbar(title="Temperature T (°C)", fs=12, thickness=15, length=0.82):
    return dict(title=dict(text=title, side="right", font=dict(size=fs)),
                tickfont=dict(size=fs - 1), tickformat=".0f",
                thickness=thickness, len=length, x=1.03, xpad=8,
                outlinewidth=0, bgcolor="rgba(0,0,0,0)")


def apply_theme(fig, font="DejaVu Sans", fs=12, scene3d=False):
    fig.update_layout(font=dict(family=font, size=fs, color="#1a1a1a"),
                      paper_bgcolor="white", plot_bgcolor="white",
                      title_font=dict(size=fs + 4, color="#000"),
                      legend=dict(font=dict(size=max(9, fs - 2)),
                                  bgcolor="rgba(255,255,255,0.75)"),
                      hoverlabel=dict(font=dict(family=font, size=fs)))
    if scene3d:
        ax = dict(showbackground=True, backgroundcolor="rgb(250,250,252)",
                  gridcolor="#c9c9d2", zerolinecolor="#c9c9d2",
                  showline=True, linecolor="#333", linewidth=1.2,
                  tickfont=dict(size=fs - 1), title_font=dict(size=fs))
        fig.update_layout(scene=dict(xaxis=ax, yaxis=ax, zaxis=ax))
    else:
        for a in ("xaxis", "yaxis"):
            fig.update_layout(**{a: dict(showline=True, mirror=True, linewidth=1.1,
                linecolor="#333", gridcolor="#ececec", zeroline=False,
                ticks="outside", ticklen=4, tickwidth=1,
                tickfont=dict(size=fs - 1), title_font=dict(size=fs))})


def wireframe(x0, x1, y0, y1, z0, z1, color="#444444", width=2.5):
    """12 edges of the domain box as one Scatter3d (None-separated segments)."""
    pts = []
    corners = list(itertools.product([x0, x1], [y0, y1], [z0, z1]))
    edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7),
             (0, 4), (1, 5), (2, 6), (3, 7)]
    for e in edges:
        p, q = corners[e[0]], corners[e[1]]
        pts += [p, q, (None, None, None)]
    X = [p[0] for p in pts]; Y = [p[1] for p in pts]; Z = [p[2] for p in pts]
    return go.Scatter3d(x=X, y=Y, z=Z, mode="lines",
                        line=dict(color=color, width=width),
                        hoverinfo="skip", showlegend=False)


def scale_bar(x0, y0, z, length_mm, label="1 mm"):
    return [go.Scatter3d(x=[x0, x0 + length_mm], y=[y0, y0], z=[z, z], mode="lines",
                         line=dict(color="black", width=6), hoverinfo="skip",
                         showlegend=False),
            go.Scatter3d(x=[x0 + length_mm / 2], y=[y0], z=[z], mode="text",
                         text=[label], textfont=dict(size=11, color="black"),
                         hoverinfo="skip", showlegend=False)]


def export_image(fig, fmt="png", w=1400, h=850, scale=3):
    kw = dict(format=fmt, width=w, height=h)
    if fmt == "png":
        kw["scale"] = scale
    return fig.to_image(**kw)


# --------------------------- material model -------------------------------
def ceff(T, latent):
    """Apparent heat capacity: bumps cp inside the mushy zone to absorb latent heat."""
    if not latent:
        return np.where(T < TL, CS, CL)
    return np.where(T < TS, CS,
           np.where(T > TL, CL, 0.5 * (CS + CL) + LM / (TL - TS)))


def qpowder(T, Qm):
    """Enthalpy carried away by depositing powder at mass flux Qm (volumetric sink)."""
    cm = 0.5 * (CS + CL) + LM / (TL - TS)
    return Qm * np.where(T < TS, (T - T0) * CS,
           np.where(T > TL, (TS - T0) * CS + (T - TL) * CL + LM,
                    (TS - T0) * CS + (T - TS) * cm))


def peak_of(S):
    """Sub-cell parabolic peak refinement on a 2D surface field."""
    i, j = np.unravel_index(np.argmax(S), S.shape)
    Tp = S[i, j]
    for idx, nn, get in ((i, S.shape[0], lambda a: S[a, j]),
                         (j, S.shape[1], lambda a: S[i, a])):
        if 0 < idx < nn - 1:
            tm, t0_, tp_ = get(idx - 1), get(idx), get(idx + 1)
            den = tm - 2 * t0_ + tp_
            if den < -1e-9:
                Tp += -(tp_ - tm) ** 2 / (8 * den)
    return Tp


# --------------------------- spectral solver ------------------------------
def solve(v, t_on, t_cool, Lx, Ly, Lz, dx, x0, P, A, r0, k_eff, h, eps, Qm,
          latent, pulsed, period, duty, nframes=40, progress=None):
    """ETD1 spectral solver on a Neumann box. Returns 2D surface + 3D volume history."""
    nx, ny, nz = int(round(Lx / dx)), int(round(Ly / dx)), int(round(Lz / dx))
    lam = lambda N: (2 * np.cos(np.pi * np.arange(N) / N) - 2) / dx ** 2
    L3 = lam(nx)[:, None, None] + lam(ny)[None, :, None] + lam(nz)[None, None, :]
    a0 = k_eff / (RHO * CS)
    dt = min(0.5 * dx / max(v, 1e-9), 1.5e-3 if latent else 8e-3)
    if pulsed:
        dt = min(dt, period / 8)          # resolve pulse gating (no silent aliasing)
    z = a0 * L3 * dt
    E = np.exp(z)
    Phi = np.where(np.abs(z) > 1e-12, dt * np.expm1(z) / np.where(z == 0, 1, z), dt)
    X, Y = np.meshgrid((np.arange(nx) + .5) * dx, (np.arange(ny) + .5) * dx, indexing="ij")
    T = np.full((nx, ny, nz), T0)
    q0 = 2 * A * P / (np.pi * r0 ** 2)
    nsteps = max(2, int((t_on + t_cool) / dt))
    every = max(1, nsteps // nframes)
    n_on = int(t_on / dt)
    iprobe = int(round((x0 + 0.5 * v * t_on) / dx)) if v > 0 else int(round(x0 / dx))
    iprobe = min(nx - 1, max(0, iprobe))

    th, ph, pr, frames, frames3d, peak_xyz, tf, snap = [], [], [], [], [], [], [], None

    for n in range(nsteps):
        t = n * dt
        c = ceff(T, latent); alpha = k_eff / (RHO * c)
        Th = dctn(T, type=2, norm="ortho")
        lap = idctn(L3 * Th, type=2, norm="ortho")
        Nl = (alpha - a0) * lap
        Tsu = T[:, :, 0]; xc = x0 + v * min(t, t_on)
        gate = (t % period < duty * period) if pulsed else True
        q = q0 * np.exp(-2 * ((X - xc) ** 2 + Y ** 2) / r0 ** 2) if (t < t_on and gate) else 0.
        qnet = (q - qpowder(Tsu, Qm) - h * (Tsu - T0)
                - eps * SIG * ((Tsu + 273.15) ** 4 - (T0 + 273.15) ** 4))
        Nl[:, :, 0] += qnet / (RHO * c[:, :, 0] * dx)
        T = idctn(E * Th + Phi * dctn(Nl, type=2, norm="ortho"), type=2, norm="ortho")

        # face-extrapolated surface temperature (half-cell correction)
        S = Tsu + qnet * dx / (2 * k_eff)

        # 3D display volume: face value at z=0 + cell centers below (nz+1 layers)
        vdisp = np.concatenate([S[:, :, None], T], axis=2)

        # 3D peak location (mm); face at z=0, cells at (k-0.5)*dx
        pi, pj, pk = np.unravel_index(np.argmax(vdisp), vdisp.shape)
        zpk = 0.0 if pk == 0 else (pk - 0.5) * dx * 1e3
        peak_xyz.append(((pi + .5) * dx * 1e3, (pj + .5) * dx * 1e3, zpk))

        th.append(t); ph.append(peak_of(S)); pr.append(S[iprobe, 0])

        if n % every == 0 or n == nsteps - 1:
            frames.append(S.astype(np.float32))
            frames3d.append(vdisp.astype(np.float32))
            tf.append(t)
        if n == n_on - 1:
            snap = S.copy()
        if progress is not None and n % 20 == 0:
            progress(n / nsteps)

    return dict(
        t=np.array(th), peak=np.array(ph), probe=np.array(pr),
        frames=np.array(frames), frames3d=np.array(frames3d),
        peak_xyz=np.array(peak_xyz), tf=np.array(tf), snap=snap,
        dx=dx, dt=dt, nsteps=nsteps, x0=x0, v=v, t_on=t_on,
        nx=nx, ny=ny, nz=nz,
    )


# --------------------------- 3D figure builder ----------------------------
def _z_coords(r, nz):
    """Ghost-face layout (nz+1 layers: face at z=0 + cell centers) or legacy layout."""
    dxmm = r["dx"] * 1e3
    if nz == r.get("nz", nz - 1) + 1:
        return np.r_[0.0, (np.arange(nz - 1) + 0.5) * dxmm], True
    return (np.arange(nz) + 0.5) * dxmm, False


def _iso_mesh(vol, level, dxmm, ghost):
    """Watertight marching-cubes mesh; cold padding closes surfaces at domain edges."""
    pad = np.pad(vol, 1, constant_values=T0)
    v, f, _, _ = marching_cubes(pad, level=level, spacing=(dxmm,) * 3)
    v -= dxmm                                   # undo padding offset
    if ghost:                                   # first interval is dx/2, not dx
        z = v[:, 2]
        v[:, 2] = np.where(z < dxmm, 0.5 * z, z - 0.5 * dxmm)
    return v, f


def build_3d_figure(r, idx, mode="Thermal shells", show_surface=True, show_traj=True,
                    cmap="inferno", range_mode="fixed 400-max", pub=True, fs=12):
    """3D melt-pool view with a shared, frame-stable temperature colorbar.

    mode: "Thermal shells" (nested iso-T onion + crisp boundaries),
          "Volume" (opacity-mapped hot core), "Cutaway" (orthogonal slices).
    """
    vol = r["frames3d"][idx]
    nx, ny, nz = vol.shape
    dxmm = r["dx"] * 1e3
    xs = (np.arange(nx) + 0.5) * dxmm
    ys = (np.arange(ny) + 0.5) * dxmm
    zs, ghost = _z_coords(r, nz)
    CSMAP = colorscale(cmap)          # local name avoids shadowing global CS (cp_s)
    CB = cbar(fs=fs)

    # color range selectable so the cold bulk is not clamped to the bottom color
    T_hi = float(max(r["peak"].max(), TL + 50))
    if range_mode == "fixed 400-max":
        T_lo = 400.0
    elif range_mode == "T0-max":
        T_lo = T0
    else:
        T_lo = float(vol.min())

    fig = go.Figure()
    cb_used = False

    max_pts = 45000 if mode == "Volume" else 90000
    stride = max(1, int(np.ceil(nx * ny * nz / max_pts)))
    vx = vol[::stride]
    Xg, Yg, Zg = np.meshgrid(xs[::stride], ys, zs, indexing="ij")
    fx, fy, fz, fv = Xg.ravel(), Yg.ravel(), Zg.ravel(), vx.ravel()
    no_caps = dict(x_show=False, y_show=False, z_show=False)
    LIGHT = dict(ambient=0.55, diffuse=0.85, specular=0.45, roughness=0.35, fresnel=0.15)

    # --- temperature field (this is what carries the colorbar) ---
    if mode == "Thermal shells" and vol.max() > T_lo:
        fig.add_trace(go.Isosurface(
            x=fx, y=fy, z=fz, value=fv, isomin=T_lo, isomax=T_hi,
            surface=dict(count=7, fill=0.35, pattern="all"), caps=no_caps,
            colorscale=CSMAP, cmin=T_lo, cmax=T_hi, opacity=0.45,
            showscale=True, colorbar=CB, name="iso-T shells",
            hovertemplate="T=%{value:.0f} °C<extra></extra>"))
        cb_used = True
    elif mode == "Volume" and vol.max() > T_lo:
        fig.add_trace(go.Volume(
            x=fx, y=fy, z=fz, value=fv, isomin=T_lo, isomax=T_hi,
            opacity=0.12, surface_count=16, colorscale=CSMAP, cmin=T_lo, cmax=T_hi,
            opacityscale=[[0, 0], [0.2, 0], [0.45, 0.3], [1, 0.9]], caps=no_caps,
            showscale=True, colorbar=CB, name="T volume"))
        cb_used = True
    elif mode == "Cutaway":
        ipk = int(np.unravel_index(np.argmax(vol), vol.shape)[0])
        # y=0 symmetry plane (carries colorbar) + contour lines for readability
        Xc, Zc = np.meshgrid(xs, zs, indexing="ij")
        fig.add_trace(go.Surface(x=Xc, y=np.zeros_like(Xc), z=Zc,
            surfacecolor=np.clip(vol[:, 0, :], T_lo, T_hi), colorscale=CSMAP,
            cmin=T_lo, cmax=T_hi, showscale=True, colorbar=CB, opacity=0.97,
            contours=dict(z=dict(show=True, color="rgba(255,255,255,0.55)", width=1)),
            name="y=0 cut"))
        cb_used = True
        # x-cut through the peak — outlined + labeled so it is clearly visible
        Yc2, Zc2 = np.meshgrid(ys, zs, indexing="ij")
        fig.add_trace(go.Surface(x=np.full_like(Yc2, xs[ipk]), y=Yc2, z=Zc2,
            surfacecolor=np.clip(vol[ipk], T_lo, T_hi), colorscale=CSMAP,
            cmin=T_lo, cmax=T_hi, showscale=False, opacity=0.9,
            contours=dict(z=dict(show=True, color="rgba(255,255,255,0.45)", width=1)),
            name=f"x-cut @ {xs[ipk]:.1f} mm"))
        fig.add_trace(go.Scatter3d(   # outline of the x-cut plane
            x=[xs[ipk]] * 5, y=[ys[0], ys[-1], ys[-1], ys[0], ys[0]],
            z=[zs[0], zs[0], zs[-1], zs[-1], zs[0]], mode="lines",
            line=dict(color="#222", width=3), hoverinfo="skip", showlegend=False))

    # --- crisp melt-pool boundary shells (single color, no colorbar) ---
    for level, col, nm in ((TS, "rgba(255,70,70,0.55)", "Solidus 1290 °C"),
                           (TL, "rgba(255,190,40,0.7)", "Liquidus 1350 °C")):
        if vol.max() <= level:
            continue
        if HAVE_SK:
            vv, ff = _iso_mesh(vol, level, dxmm, ghost)
            if len(vv):
                fig.add_trace(go.Mesh3d(x=vv[:, 0], y=vv[:, 1], z=vv[:, 2],
                    i=ff[:, 0], j=ff[:, 1], k=ff[:, 2], color=col, opacity=0.55,
                    flatshading=True, lighting=LIGHT, name=nm,
                    hoverinfo="skip", showscale=False))
        else:  # fallback: exact single-level isosurface (isomin == isomax)
            fig.add_trace(go.Isosurface(x=fx, y=fy, z=fz, value=fv,
                isomin=level, isomax=level, surface=dict(count=1, fill=0.5),
                caps=no_caps, colorscale=[[0, col], [1, col]],
                showscale=False, name=nm))

    # --- top surface heatmap embedded at z=0 ---
    if show_surface:
        fig.add_trace(go.Surface(x=xs, y=ys, z=np.zeros((ny, nx)),
            surfacecolor=np.clip(vol[:, :, 0].T, T_lo, T_hi), colorscale=CSMAP,
            cmin=T_lo, cmax=T_hi, showscale=not cb_used, colorbar=CB,
            opacity=0.96, name="top surface T",
            hovertemplate="x=%{x:.2f} mm<br>y=%{y:.2f} mm<br>T=%{surfacecolor:.0f} °C<extra></extra>"))

    # --- domain wireframe box + 1 mm scale bar ---
    fig.add_trace(wireframe(0, nx * dxmm, 0, ny * dxmm, 0, zs[-1] + 0.5 * dxmm))
    fig.add_traces(scale_bar(0.3 * nx * dxmm, ny * dxmm, zs[-1] + 0.9 * dxmm, 1.0))

    # --- peak trajectory: single color so it never fights the temperature colorbar ---
    if show_traj:
        mask = r["t"] <= r["tf"][idx] + 1e-12
        P = r["peak_xyz"][mask]
        if len(P):
            fig.add_trace(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="lines",
                line=dict(color="white", width=4), name="peak path", hoverinfo="skip"))
            fig.add_trace(go.Scatter3d(x=[P[-1, 0]], y=[P[-1, 1]], z=[P[-1, 2]],
                mode="markers", marker=dict(size=8, color="white", symbol="diamond",
                line=dict(width=2, color="black")),
                name=f"peak @ {r['tf'][idx] * 1e3:.0f} ms"))

    # --- 3D annotation pointing at the melt pool (scene.annotations, NOT layout) ---
    pi, pj, pk = np.unravel_index(np.argmax(vol), vol.shape)
    scene_annot = [dict(x=xs[pi], y=ys[pj], z=zs[pk], text="melt pool",
                        showarrow=True, arrowhead=2, arrowsize=1.4, arrowcolor="#222",
                        ax=-70, ay=-40, font=dict(size=fs, color="#111"))]

    fig.update_layout(
        uirevision="melt3d",                    # camera/zoom survive slider moves
        height=680, margin=dict(l=0, r=0, t=10, b=0),
        scene=dict(xaxis_title="x (mm)", yaxis_title="y (mm)",
                   zaxis_title="Depth z (mm)", zaxis=dict(autorange="reversed"),
                   aspectmode="data", annotations=scene_annot,
                   camera=dict(eye=dict(x=1.6, y=-1.4, z=0.9))),
        legend=dict(orientation="h", y=1.03, x=0))
    apply_theme(fig, font="Times New Roman" if pub else "DejaVu Sans",
                fs=fs, scene3d=True)
    return fig


def melt_pool_extent(vol, dx, zs):
    """Length/width/depth of T>=TS region. Width DOUBLED when y=0 is the symmetry plane."""
    melt = vol >= TS
    if not melt.any():
        return 0.0, 0.0, 0.0
    ix = np.where(melt.any(axis=(1, 2)))[0]
    iy = np.where(melt.any(axis=(0, 2)))[0]
    iz = np.where(melt.any(axis=(0, 1)))[0]
    width = (iy.max() - iy.min() + 1) * dx * 1e3
    if iy.min() == 0:
        width *= 2.0
    return (ix.max() - ix.min() + 1) * dx * 1e3, width, float(zs[iz.max()])


# --------------------------- UI -------------------------------------------
def main():
    st.set_page_config(page_title="FFT melt-pool solver", layout="wide")
    st.title("Melt-pool temperature - FFT/DCT spectral solver (LENS)")
    st.caption("Neumann eigenfunctions (DCT-II = FFT family) + ETD1 exponential integrator; "
               "self-contained Inconel-625 / LENS laser-deposition model with apparent-cp latent heat.")

    with st.sidebar:
        st.header("Process")
        mode = st.selectbox("Mode", ["Single line", "Single point"])
        P = st.number_input("Laser power P (W)", 100., 5000., 1400.)
        spot = st.number_input("Spot diameter (mm)", 0.1, 10., 3.0)
        v_mm = st.slider("Scan speed (mm/s)", 1, 60, 12)
        pathmm = st.slider("Scan length (mm)", 2., 20., 9.6)
        A = st.slider("Absorptivity A", 0.05, 1., 0.35)
        pulsed = st.checkbox("Pulsed laser (for FFT spectrum tab)")
        period = st.number_input("Pulse period (ms)", 0.05, 10., 1.0)
        duty = st.slider("Duty cycle (%)", 5, 100, 60)
        st.header("Material (Inconel 625)")
        k_eff = st.number_input("Effective conductivity k (W/m K)", 5., 100., 28.)
        latent = st.checkbox("Latent heat (apparent cp)", True)
        st.header("Losses")
        h = st.number_input("Gas convection h (W/m2K)", 0., 1000., 100.)
        eps = st.slider("Emissivity", 0., 1., 0.4)
        Qm = st.number_input("Powder mass flux (kg/m2s)", 0., 50., 8.)
        st.header("Numerics")
        dx_um = st.select_slider("Grid dx (um)", [100, 125, 150, 200, 250], 125)
        st.header("Rendering")
        cmap_pick = st.selectbox("Colormap (50+)", CM_LABELS,
                                 index=CM_NAMES.index("inferno"))
        rev = st.checkbox("Reverse colormap", False)
        range_mode = st.selectbox("Color range",
                                  ["fixed 400-max", "T0-max", "auto (per frame)"])
        pub = st.toggle("Publication style (serif, 300 dpi export)", True)
        fs = st.slider("Font size", 9, 16, 12)
        run = st.button("Solve", type="primary")

    def make_params():
        dx = dx_um * 1e-6; r0 = spot * 1e-3 / 2
        if mode == "Single point":
            return dict(v=0., t_on=0.200, t_cool=0.100, Lx=6e-3, Ly=3e-3, Lz=2.5e-3,
                        dx=dx, x0=3e-3, P=P, A=A, r0=r0, k_eff=k_eff, h=h, eps=eps,
                        Qm=Qm, latent=latent, pulsed=pulsed, period=period * 1e-3, duty=duty / 100)
        path = pathmm * 1e-3; v = v_mm * 1e-3
        return dict(v=v, t_on=path / v, t_cool=0.120, Lx=1.5e-3 + path + 4e-3, Ly=3.5e-3,
                    Lz=2.5e-3, dx=dx, x0=1.5e-3, P=P, A=A, r0=r0, k_eff=k_eff, h=h,
                    eps=eps, Qm=Qm, latent=latent, pulsed=pulsed, period=period * 1e-3, duty=duty / 100)

    if run:
        bar = st.progress(0., text="Solving (spectral ETD1)...")
        st.session_state.res = solve(**make_params(), progress=lambda f: bar.progress(f))
        bar.progress(1., text="Done"); bar.empty()

    if "res" in st.session_state:
        r = st.session_state.res; dx = r["dx"]
        xs = (np.arange(r["frames"].shape[1]) + .5) * dx * 1e3
        ys = (np.arange(r["frames"].shape[2]) + .5) * dx * 1e3
        # Resolve the picker once so every tab uses the same colorscale.
        cmap = cmap_pick.split("  (")[0] + ("_r" if rev else "")
        CS_2D = colorscale(cmap)
        t1, t2, t3, t4, t5 = st.tabs(
            ["3D view", "Surface map", "Peak history", "Profiles & cooling", "FFT spectrum"])

        # ================= t1: 3D view =================
        with t1:
            st.subheader("3D melt-pool visualization")
            mode3d = st.radio("3D rendering", ["Thermal shells", "Volume", "Cutaway"], horizontal=True)
            nf = len(r["frames3d"])
            idx = st.slider("Time frame", 0, nf - 1, nf - 1, key="f3d")
            fig3d = build_3d_figure(r, idx, mode=mode3d, cmap=cmap,
                                    range_mode=range_mode, pub=pub, fs=fs)
            st.plotly_chart(fig3d, use_container_width=True, config=dict(
                scrollZoom=True, displaylogo=False,
                modeBarButtonsToRemove=["lasso2d", "select2d"]))
            e1, e2, e3 = st.columns(3)
            try:
                e1.download_button("PNG 300 dpi", export_image(fig3d, "png"),
                                   "melt3d.png", "image/png")
                e2.download_button("SVG (vector)", export_image(fig3d, "svg"),
                                   "melt3d.svg", "image/svg+xml")
            except Exception as exc:
                st.warning(f"Static export unavailable (install kaleido): {exc}")
            e3.download_button("Interactive HTML",
                               fig3d.to_html(include_plotlyjs="cdn"),
                               "melt3d.html", "text/html")
            zs, _ = _z_coords(r, r["frames3d"][idx].shape[2])
            L, W, D = melt_pool_extent(r["frames3d"][idx], r["dx"], zs)
            c1, c2, c3 = st.columns(3)
            c1.metric("Length (x)", f"{L:.2f} mm")
            c2.metric("Width (y, full)", f"{W:.2f} mm")
            c3.metric("Depth (z)", f"{D:.2f} mm")
            st.caption("Colorbar = temperature, fixed across frames. "
                       "Red shell = solidus (1290 °C, melt-pool boundary); "
                       "orange shell = liquidus (1350 °C, fully molten core); "
                       "white line = 3D peak-temperature trajectory (single color, no scale). "
                       "Top surface is drawn flat at z=0; depth axis points downward. "
                       "Width is doubled because y=0 is the symmetry plane.")

        # ================= t2: Surface map =================
        with t2:
            zmax = float(r["peak"].max())

            def frame_data(z):
                return [go.Heatmap(z=z.T, x=xs, y=ys, colorscale=CS_2D,
                                   zmin=T0, zmax=zmax,
                                   colorbar=cbar(title="T (°C)", fs=fs)),
                        go.Contour(z=z.T, x=xs, y=ys, showscale=False,
                                   contours=dict(start=TS, end=TS, size=1, coloring="none"),
                                   line=dict(color="white", width=2, dash="dash"))]

            fig = go.Figure(data=frame_data(r["frames"][0]),
                            frames=[go.Frame(data=frame_data(f), name=f"{t * 1e3:.1f}")
                                    for f, t in zip(r["frames"], r["tf"])])
            fig.update_layout(height=420, xaxis_title="x (mm)", yaxis_title="y (mm)",
                              yaxis=dict(scaleanchor="x"),
                              sliders=[dict(steps=[dict(args=[[f.name], dict(mode="immediate",
                                            frame=dict(duration=0, redraw=True),
                                            transition=dict(duration=0))],
                                            label=f.name, method="animate") for f in fig.frames],
                                            currentvalue=dict(prefix="t (ms): "))])
            apply_theme(fig, fs=fs)
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Dashed white line = solidus isotherm (1290 °C) → melt-pool boundary.")

        # ================= t3: Peak history =================
        with t3:
            f2 = go.Figure(go.Scatter(x=r["t"] * 1e3, y=r["peak"], name="T_peak"))
            for yy, nm in ((TS, "solidus"), (TL, "liquidus"), (2900, "approx. boiling")):
                f2.add_hline(y=yy, line_dash="dash", annotation_text=nm)
            f2.update_layout(height=380, xaxis_title="t (ms)", yaxis_title="T_peak (°C)")
            apply_theme(f2, fs=fs)
            st.plotly_chart(f2, use_container_width=True)
            c1, c2, c3 = st.columns(3)
            c1.metric("Max peak", f"{r['peak'].max():.0f} °C")
            on = r["t"] < r["t_on"] - 0.02
            if on.sum() > 10:
                sl = np.polyfit(r["t"][on][-40:], r["peak"][on][-40:], 1)[0]
                c2.metric("Quasi-steady slope", f"{sl:.0f} °C/s")
            off = (r["t"] > r["t_on"] + 0.005) & (r["t"] < r["t_on"] + 0.015)
            if off.sum() > 3:
                c3.metric("Cooling after off", f"{np.polyfit(r['t'][off], r['peak'][off], 1)[0]:.0f} °C/s")

        # ================= t4: Profiles & cooling =================
        with t4:
            if r["snap"] is not None:
                line = r["snap"][:, 0]; x = (np.arange(len(line)) + .5) * dx
                ipk = int(np.argmax(line))
                m = (np.arange(len(line)) < ipk) & (line > TS + 50) & (line < TS + 350)
                G = np.polyfit(x[m] * 1e3, line[m], 1)[0] if m.sum() >= 3 else np.nan
                f3 = go.Figure(go.Scatter(x=x * 1e3, y=line, name="centerline T(x) at laser-off"))
                if m.sum() >= 3:
                    f3.add_trace(go.Scatter(x=x[m] * 1e3,
                                 y=np.polyval(np.polyfit(x[m] * 1e3, line[m], 1), x[m] * 1e3),
                                 name=f"tail fit {G:.0f} °C/mm", line=dict(dash="dot")))
                f3.add_hline(y=TS, line_dash="dash")
                f3.update_layout(height=340, xaxis_title="x (mm)", yaxis_title="T (°C)")
                apply_theme(f3, fs=fs)
                st.plotly_chart(f3, use_container_width=True)
                dTdt = np.gradient(r["probe"], r["t"]); it = int(np.argmax(r["probe"]))
                w = (r["probe"] > TS + 50) & (r["probe"] < TS + 350) & (np.arange(len(r["t"])) > it)
                cool = dTdt[w].mean() if w.sum() > 3 else np.nan
                c1, c2, c3 = st.columns(3)
                c1.metric("Tail gradient G", f"{G:.0f} °C/mm")
                c2.metric("Probe cooling (Lagrangian)", f"{cool:.0f} °C/s")
                c3.metric("v × G (Taylor check)", f"{r['v'] * 1e3 * G:.0f} °C/s")
            f4 = go.Figure(go.Scatter(x=r["t"] * 1e3, y=r["probe"], name="fixed probe T(t)"))
            f4.add_hline(y=TS, line_dash="dash")
            f4.update_layout(height=300, xaxis_title="t (ms)", yaxis_title="T_probe (°C)")
            apply_theme(f4, fs=fs)
            st.plotly_chart(f4, use_container_width=True)

        # ================= t5: FFT spectrum =================
        with t5:
            sig = r["probe"] - r["probe"].mean()
            amp = np.abs(rfft(sig * np.hanning(len(sig))))
            fr = rfftfreq(len(sig), r["dt"])
            f5 = go.Figure(go.Scatter(x=fr[1:], y=amp[1:]))
            f5.update_layout(height=340, xaxis_type="log", yaxis_type="log",
                             xaxis_title="frequency (Hz)", yaxis_title="|FFT(T_probe)|")
            if pulsed:
                f5.add_vline(x=1 / (period * 1e-3), line_dash="dash",
                             annotation_text="pulse frequency")
            apply_theme(f5, fs=fs)
            st.plotly_chart(f5, use_container_width=True)
            st.caption("FFT here analyzes the FREQUENCY CONTENT of the thermal signal "
                       "(e.g., pulsed-laser modulation) — the peak temperature itself is max T(x,t).")

        st.download_button("Download history CSV",
            pd.DataFrame({"t_s": r["t"], "Tpeak_C": r["peak"], "Tprobe_C": r["probe"]}).to_csv(index=False),
            "melt_pool_history.csv")

        with st.expander("Method"):
            st.latex(r"\hat T^{n+1}=e^{-\alpha_0\kappa^2\Delta t}\,\hat T^{n}"
                     r"+\Delta t\,\varphi_1(-\alpha_0\kappa^2\Delta t)\,\hat N(T^n),\quad"
                     r"\varphi_1(z)=\frac{e^{z}-1}{z}")
            st.write("DCT-II diagonalizes the Neumann Laplacian exactly: "
                     "lambda_n=(2cos(pi n/N)-2)/dx^2 per axis; surface flux enters as a "
                     "first-cell source; nonlinear apparent-cp remainder N is unconditionally "
                     "stable under ETD1 because 0 <= alpha(T) <= alpha_0.")
            st.write("**3D tab:** stores the full T(x,y,z) volume every frame as a ghost-face "
                     "display array (face value S = T_cell + q_net*dx/2k at z=0, cell centers "
                     "below) so the 3D solidus aligns exactly with the 2D surface map. Three "
                     "render modes: Thermal shells (nested iso-temperature onion carrying the "
                     "colorbar + crisp solidus/liquidus Mesh3d boundaries via marching "
                     "cubes), Volume (opacity-mapped hot core), Cutaway (orthogonal x/y slices "
                     "with contour lines and an outlined x-cut plane). The color range is "
                     "selectable (fixed 400-max / T0-max / auto) so the cold domain is not "
                     "washed out; the peak-temperature trajectory is single-color so it never "
                     "competes with the temperature colorbar. Camera/zoom persist via "
                     "uirevision; width is doubled because y=0 is the symmetry plane.")


if __name__ == "__main__":
    main()
