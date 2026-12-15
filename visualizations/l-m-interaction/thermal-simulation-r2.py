"""Melt-pool temperature solver - FFT/DCT spectral (ETD1) with 3D visualization.

Run:  streamlit run app.py

Self-contained: DCT-II diagonalizes the Neumann (adiabatic) Laplacian exactly, so
diffusion is integrated by an ETD1 exponential integrator -> unconditionally stable,
no CFL. Inconel-625 thermophysical constants and the LENS-style laser-deposition model
(surface flux + powder sink + apparent-cp latent heat) are hard-coded below.
"""
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy.fft import dctn, idctn, rfft, rfftfreq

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

# 3D rendering: shared temperature colorscale + colorbar (fixed across frames)
CMAP = "Inferno"
CB = dict(title="T (degC)", x=1.02, len=0.75, thickness=14)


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

        # 3D display volume: face value at z=0 + cell centers below (nz+1 layers) so
        # the 3D solidus aligns exactly with the 2D surface map.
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


def build_3d_figure(r, idx, mode="Thermal shells", show_surface=True, show_traj=True):
    """3D melt-pool view with a shared, frame-stable temperature colorbar.

    mode: "Thermal shells" (nested iso-T onion + crisp boundaries),
          "Volume" (opacity-mapped hot core), "Cutaway" (orthogonal slices).
    The temperature colorbar is carried by the multi-level shells / volume / cut
    planes / top surface - never by a single-temperature boundary shell.
    """
    vol = r["frames3d"][idx]
    nx, ny, nz = vol.shape
    dxmm = r["dx"] * 1e3
    xs = (np.arange(nx) + 0.5) * dxmm
    ys = (np.arange(ny) + 0.5) * dxmm
    zs, ghost = _z_coords(r, nz)
    # FIXED color range across all frames -> stable, comparable animation
    T_lo, T_hi = 400.0, float(max(r["peak"].max(), TL + 50))

    fig = go.Figure()
    cb_used = False

    max_pts = 45000 if mode == "Volume" else 90000
    stride = max(1, int(np.ceil(nx * ny * nz / max_pts)))
    vx, sx = vol[::stride], xs[::stride]
    Xg, Yg, Zg = np.meshgrid(sx, ys, zs, indexing="ij")
    fx, fy, fz, fv = Xg.ravel(), Yg.ravel(), Zg.ravel(), vx.ravel()
    no_caps = dict(x_show=False, y_show=False, z_show=False)

    # --- temperature field (this is what carries the colorbar) ---
    if mode == "Thermal shells" and vol.max() > T_lo:
        fig.add_trace(go.Isosurface(
            x=fx, y=fy, z=fz, value=fv, isomin=T_lo, isomax=T_hi,
            surface=dict(count=6, fill=0.35, pattern="all"), caps=no_caps,
            colorscale=CMAP, cmin=T_lo, cmax=T_hi, opacity=0.45,
            showscale=True, colorbar=CB, name="iso-T shells",
            hovertemplate="T=%{value:.0f} degC<extra></extra>"))
        cb_used = True
    elif mode == "Volume" and vol.max() > T_lo:
        fig.add_trace(go.Volume(
            x=fx, y=fy, z=fz, value=fv, isomin=T_lo, isomax=T_hi,
            opacity=0.12, surface_count=14, colorscale=CMAP, cmin=T_lo, cmax=T_hi,
            opacityscale=[[0, 0], [0.2, 0], [0.45, 0.3], [1, 0.9]], caps=no_caps,
            showscale=True, colorbar=CB, name="T volume"))
        cb_used = True
    elif mode == "Cutaway":
        ipk = int(np.unravel_index(np.argmax(vol), vol.shape)[0])
        Yc, Zc = np.meshgrid(ys, zs, indexing="ij")          # (ny, nz)
        fig.add_trace(go.Surface(x=np.full_like(Yc, xs[ipk]), y=Yc, z=Zc,
            surfacecolor=vol[ipk],
            colorscale=CMAP, cmin=T_lo, cmax=T_hi, showscale=False,
            opacity=0.95, name="x-cut"))
        Xc, Zc = np.meshgrid(xs, zs, indexing="ij")          # (nx, nz)
        fig.add_trace(go.Surface(x=Xc, y=np.zeros_like(Xc), z=Zc,
            surfacecolor=vol[:, 0, :],
            colorscale=CMAP, cmin=T_lo, cmax=T_hi, showscale=True, colorbar=CB,
            name="y=0 cut"))
        cb_used = True

    # --- crisp melt-pool boundary shells (single color, no colorbar) ---
    for level, col, nm in ((TS, "rgba(255,70,70,0.5)", "Solidus 1290 degC"),
                           (TL, "rgba(255,190,40,0.65)", "Liquidus 1350 degC")):
        if vol.max() <= level:
            continue
        if HAVE_SK:
            vv, ff = _iso_mesh(vol, level, dxmm, ghost)
            if len(vv):
                fig.add_trace(go.Mesh3d(x=vv[:, 0], y=vv[:, 1], z=vv[:, 2],
                    i=ff[:, 0], j=ff[:, 1], k=ff[:, 2], color=col, opacity=0.5,
                    flatshading=False, lighting=dict(ambient=0.55, diffuse=0.8),
                    name=nm, hoverinfo="skip", showscale=False))
        else:  # fallback: exact single-level isosurface (isomin == isomax)
            fig.add_trace(go.Isosurface(x=fx, y=fy, z=fz, value=fv,
                isomin=level, isomax=level, surface=dict(count=1, fill=0.5),
                caps=no_caps, colorscale=[[0, col], [1, col]],
                showscale=False, name=nm))

    # --- top surface heatmap embedded at z=0 (always available, even before melting) ---
    if show_surface:
        fig.add_trace(go.Surface(x=xs, y=ys, z=np.zeros((ny, nx)),
            surfacecolor=vol[:, :, 0].T, colorscale=CMAP, cmin=T_lo, cmax=T_hi,
            showscale=not cb_used, colorbar=CB, opacity=0.96, name="top surface T",
            hovertemplate="x=%{x:.2f} mm<br>y=%{y:.2f} mm<br>T=%{surfacecolor:.0f} degC<extra></extra>"))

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

    fig.update_layout(
        uirevision="melt3d",                    # camera/zoom survive slider moves
        height=620, margin=dict(l=0, r=0, t=10, b=0),
        scene=dict(xaxis_title="x (mm)", yaxis_title="y (mm)", zaxis_title="depth (mm)",
                   zaxis=dict(autorange="reversed"), aspectmode="data",
                   camera=dict(eye=dict(x=1.6, y=-1.4, z=0.9))),
        legend=dict(orientation="h", y=1.02, x=0))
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
        t1, t2, t3, t4, t5 = st.tabs(
            ["3D view", "Surface map", "Peak history", "Profiles & cooling", "FFT spectrum"])

        with t1:
            st.subheader("3D melt-pool visualization")
            mode3d = st.radio("3D rendering", ["Thermal shells", "Volume", "Cutaway"], horizontal=True)
            nf = len(r["frames3d"])
            idx = st.slider("Time frame", 0, nf - 1, nf - 1, key="f3d")
            fig3d = build_3d_figure(r, idx, mode=mode3d)
            st.plotly_chart(fig3d, use_container_width=True)
            zs, _ = _z_coords(r, r["frames3d"][idx].shape[2])
            L, W, D = melt_pool_extent(r["frames3d"][idx], r["dx"], zs)
            c1, c2, c3 = st.columns(3)
            c1.metric("Length (x)", f"{L:.2f} mm")
            c2.metric("Width (y, full)", f"{W:.2f} mm")
            c3.metric("Depth (z)", f"{D:.2f} mm")
            st.caption("Inferno colorbar = temperature, fixed across frames. "
                       "Red shell = solidus (1290 degC, melt-pool boundary); "
                       "orange shell = liquidus (1350 degC, fully molten core); "
                       "white line = 3D peak-temperature trajectory (single color, no scale). "
                       "Top surface is drawn flat at z=0; depth axis points downward. "
                       "Width is doubled because y=0 is the symmetry plane.")

        with t2:
            zmax = float(r["peak"].max())

            def frame_data(z):
                return [go.Heatmap(z=z.T, x=xs, y=ys, colorscale="inferno", zmin=T0, zmax=zmax,
                                   colorbar=dict(title="degC")),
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
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Dashed white line = solidus isotherm (1290 degC) -> melt-pool boundary.")

        with t3:
            f2 = go.Figure(go.Scatter(x=r["t"] * 1e3, y=r["peak"], name="T_peak"))
            for yy, nm in ((TS, "solidus"), (TL, "liquidus"), (2900, "approx. boiling")):
                f2.add_hline(y=yy, line_dash="dash", annotation_text=nm)
            f2.update_layout(height=380, xaxis_title="t (ms)", yaxis_title="T_peak (degC)")
            st.plotly_chart(f2, use_container_width=True)
            c1, c2, c3 = st.columns(3)
            c1.metric("Max peak", f"{r['peak'].max():.0f} degC")
            on = r["t"] < r["t_on"] - 0.02
            if on.sum() > 10:
                sl = np.polyfit(r["t"][on][-40:], r["peak"][on][-40:], 1)[0]
                c2.metric("Quasi-steady slope", f"{sl:.0f} degC/s")
            off = (r["t"] > r["t_on"] + 0.005) & (r["t"] < r["t_on"] + 0.015)
            if off.sum() > 3:
                c3.metric("Cooling after off", f"{np.polyfit(r['t'][off], r['peak'][off], 1)[0]:.0f} degC/s")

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
                                 name=f"tail fit {G:.0f} degC/mm", line=dict(dash="dot")))
                f3.add_hline(y=TS, line_dash="dash"); f3.update_layout(height=340,
                             xaxis_title="x (mm)", yaxis_title="T (degC)")
                st.plotly_chart(f3, use_container_width=True)
                dTdt = np.gradient(r["probe"], r["t"]); it = int(np.argmax(r["probe"]))
                w = (r["probe"] > TS + 50) & (r["probe"] < TS + 350) & (np.arange(len(r["t"])) > it)
                cool = dTdt[w].mean() if w.sum() > 3 else np.nan
                c1, c2, c3 = st.columns(3)
                c1.metric("Tail gradient G", f"{G:.0f} degC/mm")
                c2.metric("Probe cooling (Lagrangian)", f"{cool:.0f} degC/s")
                c3.metric("v x G (Taylor check)", f"{r['v'] * 1e3 * G:.0f} degC/s")
            f4 = go.Figure(go.Scatter(x=r["t"] * 1e3, y=r["probe"], name="fixed probe T(t)"))
            f4.add_hline(y=TS, line_dash="dash"); f4.update_layout(height=300,
                         xaxis_title="t (ms)", yaxis_title="T_probe (degC)")
            st.plotly_chart(f4, use_container_width=True)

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
            st.plotly_chart(f5, use_container_width=True)
            st.caption("FFT here analyzes the FREQUENCY CONTENT of the thermal signal "
                       "(e.g., pulsed-laser modulation) - the peak temperature itself is max T(x,t).")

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
                     "Inferno colorbar + crisp solidus/liquidus Mesh3d boundaries via marching "
                     "cubes), Volume (opacity-mapped hot core), Cutaway (orthogonal x/y slices). "
                     "The color range is fixed across frames; the peak-temperature trajectory is "
                     "single-color so it never competes with the temperature colorbar. Camera/zoom "
                     "persist via uirevision; width is doubled because y=0 is the symmetry plane.")


if __name__ == "__main__":
    main()
