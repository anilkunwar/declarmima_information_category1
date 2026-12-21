"""
Crystal Map & IPF Visualization Studio  (v2 - multi-phase safe)
===============================================================
Rules enforced throughout:
  * NEVER call xmap.orientations on a multi-phase map:
      - use xmap.rotations for pure rotation math (angle_with, ...)
      - use xmap[phase_name] (single-phase sub-map) to get Orientation objects
  * NEVER use phase.id: iterate xmap.phases_in_data for (id, phase) pairs,
    or index the map by phase name.
"""
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO

import streamlit as st
from orix import data, plot
from orix.vector import Vector3d, Miller
from orix.quaternion import Orientation

# ------------------------------------------------------------------ config
st.set_page_config(page_title="Crystal Map Studio", layout="wide")
st.title("🔬 Crystal Map & IPF Visualization Studio")
st.caption("Powered by orix | EBSD physics: orientations, IPF coloring, pole figures, "
           "ODF sections, KAM / misorientation (GND & plastic strain proxies)")

plt.rcParams.update({"figure.figsize": (8, 6), "font.size": 11,
                     "figure.facecolor": "white"})

# ------------------------------------------------------------------ data
@st.cache_resource
def load_data():
    with st.spinner("Loading / downloading SDSS Ferrite/Austenite sample..."):
        xmap = data.sdss_ferrite_austenite(allow_download=True)
        # Assign space groups by phase NAME (robust to phase ordering).
        # phases_in_data yields (phase_id, Phase) pairs.
        for pid, phase in xmap.phases_in_data:
            nm = phase.name.lower()
            if "austenite" in nm:
                phase.space_group = 225   # Fm-3m
            elif "ferrite" in nm:
                phase.space_group = 229   # Im-3m
    return xmap

xmap = load_data()

# ------------------------------------------------------------------ helpers
def phase_submap(phase_name):
    """Single-phase CrystalMap -> safe .orientations access."""
    sub = xmap[phase_name]
    if sub.size == 0:
        st.warning(f"No pixels of phase '{phase_name}' in the scan.")
        return None
    return sub

def _axis_label(v):
    """Return 'X', 'Y', or 'Z' for a cardinal Vector3d."""
    c = np.asarray(v.data).ravel()
    if abs(c[2]) >= abs(c[0]) and abs(c[2]) >= abs(c[1]):
        return "Z"
    if abs(c[1]) >= abs(c[0]):
        return "Y"
    return "X"

def ipf_map(direction, title,
            spine_lw=2.0, fontsize=13,
            key_left=0.76, key_bottom=0.80, key_w=0.20, key_h=0.17,
            show_key_title=False):
    """Full IPF coloured map with a separated, resizable colour key."""
    rgb_all = np.zeros((xmap.size, 3))
    pg_key = None
    for pid, phase in xmap.phases_in_data:
        mask = xmap.phase_id == pid
        if mask.sum() == 0:
            continue
        pg = phase.point_group
        pg_key = pg if pg_key is None else pg_key
        sub = xmap[phase.name]
        ckey = plot.IPFColorKeyTSL(pg, direction=direction)
        rgb_all[mask] = ckey.orientation2color(sub.orientations)
    rgb_all[xmap.phase_id == -1] = 1.0          # unindexed -> white

    fig = xmap.plot(rgb_all, return_figure=True)
    ax = fig.axes[0]                            # the map axes

    # 1) thicker outer rectangle (spines)
    for s in ax.spines.values():
        s.set_linewidth(spine_lw)
    ax.tick_params(labelsize=fontsize)          # 3) font size
    ax.set_title(title, fontsize=fontsize + 2, pad=8)   # label on the MAP, not the key

    # 2) reserve top margin so the key never overlaps the map
    fig.subplots_adjust(top=0.78)
    if pg_key is not None:
        ax_key = fig.add_axes([key_left, key_bottom, key_w, key_h],
                              projection="ipf", symmetry=pg_key)
        ax_key.plot_ipf_color_key()

        # ---- FIX: kill orix's automatic symmetry-name label ("m-3m") ----
        ax_key.set_title("")                    # clears the default title
        for t in list(ax_key.texts):            # also strip it if drawn as a text
            if t.get_text() == pg_key.name:
                t.remove()

        for s in ax_key.spines.values():        # match key box thickness
            s.set_linewidth(spine_lw)
        for t in ax_key.texts:                  # enlarge [001]/[101]/[111]
            t.set_fontsize(fontsize)

        if show_key_title:                      # re-add symmetry name in a SAFE corner
            ax_key.text(0.02, 1.02, pg_key.name, transform=ax_key.transAxes,
                        fontsize=fontsize, ha="left", va="bottom")
    return fig

def euler_map(component):
    comp = {"phi1": 0, "Phi": 1, "phi2": 2}[component]
    arr = xmap.rotations.to_euler(degrees=True)[:, comp]   # rotations: always safe
    m = arr.reshape(xmap.shape)
    m[xmap.phase_id.reshape(xmap.shape) == -1] = np.nan

    if component == "Phi":
        vmin, vmax, cmap = 0.0, 180.0, "viridis"
    else:
        vmin, vmax, cmap = 0.0, 360.0, "hsv"

    fig, ax = plt.subplots()
    im = ax.imshow(m, cmap=cmap, origin="upper", vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, label=f"{component} (°)")
    ax.set_title(f"Euler {component} map")
    return fig

# ------------------------------------------------------------------ KAM
def kam_map(kernel=1, max_angle=5.0):
    """Kernel Average Misorientation - GND / plastic-strain proxy (vectorised)."""
    sy, sx = xmap.shape
    ori = xmap.rotations                         # 1D Rotation (safe)
    pid = xmap.phase_id                          # 1D int array

    idx_grid = np.arange(sy * sx).reshape((sy, sx))

    angles_sum = np.zeros(sy * sx)
    counts = np.zeros(sy * sx, dtype=int)

    for dj in range(-kernel, kernel + 1):
        for di in range(-kernel, kernel + 1):
            if dj == 0 and di == 0:
                continue

            if dj >= 0:
                j1, j2 = slice(0, sy - dj), slice(dj, sy)
            else:
                j1, j2 = slice(-dj, sy), slice(0, sy + dj)
            if di >= 0:
                i1, i2 = slice(0, sx - di), slice(di, sx)
            else:
                i1, i2 = slice(-di, sx), slice(0, sx + di)

            if j1.stop <= j1.start or i1.stop <= i1.start:
                continue

            idx1 = idx_grid[j1, i1].ravel()
            idx2 = idx_grid[j2, i2].ravel()

            p1 = pid[idx1]
            p2 = pid[idx2]
            valid = (p1 == p2) & (p1 != -1)
            if not valid.any():
                continue

            idx1_v = idx1[valid]
            idx2_v = idx2[valid]
            angs = ori[idx1_v].angle_with(ori[idx2_v], degrees=True)

            angles_sum[idx1_v] += angs
            counts[idx1_v] += 1

    kam = np.where(counts > 0, angles_sum / np.maximum(counts, 1), np.nan)
    kam = np.clip(kam, 0, max_angle).reshape((sy, sx))

    fig, ax = plt.subplots()
    im = ax.imshow(kam, cmap="hot_r", origin="upper")
    fig.colorbar(im, ax=ax, label="KAM (°)")
    ax.set_title(f"Kernel Average Misorientation (k={kernel}, capped {max_angle}°)")
    st.info("KAM ≈ local lattice curvature → proxy for GND density & plastic strain.")
    return fig

# ------------------------------------------------------------------ GBs
def gb_map(low_angle_deg=15.0):
    """Low-angle (2–θ°) vs high-angle (>θ°) grain boundary map (vectorised)."""
    sy, sx = xmap.shape
    ori = xmap.rotations
    pid = xmap.phase_id
    idx_grid = np.arange(sy * sx).reshape((sy, sx))

    lagb = np.ones((sy, sx, 3), float)           # white background

    # ---- horizontal neighbour pairs: (j, i) vs (j, i+1) ----
    h1 = idx_grid[:, :-1]
    h2 = idx_grid[:, 1:]
    p1 = pid[h1]; p2 = pid[h2]
    valid_h = (p1 == p2) & (p1 != -1)

    if valid_h.any():
        ang_h = ori[h1[valid_h]].angle_with(ori[h2[valid_h]], degrees=True)
        vj, vi = np.where(valid_h)
        hagb = ang_h >= low_angle_deg
        lagb_m = (ang_h >= 2.0) & (ang_h < low_angle_deg)
        lagb[vj[hagb],  vi[hagb]]  = [1, 0, 0]
        lagb[vj[lagb_m], vi[lagb_m]] = [0, 0, 1]

    # ---- vertical neighbour pairs: (j, i) vs (j+1, i) ----
    v1 = idx_grid[:-1, :]
    v2 = idx_grid[1:, :]
    p1v = pid[v1]; p2v = pid[v2]
    valid_v = (p1v == p2v) & (p1v != -1)

    if valid_v.any():
        ang_v = ori[v1[valid_v]].angle_with(ori[v2[valid_v]], degrees=True)
        vj, vi = np.where(valid_v)
        hagb = ang_v >= low_angle_deg
        lagb_m = (ang_v >= 2.0) & (ang_v < low_angle_deg)
        lagb[vj[hagb],  vi[hagb]]  = [1, 0, 0]
        lagb[vj[lagb_m], vi[lagb_m]] = [0, 0, 1]

    fig, ax = plt.subplots()
    ax.imshow(lagb, origin="upper", interpolation="nearest")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=(0, 0, 1), label=f"LAGB 2–{low_angle_deg:.0f}°"),
                       Patch(facecolor=(1, 0, 0), label=f"HAGB >{low_angle_deg:.0f}°")],
              loc="upper right", fontsize=8)
    ax.set_title("Grain boundary character map")
    return fig

# ------------------------------------------------------------------ misorientation hist
def misorientation_hist(bins=60):
    """Neighbour misorientation distribution (vectorised)."""
    sy, sx = xmap.shape
    ori = xmap.rotations
    pid = xmap.phase_id
    idx_grid = np.arange(sy * sx).reshape((sy, sx))

    angs_list = []

    # horizontal
    h1 = idx_grid[:, :-1]; h2 = idx_grid[:, 1:]
    p1 = pid[h1]; p2 = pid[h2]
    valid_h = (p1 == p2) & (p1 != -1)
    if valid_h.any():
        angs_list.append(
            ori[h1[valid_h]].angle_with(ori[h2[valid_h]], degrees=True)
        )

    # vertical
    v1 = idx_grid[:-1, :]; v2 = idx_grid[1:, :]
    p1v = pid[v1]; p2v = pid[v2]
    valid_v = (p1v == p2v) & (p1v != -1)
    if valid_v.any():
        angs_list.append(
            ori[v1[valid_v]].angle_with(ori[v2[valid_v]], degrees=True)
        )

    if not angs_list:
        st.warning("No valid neighbour pairs found.")
        return None

    angs = np.concatenate(angs_list)
    if angs.size == 0:
        st.warning("No valid neighbour pairs found.")
        return None

    fig, ax = plt.subplots()
    ax.hist(angs, bins=bins, color="steelblue", edgecolor="k")
    ax.set_xlabel("Misorientation angle (°)")
    ax.set_ylabel("Counts")
    ax.set_title("Neighbor misorientation distribution")
    st.caption(f"Median neighbor misorientation: {np.median(angs):.2f}° — sharp low-angle "
               f"peak ⇒ recovered/low-strain microstructure; broad distribution ⇒ deformed.")
    return fig

# ------------------------------------------------------------------ pole figures
def pole_figure(hkls, phase_name):
    """Pole figures via the documented orix recipe:
       Miller -> symmetrise -> ori.inv() * g -> stereographic scatter."""
    sub = phase_submap(phase_name)
    if sub is None:
        return None
    phase = xmap.phases[phase_name]
    pg = phase.point_group
    ori = sub.orientations                       # safe: single-phase sub-map

    figures = []
    for hkl in hkls:
        g = Miller(hkl=hkl, phase=phase)
        g = g.symmetrise(unique=True)
        # crystal directions -> sample directions (orix convention)
        poles = ori.inv() * g
        fig_pole = poles.scatter(
            projection="stereographic",
            hemisphere="both",
            axes_labels=["X", "Y"],
            figure_kwargs={"figsize": (5, 5)},
            c="black", s=2, alpha=0.15, grid=True,
            return_figure=True,
        )
        fig_pole.axes[0].set_title(f"Pole Figure ({hkl[0]} {hkl[1]} {hkl[2]})")
        figures.append(fig_pole)

    # stitch individual pole figures into one publication-style row
    from PIL import Image
    images = []
    for f in figures:
        buf = BytesIO()
        f.savefig(buf, format="png", dpi=180, bbox_inches="tight")
        buf.seek(0)
        images.append(Image.open(buf).convert("RGB").copy())
        plt.close(f)
    combined, axes = plt.subplots(1, len(images), figsize=(5 * len(images), 5))
    if len(images) == 1:
        axes = [axes]
    for ax, img in zip(axes, images):
        ax.imshow(img)
        ax.axis("off")
    combined.suptitle(f"Pole Figures — {phase_name} ({pg.name})", fontsize=14)
    combined.tight_layout()
    return combined

def inverse_pole_figure(directions, phase_name):
    """
    Inverse pole figures for selected sample directions.

    orix rule: `projection`, `symmetry`, `direction` configure the IPF axis
    at add_subplot() time. Only Matplotlib keywords (c, s, alpha, ...) go
    to ax.scatter(). Nothing else.
    """
    sub = phase_submap(phase_name)
    if sub is None:
        return None

    phase = xmap.phases[phase_name]
    pg = phase.point_group.laue           # Laue symmetry for IPF
    ori = sub.orientations                # safe: single-phase sub-map

    if len(directions) == 0:
        st.warning("Select at least one sample direction.")
        return None

    fig = plt.figure(figsize=(4.5 * len(directions), 4.5))
    for k, d in enumerate(directions):
        ax = fig.add_subplot(
            1,
            len(directions),
            k + 1,
            projection="ipf",
            symmetry=pg,
            direction=d,
        )
        ax.scatter(ori, c="black", s=2, alpha=0.3)
        ax.set_title(f"IPF-{_axis_label(d)}", fontsize=11)

    fig.suptitle(f"Inverse pole figures — {phase_name}", y=1.02)
    return fig

# ------------------------------------------------------------------ ODF
def odf_sections(phase_name, n_sections=4, bins=(72, 36, 72)):
    """
    ODF sections (φ₂) computed as an MRD-normalised Euler-space histogram.

    Output:
      * φ₂ sections (columns)
      * Orientation density in multiples of random distribution (MRD)
      * Correct Haar-volume normalisation for Bunge Euler space:
            dV = (1 / 8π²) · sin(Φ) · dφ₁ · dΦ · dφ₂

    Notes
    -----
    * Binned empirical ODF estimate (not kernel-smoothed on SO(3)).
    * Full Euler space; no crystal-symmetry folding into the fundamental zone.
    * MRD = 1 corresponds to a uniform (random) orientation distribution.
    """
    sub = phase_submap(phase_name)
    if sub is None:
        return None

    ori = sub.orientations
    # Bunge Euler angles in radians (orix default: degrees=False)
    euler = np.asarray(ori.to_euler(), dtype=float).reshape(-1, 3)
    valid = np.all(np.isfinite(euler), axis=1)
    euler = euler[valid]
    if len(euler) == 0:
        st.warning("No valid orientations available for ODF calculation.")
        return None

    # Wrap into canonical ranges
    phi1 = np.mod(euler[:, 0], 2 * np.pi)
    Phi  = np.clip(euler[:, 1], 0.0, np.pi)
    phi2 = np.mod(euler[:, 2], 2 * np.pi)

    N = len(phi1)
    b1, bP, b2 = int(bins[0]), int(bins[1]), int(bins[2])

    phi1_edges = np.linspace(0.0, 2 * np.pi, b1 + 1)
    Phi_edges  = np.linspace(0.0, np.pi,     bP + 1)
    phi2_edges = np.linspace(0.0, 2 * np.pi, b2 + 1)

    # 3-D histogram in Euler space: H[i, j, k] corresponds to bin (phi1_i, Phi_j, phi2_k)
    H, _ = np.histogramdd(
        np.column_stack([phi1, Phi, phi2]),
        bins=[phi1_edges, Phi_edges, phi2_edges],
    )

    # Haar-measure normalisation -----------------------------------------
    dphi1 = 2.0 * np.pi / b1
    dPhi  = np.pi       / bP
    dphi2 = 2.0 * np.pi / b2
    bin_vol = dphi1 * dPhi * dphi2

    Phi_centers = 0.5 * (Phi_edges[:-1] + Phi_edges[1:])
    # guard against sin(0) = 0 and sin(π) ≈ 0 at the poles
    sin_Phi = np.maximum(np.sin(Phi_centers), 1e-6)

    # Expected counts for a random (uniform) orientation distribution:
    #   expected(φ₁, Φ, φ₂) = N · sin(Φ)/(8π²) · Δφ₁ ΔΦ Δφ₂
    expected = N * (sin_Phi[None, :, None] * bin_vol) / (8.0 * np.pi ** 2)
    MRD = H / expected

    # Select φ₂ sections (bin indices) evenly spaced across [0, 2π) ----
    n_sections = int(min(max(1, n_sections), b2))
    section_idx = np.unique(
        np.linspace(0, b2 - 1, n_sections).astype(int)
    )
    n_plot = len(section_idx)

    fig, axes = plt.subplots(
        1, n_plot,
        figsize=(3.4 * n_plot, 4.6),
        sharey=True,
    )
    if n_plot == 1:
        axes = [axes]
    else:
        axes = list(axes)

    # Robust colour ceiling: 99th percentile of the finite MRD values
    finite_vals = MRD[np.isfinite(MRD)]
    vmax = float(np.percentile(finite_vals, 99)) if finite_vals.size else 1.0
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0

    im = None
    for ax, idx in zip(axes, section_idx):
        # MRD[:, :, idx] has shape (b1, bP) = (phi1, Phi).
        # imshow expects (row, col) = (y, x) = (Phi, phi1), so transpose.
        slice_2d = MRD[:, :, idx].T
        im = ax.imshow(
            slice_2d,
            origin="lower",
            extent=[0, 360, 0, 180],
            cmap="viridis",
            aspect="auto",
            vmin=0.0,
            vmax=vmax,
            interpolation="nearest",
        )
        phi2_deg = np.degrees(0.5 * (phi2_edges[idx] + phi2_edges[idx + 1]))
        ax.set_title(f"φ₂ = {phi2_deg:.0f}°", fontsize=11)
        ax.set_xlabel("φ₁ (°)")
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.set_yticks([0, 60, 120, 180])

    axes[0].set_ylabel("Φ (°)")

    fig.colorbar(im, ax=axes, label="MRD (× random)", shrink=0.85)
    fig.suptitle(
        f"ODF sections — {phase_name}   "
        f"(MRD-normalised, full Euler space, no symmetry folding)",
        fontsize=12, y=1.02,
    )
    fig.tight_layout()
    return fig

# ------------------------------------------------------------------ sidebar
st.sidebar.header("Visualization")
view = st.sidebar.radio("Select", [
    "Phase Map", "IPF Colored Map", "Euler Maps", "Pole Figures",
    "Inverse Pole Figures", "ODF Sections", "KAM (strain proxy)",
    "Misorientation Histogram", "Grain Boundaries", "IPF Color Key",
])
st.sidebar.markdown("---")
st.sidebar.subheader("Dataset")
st.sidebar.markdown(f"<small>{str(xmap).replace(chr(10), '<br>')}</small>",
                    unsafe_allow_html=True)

# ------------------------------------------------------------------ main
fig = None
info = None

if view == "Phase Map":
    st.subheader("Phase Map")
    overlay = st.sidebar.selectbox("Scalar overlay", ["dp", "ci"])
    if overlay in xmap.prop:
        fig = xmap.plot(overlay=overlay, return_figure=True)
    else:
        fig = xmap.plot(return_figure=True)
        st.caption(f"Property '{overlay}' not present — showing plain phase map.")
    info = ("Overlay: `dp` = dot product (pattern match quality, higher = more reliable "
            "indexing); `ci` = confidence index.")

elif view == "IPF Colored Map":
    st.subheader("Inverse Pole Figure colored map")
    st.write("Each pixel is colored by the crystal direction parallel to a chosen sample direction.")
    axis = st.sidebar.selectbox("Sample direction", ["Z", "Y", "X"], index=0)
    d = {"X": Vector3d.xvector(), "Y": Vector3d.yvector(),
         "Z": Vector3d.zvector()}[axis]

    # ---- styling controls ----
    st.sidebar.markdown("#### Figure styling")
    spine_lw = st.sidebar.slider("Border thickness (outer rectangle)",
                                 0.5, 6.0, 2.0, 0.5)
    fontsize = st.sidebar.slider("Font size (ticks + labels)", 8, 54, 13, 1)
    key_scale = st.sidebar.slider("Color-key size", 0.10, 0.30, 0.20, 0.01)
    key_up = st.sidebar.slider("Color-key vertical position", 0.60, 0.92, 0.80, 0.01)
    show_kt = st.sidebar.checkbox("Show color-key title", value=False)

    fig = ipf_map(d, f"IPF-{axis}",
                  spine_lw=spine_lw,
                  fontsize=fontsize,
                  key_left=0.76,
                  key_bottom=key_up,
                  key_w=key_scale,
                  key_h=key_scale * 0.85,
                  show_key_title=show_kt)
    info = ("IPF coloring: RGB mapped from the inverse pole figure "
            "(cubic triangle: [001] red → [101] green → [111] blue). "
            "The key sits in reserved top margin, so it no longer overlaps the map.")

elif view == "Euler Maps":
    st.subheader("Bunge Euler angle maps")
    comp = st.sidebar.selectbox("Component", ["phi1", "Phi", "phi2"], index=0)
    fig = euler_map(comp)
    info = ("Bunge convention: (phi1, Phi, phi2), passive rotations Z–X'–Z''. "
            "phi1/phi2 ∈ [0,360°), Phi ∈ [0,180°]. Cyclic 'rainbow' = orientation gradients.")

elif view == "Pole Figures":
    st.subheader("Pole figures")
    names = list(xmap.phases_in_data.names)
    pname = st.sidebar.selectbox("Phase", names)
    hkls_txt = st.sidebar.text_input("Poles (comma-separated hkl triplets)",
                                     value="1 1 1, 2 0 0, 2 2 0, 1 1 0")
    hkls = [tuple(int(v) for v in t.replace(",", " ").split())
            for t in hkls_txt.split(",")]
    hkls = [h for h in hkls if len(h) == 3][:4]
    fig = pole_figure(hkls, pname)
    info = ("Equal-angle stereographic projection of crystal plane normals. Clusters = "
            "texture components; uniform spread = random (untextured) orientations.")

elif view == "Inverse Pole Figures":
    st.subheader("Inverse pole figures (scatter)")
    names = list(xmap.phases_in_data.names)
    pname = st.sidebar.selectbox("Phase", names)
    dirs = st.sidebar.multiselect("Sample directions", ["X", "Y", "Z"], default=["Z"])
    if not dirs:
        st.stop()
    dvec = [Vector3d.xvector() if d == "X" else
            Vector3d.yvector() if d == "Y" else Vector3d.zvector() for d in dirs]
    fig = inverse_pole_figure(dvec, pname)
    info = ("Each point is one pixel orientation projected into the crystal fundamental "
            "zone for the given sample direction.")

elif view == "ODF Sections":
    st.subheader("Orientation Distribution Function — φ₂ sections")
    names = list(xmap.phases_in_data.names)
    pname = st.sidebar.selectbox("Phase", names)
    n = st.sidebar.slider("Number of φ₂ sections", 2, 8, 4)
    fig = odf_sections(pname, n)
    info = ("φ₂ sections through Bunge Euler space. Density is expressed in "
            "multiples of a random distribution (MRD) after Haar-volume "
            "normalisation (dV = sin Φ dφ₁ dΦ dφ₂ / 8π²). "
            "MRD = 1 ⇒ random (untextured) distribution; peaks > 1 ⇒ texture components. "
            "Full Euler space — no crystal-symmetry folding applied.")

elif view == "KAM (strain proxy)":
    st.subheader("Kernel Average Misorientation")
    k = st.sidebar.slider("Kernel radius (pixels)", 1, 3, 1)
    cap = st.sidebar.slider("Max misorientation (°)", 1.0, 10.0, 5.0)
    with st.spinner("Computing KAM (neighbor misorientations)..."):
        fig = kam_map(k, cap)

elif view == "Misorientation Histogram":
    st.subheader("Neighbor misorientation distribution")
    with st.spinner("Computing pairwise misorientations..."):
        fig = misorientation_hist()

elif view == "Grain Boundaries":
    st.subheader("Grain boundary character")
    la = st.sidebar.slider("LAGB/HAGB threshold (°)", 5.0, 30.0, 15.0, 1.0)
    with st.spinner("Detecting boundaries..."):
        fig = gb_map(la)
    info = ("Blue = low-angle GB (2°–threshold): subgrain walls / recovered structure. "
            "Red = high-angle GB.")

elif view == "IPF Color Key":
    st.subheader("IPF color key (TSL lookup)")
    names = list(xmap.phases_in_data.names)
    pname = st.sidebar.selectbox("Phase", names)
    axis = st.sidebar.selectbox("Direction", ["Z", "Y", "X"])
    d = {"X": Vector3d.xvector(), "Y": Vector3d.yvector(),
         "Z": Vector3d.zvector()}[axis]
    pg = xmap.phases[pname].point_group
    fig = plt.figure(figsize=(6, 6))
    plot.IPFColorKeyTSL(pg, direction=d).plot()

# ------------------------------------------------------------------ show + export
if fig is not None:
    st.pyplot(fig)
    fmt = st.sidebar.selectbox("Export as", ["png", "svg", "pdf"], index=0)
    buf = BytesIO()
    fig.savefig(buf, format=fmt, bbox_inches="tight", dpi=300)
    buf.seek(0)
    mime = {"png": "image/png", "svg": "image/svg+xml", "pdf": "application/pdf"}[fmt]
    st.download_button(f"⬇️ Download {fmt.upper()} (300 dpi)",
                       buf, file_name=f"crystal_map.{fmt}", mime=mime)
    plt.close(fig)

if info:
    st.info(info)
