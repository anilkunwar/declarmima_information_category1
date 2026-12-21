
"""
Crystal Map & IPF Visualization Studio
======================================
Enhanced Streamlit app built on orix + matplotlib.

Visualizations included:
  1. Phase map (with scalar overlays: dp, ci, ...)
  2. IPF-X / IPF-Y / IPF-Z colored maps
  3. Euler angle maps (phi1, Phi, phi2)
  4. Pole figures (hkl selectable, up to 4 poles, both phases)
  5. Inverse pole figures (X/Y/Z sample directions)
  6. ODF sections in the fundamental zone (phi2 sections)
  7. KAM map (kernel average misorientation) - local plastic strain proxy
  8. Misorientation angle distribution
  9. GB character map (low-angle / high-angle boundaries)
 10. Confidence maps (dp / ci)
 11. Unit cell & stereographic color key viewer
"""
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO

import streamlit as st
from orix import data, plot
from orix.vector import Vector3d
from orix.quaternion import Orientation, Misorientation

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
        xmap.phases[1].space_group = 225   # austenite  Fm-3m
        xmap.phases[2].space_group = 229   # ferrite    Im-3m
    return xmap

xmap = load_data()

# ------------------------------------------------------------------ helpers
def rgb_from_mask(orientations, mask, pg, direction):
    """IPF color for masked orientations of one phase/point-group."""
    ckey = plot.IPFColorKeyTSL(pg, direction=direction)
    rgb = np.zeros((mask.sum(), 3))
    rgb[:] = ckey.orientation2color(orientations[mask])
    return rgb

def ipf_map(direction, title):
    """Full IPF colored map with per-phase point groups + color key."""
    rgb_all = np.zeros((xmap.size, 3))
    pg_key = None
    for pid, phase in xmap.phases_in_data:
        mask = xmap.phase_id == pid
        if mask.sum() == 0:
            continue
        pg = phase.point_group
        pg_key = pg if pg_key is None else pg_key
        rgb_all[mask] = rgb_from_mask(xmap.orientations, mask, pg, direction)
    rgb_all[xmap.phase_id == -1] = 1.0          # unindexed -> white
    fig = xmap.plot(rgb_all, return_figure=True)
    if pg_key is not None:
        ax_key = fig.add_axes([0.72, 0.83, 0.24, 0.14], projection="ipf", symmetry=pg_key)
        ax_key.plot_ipf_color_key()
        ax_key.set_title(title, fontsize=10)
    return fig

def scalar_map(prop_name, cmap="viridis"):
    fig = xmap.plot(prop_name, cmap=cmap, return_figure=True)
    return fig

def euler_map(component):
    comp = {"phi1": 0, "Phi": 1, "phi2": 2}[component]
    arr = xmap.rotations.to_euler(degrees=True)[:, comp]
    m = arr.reshape(xmap.shape)
    m[xmap.phase_id.reshape(xmap.shape) == -1] = np.nan
    fig, ax = plt.subplots()
    im = ax.imshow(m, cmap="hsv", origin="upper")
    fig.colorbar(im, ax=ax, label=f"{component} (°)")
    ax.set_title(f"Euler {component} map")
    return fig

# ------------------------------------------------------------------ KAM
def kam_map(kernel=1, max_angle=5.0):
    """Kernel Average Misorientation over a square neighborhood.
    proxy for geometrically necessary dislocation density / strain."""
    ori = xmap.orientations.reshape(xmap.shape)
    pid = xmap.phase_id.reshape(xmap.shape)
    sy, sx = xmap.shape
    kam = np.full((sy, sx), np.nan)
    for j in range(sy):
        j0, j1 = max(0, j - kernel), min(sy, j + kernel + 1)
        for i in range(sx):
            if pid[j, i] == -1:
                continue
            angs, n = [], 0
            for jj in range(j0, j1):
                for ii in range(max(0, i - kernel), min(sx, i + kernel + 1)):
                    if (jj, ii) == (j, i) or pid[jj, ii] == -1:
                        continue
                    if pid[jj, ii] != pid[j, i]:      # skip cross-phase pairs
                        continue
                    angs.append(ori[j, i].angle_with(ori[jj, ii], degrees=True))
                    n += 1
            if n:
                kam[j, i] = np.mean(angs)
    kam = np.clip(kam, 0, max_angle)
    fig, ax = plt.subplots()
    im = ax.imshow(kam, cmap="hot_r", origin="upper")
    fig.colorbar(im, ax=ax, label="KAM (°)")
    ax.set_title(f"Kernel Average Misorientation (k={kernel}, capped {max_angle}°)")
    st.info("KAM ≈ local lattice curvature → proxy for GND density & plastic strain.")
    return fig

# ------------------------------------------------------------------ GBs
def gb_map(low_angle_deg=15.0):
    """Low-angle (2–15°) vs high-angle (>15°) grain boundary map."""
    ori = xmap.orientations.reshape(xmap.shape)
    pid = xmap.phase_id.reshape(xmap.shape)
    sy, sx = xmap.shape
    lagb = np.zeros((sy, sx, 3), float)          # RGB image
    lagb[..., :] = 1.0
    step = xmap.dx if hasattr(xmap, "dx") else 1
    for j in range(sy - 1):
        for i in range(sx - 1):
            for (a, b) in [((j, i), (j, i + 1)), ((j, i), (j + 1, i))]:
                if pid[a] == -1 or pid[b] == -1 or pid[a] != pid[b]:
                    continue
                ang = ori[a].angle_with(ori[b], degrees=True)
                if ang >= 2.0:
                    lagb[a] = [0, 0, 1] if ang < low_angle_deg else [1, 0, 0]
    fig, ax = plt.subplots()
    ax.imshow(lagb, origin="upper", interpolation="nearest")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=[0, 0, 1], label=f"LAGB 2–{low_angle_deg:.0f}°"),
                       Patch(color=[1, 0, 0], label=f"HAGB >{low_angle_deg:.0f}°")],
              loc="upper right", fontsize=8)
    ax.set_title("Grain boundary character map")
    return fig

# ------------------------------------------------------------------ misorientation hist
def misorientation_hist(bins=60):
    ori = xmap.orientations.reshape(xmap.shape)
    pid = xmap.phase_id.reshape(xmap.shape)
    angs = []
    sy, sx = xmap.shape
    for j in range(sy - 1):
        for i in range(sx - 1):
            if pid[j, i] != -1:
                for b in ((j, i + 1), (j + 1, i)):
                    if pid[b] != -1 and pid[b] == pid[j, i]:
                        angs.append(ori[j, i].angle_with(ori[b], degrees=True))
    fig, ax = plt.subplots()
    ax.hist(angs, bins=bins, color="steelblue", edgecolor="k")
    ax.set_xlabel("Misorientation angle (°)")
    ax.set_ylabel("Counts")
    ax.set_title("Neighbor misorientation distribution")
    st.caption(f"Median neighbor misorientation: {np.median(angs):.2f}° — sharp low-angle "
               f"peak ⇒ recovered/low-strain microstructure; broad distribution ⇒ deformed.")
    return fig

# ------------------------------------------------------------------ pole figures
def pole_figure(hkls, phase_name, symmetry=None):
    ph = xmap.phases[phase_name]
    mask = xmap.phase_id == ph.id
    if mask.sum() == 0:
        st.warning("No pixels of this phase in the scan."); return None
    pg = ph.point_group
    ori = Orientation(xmap.orientations[mask].data, symmetry=pg)
    fig = plt.figure(figsize=(3 * len(hkls), 3))
    for k, hkl in enumerate(hkls):
        ax = fig.add_subplot(1, len(hkls), k + 1, projection="stereographic")
        ax.pole_plot(ori, Vector3d(hkl), c="k", s=2, alpha=0.3)
        ax.set_labels(f"{hkl[0]}{hkl[1]}{hkl[2]}", fontsize=9)
    fig.suptitle(f"Pole figures — {phase_name} ({pg.name})", y=1.02)
    return fig

def inverse_pole_figure(directions, phase_name):
    ph = xmap.phases[phase_name]
    mask = xmap.phase_id == ph.id
    pg = ph.point_group
    ori = Orientation(xmap.orientations[mask].data, symmetry=pg)
    fig = plt.figure(figsize=(3 * len(directions), 3))
    for k, d in enumerate(directions):
        ax = fig.add_subplot(1, len(directions), k + 1, projection="ipf", symmetry=pg)
        ax.scatter(ori, c="k", s=2, alpha=0.3, direction=d)
        ax.set_title(f"IPF-{ 'XYZ'[k] }", fontsize=9)
    fig.suptitle(f"Inverse pole figures — {phase_name}", y=1.02)
    return fig

# ------------------------------------------------------------------ ODF
def odf_sections(phase_name, n_sections=4):
    ph = xmap.phases[phase_name]
    mask = xmap.phase_id == ph.id
    pg = ph.point_group
    ori = Orientation(xmap.orientations[mask].data, symmetry=pg)
    fig = ori.plot("phi2", figure_kwargs=dict(figsize=(10, 3)),
                   projection="axangle", n_sections=n_sections)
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
    props = [p for p in xmap.prop if p != "pq"] if hasattr(xmap, "prop") else ["dp"]
    st.subheader("Phase Map")
    overlay = st.sidebar.selectbox("Scalar overlay", ["dp"] +
                                   [p for p in props if p != "dp"])
    fig = xmap.plot(overlay=overlay, return_figure=True)
    info = f"Overlay: `{overlay}` — dot product (dp) ~ pattern match quality; higher = more reliable indexing."

elif view == "IPF Colored Map":
    st.subheader("Inverse Pole Figure colored map")
    st.write("Each pixel is colored by the crystal direction parallel to a chosen sample direction.")
    axis = st.sidebar.selectbox("Sample direction", ["Z", "Y", "X"], index=0)
    d = {"X": Vector3d.xvector(), "Y": Vector3d.yvector(),
         "Z": Vector3d.zvector()}[axis]
    fig = ipf_map(d, f"IPF-{axis}")
    info = ("IPF coloring: RGB is mapped from the inverse pole figure (standard "
            "triangle for cubic: [001] red → [101] green → [111] blue). Same color = same "
            "crystal direction along the chosen sample axis, i.e. similarly oriented grains.")

elif view == "Euler Maps":
    st.subheader("Bunge Euler angle maps")
    comp = st.sidebar.selectbox("Component", ["phi1", "Phi", "phi2"], index=0)
    fig = euler_map(comp)
    info = ("Bunge convention: (phi1, Phi, phi2), passive rotations Z–X'–Z''. "
            "phi1/phi2 ∈ [0,360°), Phi ∈ [0,180°]. Cyclic 'rainbow' = orientation gradients.")

elif view == "Pole Figures":
    st.subheader("Pole figures")
    names = xmap.phases_in_data.names
    pname = st.sidebar.selectbox("Phase", names)
    hkls_txt = st.sidebar.text_input("Poles (comma-separated hkl triplets)",
                                     value="1 1 1, 2 0 0, 2 2 0, 1 1 0")
    hkls = [tuple(int(v) for v in t.replace(",", " ").split()) for t in hkls_txt.split(",")]
    hkls = [h for h in hkls if len(h) == 3][:4]
    fig = pole_figure(hkls, pname)
    info = ("Equal-angle stereographic projection of crystal plane normals. Clusters = "
            "texture components; uniform spread = random (untextured) orientations.")

elif view == "Inverse Pole Figures":
    st.subheader("Inverse pole figures (scatter)")
    names = xmap.phases_in_data.names
    pname = st.sidebar.selectbox("Phase", names)
    dirs = st.sidebar.multiselect("Sample directions", ["X", "Y", "Z"], default=["Z"])
    if not dirs:
        st.stop()
    dvec = [Vector3d.xvector() if d == "X" else
            Vector3d.yvector() if d == "Y" else Vector3d.zvector() for d in dirs]
    fig = inverse_pole_figure(dvec, pname)
    info = ("Each point is one pixel orientation projected into the crystal fundamental "
            "zone for the given sample direction — complementary view to the colored map.")

elif view == "ODF Sections":
    st.subheader("Orientation Distribution Function — φ₂ sections")
    names = xmap.phases_in_data.names
    pname = st.sidebar.selectbox("Phase", names)
    n = st.sidebar.slider("Number of φ₂ sections", 2, 8, 4)
    fig = odf_sections(pname, n)
    info = ("φ₂ sections through orientation space (Bunge, crystal symmetry applied). "
            "Sharp spots/peaks = strong texture components; diffuse = weak texture.")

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
    info = "Blue = low-angle GB (2°–threshold): subgrain walls / recovered structure. Red = high-angle GB."

elif view == "IPF Color Key":
    st.subheader("IPF color key (TSL lookup)")
    names = xmap.phases_in_data.names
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
