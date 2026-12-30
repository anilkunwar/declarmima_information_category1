"""
AlloyExtraction Nexus — Memory-Hardened, Publication-Grade Cross-Model Visualization v2.5.2
Unified Chord · Sankey · Network · Heatmap · Circos · 3D UMAP · Animation
Hybrid Material Validator · Editable Aliases (Data Editor) · Aggressive Caching & GC
+ Diagnostic Panel · Limited Cache Entries · Capped Figure Sizes
+ 50+ Color Colormaps (Turbo/Jet/Inferno/Rainbow/etc.) · Interactive Category Toggling (Morphology Control)
+ v2.3: Fixed Chord & Circos spatial arrangement, label padding, and text orientation
+ v2.4: Configurable label modes (parallel/vertical/inclined/radial), Chord legend/model toggles, enhanced Circos padding
+ v2.4.1: Circos title updated to include all 4 LLMs, with show/hide toggle and editable text.
+ v2.4.2: Fixed NameError (circ_show_legend widget added); use_container_width → width='stretch';
          st.components.v1.html → st.iframe.
+ v2.5.0: Fully EDITABLE CHORD LEGEND TEXTS — per-entry text inputs (Models A–D, Consensus, DOI),
          editable legend title + legend title font size, color-chip guided editor,
          callback-safe "Reset legend text" / "Short model names" quick actions,
          blank text falls back to default labels; new keys integrated into preset system.
+ v2.5.1: CROSS-TAB NAVIGATION — bottom button in the Unified Chord tab jumps to the
          📋 Legend (DOI Legend Panel) tab via callback → session flag → post-tabs JS injection;
          auto-enables the Legend panel if hidden; inline "DOI Legend Quick View" expander
          as a sandbox-proof fallback; round-trip "Back to Unified Chord" button in Legend tab.
+ v2.5.2: ERROR FIXES —
          (1) StreamlitInvalidHeightError: st.iframe(height=0) is illegal on Streamlit >= 1.69
              (height must be a positive integer, 'stretch', or 'content'). New
              render_html_component() wrapper clamps height to >= 1 px and falls back to
              st.components.v1.html on older builds. Navigation iframe now 1 px.
          (2) AttributeError 'module umap has no attribute UMAP': the unrelated PyPI package
              'umap' shadows 'umap-learn'. Robust import shim (hasattr check → umap.umap_
              recovery → graceful disable) + deterministic 3D PCA fallback so the embedding
              tab always renders. requirements.txt must list 'umap-learn', NOT 'umap'.
          (3) "widget created with a default value but also had its value set via the
              Session State API" warning: all preset-seeded widgets now omit explicit
              defaults/index; values come solely from seeded session state.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.patches import Wedge, PathPatch
from matplotlib.path import Path
from io import BytesIO
import os, json, re, gc, tempfile, psutil
from collections import defaultdict
from functools import lru_cache
from itertools import combinations

# ------------------------------------------------------------------
# Optional backends
# ------------------------------------------------------------------
try:
    import plotly.graph_objects as go
    import plotly.express as px
    HAS_PLOTLY = True
except Exception:
    HAS_PLOTLY = False

try:
    from pyvis.network import Network
    HAS_PYVIS = True
except Exception:
    HAS_PYVIS = False

# ------------------------------------------------------------------
# v2.5.2: ROBUST UMAP IMPORT — detects the 'umap' vs 'umap-learn' conflict
# ------------------------------------------------------------------
# The PyPI package 'umap' (a different project) also installs a top-level
# 'umap' module WITHOUT a UMAP class, shadowing 'umap-learn'. Detection:
#   1. import umap; if it exposes UMAP → all good.
#   2. else try 'from umap.umap_ import UMAP' (submodule often survives).
#   3. else disable UMAP with an actionable message; PCA fallback renders.
# requirements.txt guidance: keep 'umap-learn==0.6.1'; REMOVE 'umap'.
try:
    import umap as _umap_module
    if hasattr(_umap_module, 'UMAP'):
        umap = _umap_module
        HAS_UMAP = True
        UMAP_PROBLEM = ""
    else:
        try:
            from umap.umap_ import UMAP as _UMAP_CLASS
            class _UmapNamespaceShim:
                UMAP = _UMAP_CLASS
            umap = _UmapNamespaceShim()
            HAS_UMAP = True
            UMAP_PROBLEM = ("Namespace conflict detected: recovered UMAP via 'umap.umap_'. "
                            "Recommended fix: pip uninstall -y umap && pip install -U umap-learn")
        except Exception:
            umap = None
            HAS_UMAP = False
            UMAP_PROBLEM = ("The imported 'umap' module has no UMAP class — the unrelated PyPI package "
                            "'umap' is shadowing 'umap-learn'. Fix: pip uninstall -y umap && "
                            "pip install -U umap-learn (and remove 'umap' from requirements.txt). "
                            "A deterministic 3D PCA fallback is used meanwhile.")
except Exception as _umap_err:
    umap = None
    HAS_UMAP = False
    UMAP_PROBLEM = f"umap-learn not importable ({_umap_err}). A deterministic 3D PCA fallback is used."

try:
    from sklearn.preprocessing import StandardScaler
    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False

# ------------------------------------------------------------------
# GLOBAL PUBLICATION DEFAULTS + MEMORY GUARD
# ------------------------------------------------------------------
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif', 'Computer Modern Roman'],
    'axes.linewidth': 1.2,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.width': 1.0,
    'ytick.major.width': 1.0,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.facecolor': 'white',
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.edgecolor': '#2C3E50',
    'text.color': '#1a1a2e',
    'axes.labelcolor': '#1a1a2e',
    'xtick.color': '#2C3E50',
    'ytick.color': '#2C3E50',
    'figure.max_open_warning': 0,
})

plt.switch_backend('Agg')

# ------------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------------
st.set_page_config(
    page_title="AlloyExtraction Nexus — Memory-Hardened v2.5.2",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header { font-size: 2.6rem; font-weight: 800; color: #1a1a2e; margin-bottom: 0.3rem; letter-spacing: -0.5px; }
    .sub-header { font-size: 1.2rem; color: #5a5a7a; margin-bottom: 2rem; font-weight: 400; }
    .metric-card { background: linear-gradient(135deg, #f8f9fa 0%, #ffffff 100%); border-left: 4px solid #2980b9; padding: 1.2rem; border-radius: 8px; margin-bottom: 1rem; box-shadow: 0 2px 8px rgba(0,0,0,0.06); }
    .highlight-red { border-left-color: #c0392b; }
    .highlight-green { border-left-color: #27ae60; }
    .highlight-blue { border-left-color: #2980b9; }
    .highlight-gold { border-left-color: #f39c12; }
    .highlight-purple { border-left-color: #8e44ad; }
    .caption { font-size: 0.95rem; color: #555; font-style: italic; margin-bottom: 1rem; }
    .control-section { background: linear-gradient(180deg, #f5f7fa 0%, #eef1f5 100%); padding: 1rem; border-radius: 10px; margin-bottom: 1rem; border: 1px solid #dde2e8; }
    .section-title { font-size: 1.15rem; font-weight: 700; color: #2c3e50; margin-bottom: 0.8rem; border-bottom: 2px solid #3498db; padding-bottom: 0.3rem; }
    .memory-btn { background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%); color: white; font-weight: bold; border: none; padding: 0.6rem 1.2rem; border-radius: 6px; cursor: pointer; }
    .memory-btn:hover { background: linear-gradient(135deg, #c0392b 0%, #a93226 100%); }
    .diag-metric { display: inline-block; margin: 0.3rem 0.5rem 0.3rem 0; padding: 0.4rem 0.8rem; background: #f8f9fa; border-radius: 4px; font-size: 0.9rem; }
    .diag-warn { color: #c0392b; font-weight: 600; }
    .diag-ok { color: #27ae60; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# MEMORY EMERGENCY BUTTON (Sidebar top)
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🚨 Memory Management")
    if st.button("🧹 Clear All Memory & Cache", type="primary", key="clear_mem"):
        plt.close('all')
        gc.collect()
        st.cache_data.clear()
        st.cache_resource.clear()
        for key in list(st.session_state.keys()):
            if key not in ['doi_aliases', 'material_aliases', 'validation_cache', 'alias_temp_doi', 'alias_temp_mat']:
                del st.session_state[key]
        st.success("Memory cleared! Rerunning...")
        st.rerun()

# ------------------------------------------------------------------
# PERIODIC TABLE & METADATA
# ------------------------------------------------------------------
PERIODIC_TABLE = {
    'H','He','Li','Be','B','C','N','O','F','Ne','Na','Mg','Al','Si','P','S','Cl','Ar',
    'K','Ca','Sc','Ti','V','Cr','Mn','Fe','Co','Ni','Cu','Zn','Ga','Ge','As','Se','Br',
    'Kr','Rb','Sr','Y','Zr','Nb','Mo','Tc','Ru','Rh','Pd','Ag','Cd','In','Sn','Sb',
    'Te','I','Xe','Cs','Ba','La','Ce','Pr','Nd','Pm','Sm','Eu','Gd','Tb','Dy','Ho',
    'Er','Tm','Yb','Lu','Hf','Ta','W','Re','Os','Ir','Pt','Au','Hg','Tl','Pb','Bi',
    'Po','At','Rn','Fr','Ra','Ac','Th','Pa','U','Np','Pu','Am','Cm','Bk','Cf','Es',
    'Fm','Md','No','Lr','Rf','Db','Sg','Bh','Hs','Mt','Ds','Rg','Cn','Nh','Fl','Mc',
    'Lv','Ts','Og'
}

MODEL_META = {
    'modelA': {'name': 'Model A (Falcon 10B)', 'color': '#F39C12', 'short': 'Falcon 10B',
               'context_limit': 10000, 'context_note': '10k chars', 'is_limited': True},
    'modelB': {'name': 'Model B (Mistral 7B)', 'color': '#C0392B', 'short': 'Mistral 7B',
               'context_limit': 50000, 'context_note': '50k chars', 'is_limited': False},
    'modelC': {'name': 'Model C (Qwen 14B)',   'color': '#27AE60', 'short': 'Qwen 14B',
               'context_limit': 50000, 'context_note': '50k chars', 'is_limited': False},
    'modelD': {'name': 'Model D (Qwen 7B)',    'color': '#2980B9', 'short': 'Qwen 7B',
               'context_limit': 50000, 'context_note': '50k chars', 'is_limited': False},
}

TAXONOMY = {
    'Process Parameters': [
        'laser_power', 'current_density', 'irradiance', 'ved', 'aed', 'led',
        'time', 'duration', 'iterations', 'digital_twin', 'scan_speed',
        'hatch_spacing', 'beam_diameter', 'power', 'velocity', 'feed_rate', 'lpbf'
    ],
    'Mechanical Properties': [
        'elongation', 'hardness', 'yield_strength', 'youngs_modulus', 'uts',
        'strain_rate', 'nanoindentation', 'plasticity', 'sfe', 'toughness',
        'fatigue_life', 'creep_rate', 'fracture_toughness', 'modulus'
    ],
    'Microstructural Features': [
        'grain_size', 'layer_thickness', 'thickness', 'density', 'porosity',
        'material', 'smd', 'microstructural_similarity_index', 'surface_roughness',
        'cell_size', 'dendrite_spacing', 'phase_fraction', 'texture_index'
    ],
    'Thermal / Fluid': [
        'lewis_number', 'prandtl_number', 'thermal_conductivity', 'diffusivity',
        'peclet_number', 'marangoni_number', 'reynolds_number'
    ],
    'Computational / Method': [
        'fem', 'elastic_constant_calculation', 'elastic constant calculation',
        'accuracy', 'rmse', 'mae', 'r2_score', 'convergence_rate'
    ],
    'Alloy / Composition': [
        'alsimgzr', 'ti-au', 'ti3au', 'heas_mpeas', 'al', 'al2cu', 'nt_cu', 'cu6sn5',
        'au-ti', 'ti-cr', 'metallic_glass', 'b0.3er0.5al0.2n', 'aln', 'au', 'ti',
        'cu', 'fe', 'ti6al4v', 'ti2cu', 'cu-mn', 'cr0.4w0.5(zrhfnb)0.1',
        'cr0.5w0.3(vnbta)0.2', 'mo0.1ti0.8(vnbta)0.1', 'ti0.7(zrhfnb)0.3',
        'sdss_2507', 'sdss', 'strontium_titanate', 'steel_sheet', 'solder_interconnects',
        'tib2/alsimgzr', 'al-si-mg-zr', 'gold', 'tib2_al-si-mg-zr'
    ],
    'Uncertainty / Unknown': ['unknown', 'ambiguous', 'unclassified'],
}

CATEGORY_COLORS = {
    'Process Parameters':    '#FDEDEC',
    'Mechanical Properties': '#EBF5FB',
    'Microstructural Features':'#E9F7EF',
    'Thermal / Fluid':       '#FEF9E7',
    'Computational / Method':'#F5EEF8',
    'Alloy / Composition':   '#E8F6F3',
    'Uncertainty / Unknown': '#F2F3F4',
    'Other':                 '#FFFFFF',
}

SYNONYM_MAP = {
    'al–si–mg–zr alloy': 'alsimgzr',
    'al-si-mg-zr alloy': 'alsimgzr',
    'tib2/al–si–mg–zr alloy': 'tib2_alsimgzr',
    'ti–au': 'ti-au',
    'au-ti': 'ti-au',
    'aln ceramics': 'aln',
    'cu6sn5 imc': 'cu6sn5',
    'ti6al4v matrix': 'ti6al4v',
    'ti6al4v alloy': 'ti6al4v',
    'ti2cu imc': 'ti2cu',
    'ti2cu imc/ti6al4v matrix': 'ti2cu_ti6al4v',
    'cu–mn': 'cu-mn',
    'strontium titanate': 'strontium_titanate',
    'steel sheet': 'steel_sheet',
    'solder interconnects': 'solder_interconnects',
    'b0.3er0.5al0.2n': 'b0.3er0.5al0.2n',
    'heas_mpeas': 'heas_mpeas',
    'metallic_glass': 'metallic_glass',
    'lpbf': 'lpbf',
    'sdss_2507': 'sdss_2507',
    'sdss': 'sdss',
    'nt_cu': 'nt_cu',
    'yield_strength': 'yield_strength',
    'nanoindentation': 'nanoindentation',
    'lewis_number': 'lewis_number',
    'laser_power': 'laser_power',
    'ti-cr alloy': 'ti-cr',
    'gold': 'au',
    'tib2_al-si-mg-zr': 'tib2_alsimgzr',
}

# ------------------------------------------------------------------
# 50+ COLORMAP CATALOG (v2.3+)
# ------------------------------------------------------------------
COLORMAP_CATALOG = {
    "Perceptually Uniform": [
        "viridis", "plasma", "inferno", "magma", "cividis"
    ],
    "Sequential": [
        "turbo", "jet", "rainbow", "gist_rainbow", "gist_ncar", "nipy_spectral",
        "gnuplot", "gnuplot2", "CMRmap", "cubehelix", "brg", "afmhot",
        "hot", "cool", "spring", "summer", "autumn", "winter", "copper",
        "bone", "pink", "terrain", "ocean",
        "YlOrRd", "YlOrBr", "YlGn", "YlGnBu", "OrRd", "Oranges",
        "Reds", "Greens", "Blues", "Purples", "Greys", "GnBu", "BuGn",
        "BuPu", "PuBu", "PuBuGn", "PuRd", "RdPu", "Wistia"
    ],
    "Diverging": [
        "coolwarm", "bwr", "seismic", "RdYlBu", "RdYlGn", "Spectral"
    ],
    "Cyclic": [
        "twilight", "twilight_shifted", "hsv", "flag", "prism"
    ],
    "Qualitative (≤20)": [
        "tab10", "tab20", "Set1", "Set2", "Set3", "Paired", "Dark2", "Accent", "Pastel1", "Pastel2"
    ]
}
ALL_COLORMAPS = []
for group, cmaps in COLORMAP_CATALOG.items():
    ALL_COLORMAPS.extend(cmaps)
ALL_COLORMAPS = sorted(list(set(ALL_COLORMAPS)))

# ------------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------------
def normalize_term(term: str) -> str:
    t = term.strip().lower()
    t = t.replace('–', '-').replace('—', '-')
    return SYNONYM_MAP.get(t, t)

def get_category(term: str) -> str:
    t = term.lower()
    for cat, terms in TAXONOMY.items():
        if t in [x.lower() for x in terms]:
            return cat
    return 'Other'

def get_contrast_text_color(hex_color: str) -> str:
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255
    return "white" if luminance < 0.5 else "#2C3E50"

def color_chip_html(hex_color: str) -> str:
    """v2.5.0: small inline color swatch used by the Chord Legend Text Editor."""
    return (f"<span style='display:inline-block; width:12px; height:12px; "
            f"background:{hex_color}; border:1px solid #333; border-radius:2px; "
            f"margin-right:6px; vertical-align:middle;'></span>")

def prettify_material(name: str) -> str:
    overrides = {
        'heas_mpeas': 'HEAs / MPEAs',
        'metallic_glass': 'Metallic Glass',
        'strontium_titanate': 'SrTiO₃',
        'steel_sheet': 'Steel Sheet',
        'solder_interconnects': 'Solder Interconnects',
        'nanoindentation': 'Nanoindentation',
        'yield_strength': 'Yield Strength',
        'laser_power': 'Laser Power',
        'lewis_number': 'Lewis Number',
        'lpbf': 'LPBF',
        'sdss_2507': 'SDSS 2507',
        'sdss': 'SDSS',
        'nt_cu': 'NT Cu',
        'tib2_alsimgzr': 'TiB₂/Al-Si-Mg-Zr',
        'ti2cu_ti6al4v': 'Ti₂Cu / Ti-6Al-4V',
        'b0.3er0.5al0.2n': 'B₀.₃Er₀.₅Al₀.₂N',
    }
    if name in overrides:
        return overrides[name]
    s = name.lower()
    parts = []
    i = 0
    while i < len(s):
        matched = False
        if i + 1 < len(s):
            two_check = s[i].upper() + s[i+1].lower()
            if two_check in PERIODIC_TABLE:
                parts.append(two_check)
                i += 2
                matched = True
        if not matched:
            one = s[i].upper()
            if one in PERIODIC_TABLE and s[i].isalpha():
                parts.append(one)
                i += 1
                matched = True
        if not matched:
            parts.append(s[i])
            i += 1
    result = []
    for j, p in enumerate(parts):
        if j > 0 and p in PERIODIC_TABLE and parts[j-1] in PERIODIC_TABLE:
            result.append('-')
        result.append(p)
    pretty = ''.join(result)
    if pretty and pretty[0].islower():
        pretty = pretty[0].upper() + pretty[1:]
    return pretty if pretty != name else name.replace('_', ' ').title()

# ------------------------------------------------------------------
# HYBRID MATERIAL VALIDATOR
# ------------------------------------------------------------------
def llm_validate_material(term: str) -> dict:
    return {'is_material': None, 'method': 'llm_stub', 'reason': 'No LLM loaded'}

def regex_validate_material(term: str) -> dict:
    t = term.lower()
    if t in [x.lower() for x in TAXONOMY['Alloy / Composition']]:
        return {'is_material': True, 'method': 'taxonomy', 'reason': 'Listed in Alloy/Composition taxonomy'}
    for cat, terms in TAXONOMY.items():
        if cat != 'Alloy / Composition' and t in [x.lower() for x in terms]:
            return {'is_material': False, 'method': 'taxonomy', 'reason': f'Listed in {cat} taxonomy'}
    found_elements = set()
    s = t
    i = 0
    while i < len(s):
        matched = False
        if i + 1 < len(s):
            two = s[i].upper() + s[i+1].lower()
            if two in PERIODIC_TABLE:
                found_elements.add(two)
                i += 2
                matched = True
        if not matched:
            one = s[i].upper()
            if one in PERIODIC_TABLE and s[i].isalpha():
                found_elements.add(one)
            i += 1
    indicators = ['alloy', 'imc', 'matrix', 'ceramic', 'intermetallic', 'metal', 'glass', 'solder']
    has_indicator = any(ind in t for ind in indicators)
    if len(found_elements) >= 2 or has_indicator:
        return {'is_material': True, 'method': 'regex+periodic_table',
                'reason': f'Elements: {", ".join(sorted(found_elements))}' + ('; indicator' if has_indicator else '')}
    if len(found_elements) == 1 and len(t) <= 2:
        return {'is_material': True, 'method': 'regex+periodic_table', 'reason': f'Element symbol: {list(found_elements)[0]}'}
    return {'is_material': False, 'method': 'regex', 'reason': 'No material signatures detected'}

def validate_material(term: str, use_llm: bool = False) -> dict:
    if use_llm:
        llm_res = llm_validate_material(term)
        if llm_res['is_material'] is not None:
            return llm_res
    return regex_validate_material(term)

# ------------------------------------------------------------------
# CACHED DATA LOADING
# ------------------------------------------------------------------
DEFAULT_DATA_A = """DOI,Materials_Alloys
10.1007/s40195-025-01825-1,"alsimgzr, lpbf"
10.1016/j.apenergy.2024.122901,"b0.3er0.5al0.2n, aln"
10.1016/j.commatsci.2025.113875,"ti-au, alsimgzr"
10.1016/j.engappai.2024.107902,"heas_mpeas"
10.1016/j.ijsolstr.2024.112894,"al, al2cu"
10.1016/j.jallcom.2024.174876,"nt_cu, cu6sn5"
10.1016/j.jestch.2023.101413,"au-ti"
10.1016/j.measurement.2024.114123,"lewis_number"
10.1016/j.msea.2025.148865,"yield_strength, alsimgzr"
10.1016/j.scriptamat.2024.116027,"ti-cr"
10.1016/j.surfin.2023.102728,"cu6sn5"
10.1080/17452759.2024.2416518,"alsimgzr, metallic_glass"
10.1109/ICEPT56209.2022.9873310,"cu6sn5"
10.3390/met12060964,"heas_mpeas"
10.3390/met12111884,"strontium_titanate, steel_sheet"
10.26434/chemrxiv-2025-sk6h5,"alsimgzr, sdss_2507, laser_power, fe"
"""

DEFAULT_DATA_B = """DOI,Materials_Alloys
10.1007/s40195-025-01825-1,"al–si–mg–zr alloy, lpbf, alsimgzr, tib2/al–si–mg–zr alloy"
10.1016/j.apenergy.2024.122901,"b0.3er0.5al0.2n"
10.1016/j.commatsci.2025.113875,"ti-au"
10.1016/j.engappai.2024.107902,"heas_mpeas"
10.1016/j.ijsolstr.2024.112894,"al, ti3au, nanoindentation, al2cu"
10.1016/j.jallcom.2024.174876,"nt_cu, cu6sn5"
10.1016/j.jestch.2023.101413,"au-ti"
10.1016/j.measurement.2024.114123,"lewis_number"
10.1016/j.msea.2025.148865,"yield_strength, alsimgzr"
10.1016/j.scriptamat.2024.116027,"ti-cr alloy"
10.1016/j.surfin.2023.102728,"lewis_number, cu6sn5, solder interconnects"
10.1080/17452759.2024.2416518,"lpbf, alsimgzr, metallic_glass"
10.1109/ICEPT56209.2022.9873310,"cu6sn5 imc"
10.3390/met12060964,"heas_mpeas"
10.3390/met12111884,"strontium titanate, steel sheet, nanoindentation"
10.26434/chemrxiv-2025-sk6h5,"alsimgzr, sdss_2507, nanoindentation, laser_power, fe"
"""

DEFAULT_DATA_C = """DOI,Materials_Alloys
10.1007/s00366-025-02117-z,"laser_power, yield_strength, cu–mn"
10.1016/j.commatsci.2025.113875,"ti3au, yield_strength"
10.1016/j.engappai.2024.107902,"cr0.4w0.5(zrhfnb)0.1, heas_mpeas, cr0.5w0.3(vnbta)0.2, mo0.1ti0.8(vnbta)0.1, ti0.7(zrhfnb)0.3"
10.1016/j.ijsolstr.2024.112894,"nanoindentation, al, al2cu, yield_strength"
10.1016/j.jallcom.2024.174876,"cu6sn5"
10.1016/j.jestch.2023.101413,"ti3au"
10.1016/j.matdes.2024.113312,"ti6al4v, ti6al4v matrix, lewis_number, ti6al4v alloy, ti2cu imc, ti2cu imc/ti6al4v matrix, yield_strength"
10.1016/j.surfin.2023.102728,"cu6sn5"
10.1080/17452759.2024.2416518,"alsimgzr, metallic_glass"
"""

DEFAULT_DATA_D = """DOI,Materials_Alloys
10.1016/j.apenergy.2024.122901,"b0.3er0.5al0.2n, aln ceramics, b0.3er0.5al0.2n, aln"
10.1016/j.commatsci.2025.113875,"ti-au, alsimgzr, ti–au"
10.1016/j.commatsci.2025.114456,"au, alsimgzr"
10.1016/j.jallcom.2024.174876,"cu, nt_cu, cu6sn5"
10.1016/j.jestch.2023.101413,"ti, alsimgzr, ti-au, gold, ti3au, lewis_number"
10.1016/j.matdes.2024.113312,"ti6al4v, cu, cu, ti6al4v"
10.1016/j.msea.2025.148865,"alsimgzr, yield_strength"
10.1080/17452759.2024.2416518,"metallic_glass, alsimgzr"
10.26434/chemrxiv-2025-sk6h5,"lewis_number, nanoindentation, sdss_2507, laser_power, sdss"
"""

@st.cache_data(ttl=600, max_entries=3, show_spinner="Parsing CSV data...")
def parse_alloys_csv_cached(filepath_or_content, model_name):
    try:
        if os.path.exists(filepath_or_content):
            with open(filepath_or_content, 'r', encoding='utf-8') as f:
                raw = f.read()
        else:
            raw = filepath_or_content
    except Exception:
        raw = filepath_or_content
    lines = [l.strip() for l in raw.splitlines() if l.strip()]
    if not lines:
        return {}
    records = []
    if lines[0].startswith('DOI,') or lines[0].startswith('doi,'):
        df = pd.read_csv(pd.io.common.StringIO(raw))
        df.columns = [c.strip() for c in df.columns]
        for _, row in df.iterrows():
            doi = str(row.iloc[0]).strip()
            mats = str(row.iloc[1]).strip() if len(row) > 1 else ""
            records.append((doi, mats))
    else:
        for line in lines:
            if ':' in line and '.pdf' in line.split(':')[0]:
                left, right = line.split(':', 1)
                doi = left.replace('.pdf', '').replace('_', '/').strip()
                records.append((doi, right.strip()))
            elif ',' in line:
                parts = line.split(',', 1)
                records.append((parts[0].strip(), parts[1].strip() if len(parts) > 1 else ""))
    data = defaultdict(lambda: defaultdict(int))
    for doi, mat_str in records:
        if not doi or doi.lower() == 'doi':
            continue
        mats = [normalize_term(m) for m in mat_str.split(',') if m.strip()]
        seen = set()
        for m in mats:
            if m and m not in seen:
                seen.add(m)
                data[doi][m] += 1
    return dict(data)

@st.cache_data(ttl=600, max_entries=1, show_spinner="Loading data...")
def load_data_from_disk_or_default():
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    ALLOYS_DIR = os.path.join(SCRIPT_DIR, "alloys_materials")
    os.makedirs(ALLOYS_DIR, exist_ok=True)
    paths = {
        'modelA': os.path.join(ALLOYS_DIR, "alloys_materials_in_documents_searched_via_LLM_modelA.csv"),
        'modelB': os.path.join(ALLOYS_DIR, "alloys_materials_in_documents_searched_via_LLM_modelB.csv"),
        'modelC': os.path.join(ALLOYS_DIR, "alloys_materials_in_documents_searched_via_LLM_modelC.csv"),
        'modelD': os.path.join(ALLOYS_DIR, "alloys_materials_in_documents_searched_via_LLM_modelD.csv"),
    }
    loaded = {}
    for key, path in paths.items():
        if os.path.exists(path):
            loaded[key] = parse_alloys_csv_cached(path, MODEL_META[key]['name'])
        else:
            default = {'modelA': DEFAULT_DATA_A, 'modelB': DEFAULT_DATA_B, 'modelC': DEFAULT_DATA_C, 'modelD': DEFAULT_DATA_D}[key]
            loaded[key] = parse_alloys_csv_cached(default, MODEL_META[key]['name'])
    return loaded

# ------------------------------------------------------------------
# ALIAS MANAGEMENT
# ------------------------------------------------------------------
def init_aliases(all_dois, all_materials):
    if 'doi_aliases' not in st.session_state:
        st.session_state.doi_aliases = {}
    for i, doi in enumerate(sorted(all_dois)):
        if doi not in st.session_state.doi_aliases:
            st.session_state.doi_aliases[doi] = f"[{chr(65 + i)}]" if i < 26 else f"[{i+1}]"

    if 'material_aliases' not in st.session_state:
        st.session_state.material_aliases = {}
    for mat in sorted(all_materials):
        if mat not in st.session_state.material_aliases:
            st.session_state.material_aliases[mat] = prettify_material(mat)

def get_alias(doi):
    return st.session_state.doi_aliases.get(doi, doi[:20])

def get_mat_label(mat):
    return st.session_state.material_aliases.get(mat, mat)

# ------------------------------------------------------------------
# CACHED FILTERING
# ------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner="Validating materials...")
def filter_data_by_validation_cached(data_dict_tuple, materials_only, enable_validator):
    data_dict = {k: dict(v) for k, v in data_dict_tuple}
    if not enable_validator or not materials_only:
        return data_dict
    filtered = {}
    for mk, data in data_dict.items():
        fdata = {}
        for doi, mats in data.items():
            fmats = {}
            for mat, cnt in mats.items():
                res = validate_material(mat, use_llm=False)
                if res['is_material']:
                    fmats[mat] = cnt
            if fmats:
                fdata[doi] = fmats
        filtered[mk] = fdata
    return filtered

# ------------------------------------------------------------------
# CACHED UMAP EMBEDDING (v2.5.2: guarded — never raises, returns None on failure)
# ------------------------------------------------------------------
@st.cache_resource(ttl=600, max_entries=3, show_spinner="Computing UMAP embedding...")
def compute_umap_embedding_cached(features_tuple, n_neighbors, min_dist, metric):
    if not HAS_UMAP or not HAS_SKLEARN:
        return None
    try:
        features = np.array(features_tuple, dtype=float)
        n_samples = len(features)
        nn = min(n_neighbors, n_samples - 1)
        if nn < 2 or n_samples < 3:
            return None
        scaler = StandardScaler()
        X = scaler.fit_transform(features)
        reducer = umap.UMAP(n_components=3, n_neighbors=nn, min_dist=min_dist,
                            metric=metric, random_state=42)
        emb = reducer.fit_transform(X)
        return emb.tolist()
    except Exception:
        return None

# ------------------------------------------------------------------
# v2.5.2: DETERMINISTIC 3D PCA FALLBACK (used when UMAP is unavailable)
# ------------------------------------------------------------------
def compute_pca_fallback_3d(features):
    """Standardize → PCA(3). Zero-pads if fewer than 3 components are possible."""
    from sklearn.decomposition import PCA
    X = StandardScaler().fit_transform(np.asarray(features, dtype=float))
    n_samples, n_features = X.shape
    k = max(1, min(3, n_samples, n_features))
    emb = PCA(n_components=k, random_state=42).fit_transform(X)
    if emb.shape[1] < 3:
        emb = np.hstack([emb, np.zeros((n_samples, 3 - emb.shape[1]))])
    return emb

# ------------------------------------------------------------------
# v2.5.2: SAFE HTML COMPONENT RENDERER
# ------------------------------------------------------------------
def render_html_component(html_str: str, height_px: int = 400):
    """Streamlit >= 1.69 rejects height=0 (StreamlitInvalidHeightError).
    Height must be a POSITIVE integer, 'stretch', or 'content'. Clamp to >= 1.
    Falls back to st.components.v1.html on builds without st.iframe."""
    h = max(1, int(height_px))
    try:
        st.iframe(html_str, height=h)
    except Exception:
        try:
            import streamlit.components.v1 as _components
            _components.html(html_str, height=h)
        except Exception as e:
            st.error(f"HTML component render failed: {e}")

# ------------------------------------------------------------------
# CACHED PYVIS NETWORK
# ------------------------------------------------------------------
@st.cache_resource(ttl=300, max_entries=3, show_spinner="Building network graph...")
def get_network_html_cached(display_data_json,
                             height_px=720,
                             gravity=-9000, central_gravity=0.35,
                             spring_length=140, spring_strength=0.04,
                             damping=0.09, stabilization_iters=200,
                             paper_bg='#E8F4FD', paper_border='#2980B9',
                             paper_border_width=2, paper_size=18,
                             paper_font_size=14, paper_font_face='arial',
                             mat_border='#555555', mat_border_width=2,
                             mat_size=14, mat_font_size=12,
                             edge_width_cap=4, show_legend=True):
    if not HAS_PYVIS:
        return None, ""
    import json
    display_data = json.loads(display_data_json)

    net = Network(height=f'{height_px}px', width='100%', bgcolor='white',
                  font_color='black', heading='')
    net.barnes_hut(gravity=gravity, central_gravity=central_gravity,
                   spring_length=spring_length,
                   spring_strength=spring_strength, damping=damping)

    all_papers = set()
    all_materials = set()
    for data in display_data.values():
        all_papers.update(data.keys())
        for mats in data.values():
            all_materials.update(mats.keys())

    for doi in sorted(all_papers):
        alias = get_alias(doi)
        net.add_node(doi, label=alias, title=f"DOI: {doi}", shape='box',
                     color={'background': paper_bg, 'border': paper_border},
                     borderWidth=paper_border_width,
                     font={'size': paper_font_size, 'face': paper_font_face, 'color': '#1a1a2e'},
                     size=paper_size)

    for mat in sorted(all_materials):
        cat = get_category(mat)
        fill = CATEGORY_COLORS.get(cat, '#FFFFFF')
        net.add_node(mat, label=get_mat_label(mat), shape='dot',
                     color={'background': fill, 'border': mat_border},
                     borderWidth=mat_border_width,
                     font={'size': mat_font_size, 'color': '#2c3e50'},
                     size=mat_size,
                     title=f"Category: {cat}")

    for model_key, data in display_data.items():
        meta = MODEL_META[model_key]
        for doi, mats in data.items():
            for mat, cnt in mats.items():
                net.add_edge(doi, mat, width=min(cnt, edge_width_cap),
                             color=meta['color'],
                             title=f"{meta['name']}: {cnt}x",
                             smooth={'type': 'continuous'})

    net.set_options(
        '{"physics": {"stabilization": {"iterations": '
        + str(stabilization_iters)
        + '}}, "interaction": {"hover": true, "tooltipDelay": 100}}'
    )

    with tempfile.NamedTemporaryFile(delete=False, suffix='.html', mode='w', encoding='utf-8') as f:
        net.save_graph(f.name)
        with open(f.name, 'r', encoding='utf-8') as hf:
            html = hf.read()
        os.remove(f.name)

    legend_html = """
    <div style="margin-top:8px; padding:10px; background:#f8f9fa; border:1px solid #dde2e8; border-radius:6px; font-family:serif;">
    <strong style="font-size:1.05rem;">Model Edge Legend</strong><br>
    <span style="display:inline-block; width:14px; height:14px; background:#F39C12; margin-right:6px; border:1px solid black;"></span> Falcon 10B (10k chars)<br>
    <span style="display:inline-block; width:14px; height:14px; background:#C0392B; margin-right:6px; border:1px solid black;"></span> Mistral 7B<br>
    <span style="display:inline-block; width:14px; height:14px; background:#27AE60; margin-right:6px; border:1px solid black;"></span> Qwen 14B<br>
    <span style="display:inline-block; width:14px; height:14px; background:#2980B9; margin-right:6px; border:1px solid black;"></span> Qwen 7B<br>
    <span style="display:inline-block; width:14px; height:14px; background:#8E44AD; margin-right:6px; border:1px solid black;"></span> Consensus (≥2 models)
    </div>
    """ if show_legend else ""
    return html, legend_html

# ------------------------------------------------------------------
# FIGURE RENDERING WITH GUARANTEED CLEANUP
# ------------------------------------------------------------------
def render_matplotlib_figure(fig, filename, dpi=300, fmt="PNG"):
    """Render a Matplotlib figure in Streamlit and offer a download button.

    fmt: 'PNG' (raster, uses dpi), 'PDF' or 'SVG' (vector, dpi ignored).
    """
    if fig is None:
        return
    buf = None
    fmt_u = (fmt or "PNG").upper()
    try:
        st.pyplot(fig)
        buf = BytesIO()
        base = filename.rsplit(".", 1)[0] if "." in filename else filename
        if fmt_u == "PDF":
            fig.savefig(buf, format="pdf", bbox_inches='tight', facecolor='white')
            mime, ext = "application/pdf", ".pdf"
        elif fmt_u == "SVG":
            fig.savefig(buf, format="svg", bbox_inches='tight', facecolor='white')
            mime, ext = "image/svg+xml", ".svg"
        else:
            fig.savefig(buf, format="png", dpi=dpi, bbox_inches='tight', facecolor='white')
            mime, ext = "image/png", ".png"
        buf.seek(0)
        out_name = base + ext
        st.download_button(f"⬇️ Download {base} ({fmt_u})", buf,
                           file_name=out_name, mime=mime,
                           key=f"dl_{base}_{fmt_u.lower()}")
    except Exception as e:
        st.error(f"Figure render failed: {e}")
    finally:
        if fig:
            plt.close(fig)

# ------------------------------------------------------------------
# v2.5.0 UNIFIED CHORD — Label Modes + Legend/Model Toggles + EDITABLE LEGEND TEXTS
# ------------------------------------------------------------------
def draw_unified_chord(all_models_data, figsize=(16, 16), radius=1.0,
                       node_width=0.08, ribbon_alpha=0.55, font_size=10,
                       paper_span=np.pi * 0.80, material_span=np.pi * 0.80,
                       min_ribbon_width=0.8, max_ribbon_width=6.0,
                       cmap_name='turbo', gap_padding=0.015,
                       label_offset=0.20, curve_tension=0.35,
                       label_mode='radial',
                       show_models=None,
                       show_legend=True, legend_position='lower right',
                       title_text='Unified Cross-Model Extraction Chord',
                       title_size=18, title_pad=20,
                       doi_color='#34495E', consensus_color='#8E44AD',
                       node_edgecolor='black', node_edgewidth=0.8,
                       wedge_alpha=0.9, label_color='#1a1a2e',
                       legend_fontsize=10, legend_title='Legend',
                       legend_title_fontsize=11,
                       legend_labels=None):
    """
    v2.5.0 Chord diagram with:
    - 4 label modes: radial, parallel, vertical, inclined
    - Per-model & consensus/DOI visibility toggles
    - Dynamic label padding & gap separation
    - Auto colormap fallback for >20 materials
    - FIXED: Label alignment logic to prevent bunching in center.
    - FIXED: Material label color is now always dark for visibility on white background.
    - NEW (v2.5.0): `legend_labels` — dict of editable legend texts keyed by
      'modelA', 'modelB', 'modelC', 'modelD', 'consensus', 'doi_nodes'.
      Any entry that is None/empty/whitespace falls back to its default label,
      so a cleared text field never produces a blank legend row.
      `legend_title` and `legend_title_fontsize` are now fully user-driven.
    """
    if show_models is None:
        show_models = {'modelB': True, 'modelC': True, 'modelD': True,
                       'consensus': True, 'doi_nodes': True}

    figsize = (min(figsize[0], 24), min(figsize[1], 24))

    # Filter data by selected models
    filtered_data = {}
    for mk, data in all_models_data.items():
        if show_models.get(mk, True):
            filtered_data[mk] = data
    if not filtered_data:
        return None

    all_dois = sorted({d for data in filtered_data.values() for d in data})
    all_mats = sorted({m for data in filtered_data.values() for mats in data.values() for m in mats})
    if not all_dois or not all_mats:
        return None

    n_mats = len(all_mats)
    actual_cmap = cmap_name
    qual_cmaps = ['tab20', 'tab10', 'Set1', 'Set2', 'Set3', 'Paired', 'Dark2', 'Accent', 'Pastel1', 'Pastel2']
    if actual_cmap in qual_cmaps and n_mats > 20:
        actual_cmap = 'turbo'
    elif actual_cmap in qual_cmaps and n_mats > 10:
        actual_cmap = 'tab20'

    cmap = plt.get_cmap(actual_cmap, max(n_mats, 1))
    mat_colors = {mat: mcolors.to_hex(cmap(i)) for i, mat in enumerate(all_mats)}

    doi_counts = defaultdict(int)
    mat_counts = defaultdict(int)
    connections = []
    for mk, data in filtered_data.items():
        for doi, mats in data.items():
            for mat, cnt in mats.items():
                doi_counts[doi] += cnt
                mat_counts[mat] += cnt
                connections.append((doi, mat, cnt, mk))

    pair_models = defaultdict(list)
    for doi, mat, cnt, mk in connections:
        pair_models[(doi, mat)].append(mk)

    unique_connections = []
    for (doi, mat), models in pair_models.items():
        total_cnt = sum(c for d, m, c, k in connections if d == doi and m == mat)
        consensus = len(models)
        if consensus >= 2 and not show_models.get('consensus', True):
            pass
        unique_connections.append((doi, mat, total_cnt, consensus, models))

    # --- PAPER ARC (top half) ---
    p_total = sum(doi_counts.values())
    n_dois = len(all_dois)
    total_gap = gap_padding * n_dois
    available_paper = paper_span - total_gap
    p_start = np.pi / 2 + available_paper / 2 + total_gap / 2
    p_angles = {}
    cur = p_start
    for doi in all_dois:
        cnt = doi_counts[doi]
        w = (cnt / p_total) * available_paper if p_total > 0 else 0
        p_angles[doi] = {'start': cur, 'end': cur - w, 'mid': cur - w / 2, 'width': w}
        cur -= (w + gap_padding)

    # --- MATERIAL ARC (bottom half) ---
    m_total = sum(mat_counts.values())
    n_mats = len(all_mats)
    total_mgap = gap_padding * n_mats
    available_mat = material_span - total_mgap
    m_start = -np.pi / 2 - available_mat / 2 - total_mgap / 2
    m_angles = {}
    cur = m_start
    for mat in all_mats:
        cnt = mat_counts[mat]
        w = (cnt / m_total) * available_mat if m_total > 0 else 0
        m_angles[mat] = {'start': cur, 'end': cur + w, 'mid': cur + w / 2, 'width': w}
        cur += (w + gap_padding)

    fig, ax = plt.subplots(figsize=figsize, facecolor='white')
    ax.set_facecolor('white')

    # --- Helper: compute label transform for a given angle ---
    def compute_label_transform(angle_rad, mode, is_paper=True):
        """Returns (rotation_deg, ha, va, offset_x, offset_y)"""
        deg = np.degrees(angle_rad)
        deg_norm = deg % 360  # Normalize to 0-360 range

        # Default offsets
        offset_x, offset_y = 0, 0

        if mode == 'radial':
            # Text points away from center
            if 90 < deg_norm < 270:
                # Left side: Text should go Left (ha='right')
                text_rot = deg_norm - 180
                ha = 'right'
            else:
                # Right side: Text should go Right (ha='left')
                text_rot = deg_norm
                ha = 'left'

            # Vertical alignment based on top/bottom arc
            if is_paper:
                # Top arc: Text should be Above (va='bottom')
                va = 'bottom'
                if 80 < deg_norm < 100: ha = 'center'
            else:
                # Bottom arc: Text should be Below (va='top')
                va = 'top'
                if 260 < deg_norm < 280: ha = 'center'

        elif mode == 'parallel':
            # Tangent to the circle
            text_rot = deg_norm + 90
            if text_rot > 180: text_rot -= 360

            # Ensure text is upright
            if text_rot > 90 or text_rot < -90:
                 text_rot += 180
                 if text_rot > 180: text_rot -= 360

            ha = 'center'
            va = 'center'
            # Push out slightly
            if is_paper:
                 va = 'bottom'
            else:
                 va = 'top'

        elif mode == 'vertical':
            text_rot = 0
            ha = 'center'
            va = 'bottom' if is_paper else 'top'
            # To prevent crossing center for long labels on sides:
            if 90 < deg_norm < 270:
                ha = 'right' # Push left
            else:
                ha = 'left' # Push right

        elif mode == 'inclined':
            # 45 degree slant
            if is_paper:
                if deg_norm < 90: # Top Right
                    text_rot = 30
                    ha = 'left'
                    va = 'bottom'
                elif deg_norm > 90: # Top Left
                    text_rot = -30
                    ha = 'right'
                    va = 'bottom'
                else:
                    text_rot = 0
                    ha = 'center'
                    va = 'bottom'
            else:
                # Bottom
                if deg_norm < 270: # Bottom Left
                     text_rot = 30
                     ha = 'right'
                     va = 'top'
                else: # Bottom Right
                     text_rot = -30
                     ha = 'left'
                     va = 'top'

        else:
            text_rot = 0
            ha = 'center'
            va = 'center'

        return text_rot, ha, va, offset_x, offset_y

    # --- DRAW PAPER NODES (top arc) ---
    if show_models.get('doi_nodes', True):
        for doi, ang in p_angles.items():
            wdg = Wedge((0, 0), radius,
                        np.degrees(ang['end']), np.degrees(ang['start']),
                        width=node_width, facecolor=doi_color, edgecolor=node_edgecolor,
                        linewidth=node_edgewidth, alpha=wedge_alpha, zorder=5)
            ax.add_patch(wdg)

            lr = radius + node_width + label_offset
            x = lr * np.cos(ang['mid'])
            y = lr * np.sin(ang['mid'])
            alias = get_alias(doi)

            text_rot, ha, va, _, _ = compute_label_transform(ang['mid'], label_mode, is_paper=True)

            ax.text(x, y, alias, ha=ha, va=va, fontsize=font_size,
                    fontweight='bold', color=label_color, zorder=6,
                    clip_on=False, rotation=text_rot, rotation_mode='anchor')

    # --- DRAW MATERIAL NODES (bottom arc) ---
    for mat, ang in m_angles.items():
        fill = mat_colors[mat]
        wdg = Wedge((0, 0), radius,
                    np.degrees(ang['start']), np.degrees(ang['end']),
                    width=node_width, facecolor=fill, edgecolor=node_edgecolor,
                    linewidth=node_edgewidth, alpha=wedge_alpha, zorder=5)
        ax.add_patch(wdg)

        lr = radius + node_width + label_offset
        x = lr * np.cos(ang['mid'])
        y = lr * np.sin(ang['mid'])

        text_rot, ha, va, _, _ = compute_label_transform(ang['mid'], label_mode, is_paper=False)

        # FIX: Always use dark text color because labels are drawn on white background
        txt_color = label_color

        label = get_mat_label(mat)
        ax.text(x, y, label, ha=ha, va=va, fontsize=font_size - 1,
                fontweight='bold', color=txt_color, zorder=6,
                clip_on=False, rotation=text_rot, rotation_mode='anchor')

    # --- DRAW RIBBONS ---
    max_count = max([c for _, _, c, _, _ in unique_connections]) if unique_connections else 1
    for doi, mat, count, consensus, models in unique_connections:
        if doi not in p_angles or mat not in m_angles:
            continue
        if not show_models.get('doi_nodes', True):
            continue
        visible_models = [m for m in models if show_models.get(m, True)]
        if not visible_models:
            continue

        pa = p_angles[doi]
        ma = m_angles[mat]
        r_rib = radius - node_width / 2
        x1 = r_rib * np.cos(pa['mid'])
        y1 = r_rib * np.sin(pa['mid'])
        x2 = r_rib * np.cos(ma['mid'])
        y2 = r_rib * np.sin(ma['mid'])
        a1, a2 = pa['mid'], ma['mid']

        if abs(a1 - a2) > np.pi:
            if a1 > a2:
                a2 += 2 * np.pi
            else:
                a1 += 2 * np.pi

        cp_r = r_rib * curve_tension
        cp1_a = a1 * 0.70 + a2 * 0.30
        cp2_a = a1 * 0.30 + a2 * 0.70
        cp1x, cp1y = cp_r * np.cos(cp1_a), cp_r * np.sin(cp1_a)
        cp2x, cp2y = cp_r * np.cos(cp2_a), cp_r * np.sin(cp2_a)
        verts = [(x1, y1), (cp1x, cp1y), (cp2x, cp2y), (x2, y2)]
        codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]
        path = Path(verts, codes)

        if consensus >= 2 and show_models.get('consensus', True):
            color = consensus_color
            alpha = 0.9
        else:
            color = MODEL_META[visible_models[0]]['color']
            alpha = ribbon_alpha

        lw = min_ribbon_width + (max_ribbon_width - min_ribbon_width) * (count / max_count)
        patch = PathPatch(path, facecolor='none', edgecolor=color,
                          linewidth=lw, alpha=alpha, zorder=2, capstyle='round')
        ax.add_patch(patch)

    # --- AXIS & LEGEND ---
    pad = radius + node_width + label_offset + 0.30
    ax.set_xlim(-pad, pad)
    ax.set_ylim(-pad, pad)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title_text, fontsize=title_size, fontweight='bold',
                 pad=title_pad, color=label_color)

    # --- v2.5.0: resolve EDITABLE legend labels (blank/whitespace → default) ---
    default_leg_labels = {
        'modelA': MODEL_META['modelA']['name'],
        'modelB': MODEL_META['modelB']['name'],
        'modelC': MODEL_META['modelC']['name'],
        'modelD': MODEL_META['modelD']['name'],
        'consensus': 'Consensus (≥2 models)',
        'doi_nodes': 'Document (DOI)',
    }
    resolved_leg_labels = dict(default_leg_labels)
    if legend_labels:
        for _lk, _lv in legend_labels.items():
            if isinstance(_lv, str) and _lv.strip():
                resolved_leg_labels[_lk] = _lv.strip()

    # Build legend only for visible items, using the resolved (editable) texts
    legend_elements = []
    if show_models.get('modelA', True):
        legend_elements.append(mpatches.Patch(facecolor=MODEL_META['modelA']['color'], edgecolor=node_edgecolor, label=resolved_leg_labels['modelA']))
    if show_models.get('modelB', True):
        legend_elements.append(mpatches.Patch(facecolor=MODEL_META['modelB']['color'], edgecolor=node_edgecolor, label=resolved_leg_labels['modelB']))
    if show_models.get('modelC', True):
        legend_elements.append(mpatches.Patch(facecolor=MODEL_META['modelC']['color'], edgecolor=node_edgecolor, label=resolved_leg_labels['modelC']))
    if show_models.get('modelD', True):
        legend_elements.append(mpatches.Patch(facecolor=MODEL_META['modelD']['color'], edgecolor=node_edgecolor, label=resolved_leg_labels['modelD']))
    if show_models.get('consensus', True):
        legend_elements.append(mpatches.Patch(facecolor=consensus_color, edgecolor=node_edgecolor, label=resolved_leg_labels['consensus']))
    if show_models.get('doi_nodes', True):
        legend_elements.append(mpatches.Patch(facecolor=doi_color, edgecolor=node_edgecolor, label=resolved_leg_labels['doi_nodes']))

    if show_legend and legend_elements:
        bbox_map = {
            'lower right': (1.02, -0.02),
            'upper right': (1.02, 1.02),
            'upper left': (-0.02, 1.02),
            'lower left': (-0.02, -0.02),
            'center right': (1.02, 0.5),
            'center left': (-0.02, 0.5),
            'best': None,
        }
        bbox = bbox_map.get(legend_position, None)
        legend_kw = {
            'loc': legend_position, 'fontsize': legend_fontsize,
            'framealpha': 0.95, 'title': legend_title, 'title_fontsize': legend_title_fontsize,
            'edgecolor': node_edgecolor, 'fancybox': True
        }
        if bbox is not None:
            legend_kw['bbox_to_anchor'] = bbox
        ax.legend(handles=legend_elements, **legend_kw)
    return fig

# ------------------------------------------------------------------
# SANKEY
# ------------------------------------------------------------------
def hex_to_rgba(hex_color, alpha=0.25):
    hex_color = hex_color.lstrip('#')
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f'rgba({r},{g},{b},{alpha})'

def draw_sankey(paper_materials, model_name, model_color,
                   title_text=None, font_size=12,
                   node_pad=18, node_thickness=22, node_line_width=0.6,
                   node_line_color='black',
                   link_alpha=0.25,
                   paper_color=None, material_color='#2C3E50',
                   margin_l=20, margin_r=20, margin_t=40, margin_b=20,
                   paper_bgcolor='white', plot_bgcolor='white'):
    if not HAS_PLOTLY:
        return None
    papers = list(paper_materials.keys())
    materials = sorted({m for mats in paper_materials.values() for m in mats})
    if not papers or not materials:
        return None
    _paper_color = paper_color if paper_color else model_color
    node_labels = [get_alias(p) for p in papers] + [get_mat_label(m) for m in materials]
    node_colors = [_paper_color] * len(papers) + [material_color] * len(materials)

    sources, targets, values, link_colors = [], [], [], []
    for i, doi in enumerate(papers):
        for mat, cnt in paper_materials[doi].items():
            sources.append(i)
            targets.append(len(papers) + materials.index(mat))
            values.append(cnt)
            link_colors.append(_paper_color)

    fig = go.Figure(data=[go.Sankey(
        node=dict(label=node_labels, color=node_colors, pad=node_pad, thickness=node_thickness,
                  line=dict(color=node_line_color, width=node_line_width)),
        link=dict(source=sources, target=targets, value=values,
                  color=[hex_to_rgba(c, link_alpha) for c in link_colors])
    )])
    _title = title_text if title_text else f"{model_name} — Paper → Material Flow"
    fig.update_layout(
        title_text=_title,
        font_size=font_size, paper_bgcolor=paper_bgcolor, plot_bgcolor=plot_bgcolor,
        margin=dict(l=margin_l, r=margin_r, t=margin_t, b=margin_b)
    )
    return fig

# ------------------------------------------------------------------
# HEATMAP
# ------------------------------------------------------------------
def draw_heatmap(all_models_data, cmap_name='YlOrRd', vmin=0, vmax=3,
                   font_size=10, label_font_size=10, rotation=55,
                   title_text='Model Agreement Heatmap: Document × Material',
                   xlabel='Material / Concept', ylabel='Document Alias',
                   title_size=16, axis_label_size=13, cell_label_size=9,
                   cbar_label='Model Agreement Count',
                   cbar_label_size=12, figsize_override=None):
    all_papers = sorted({d for data in all_models_data.values() for d in data})
    all_materials = sorted({m for data in all_models_data.values() for mats in data.values() for m in mats})
    if not all_papers or not all_materials:
        return None
    matrix = np.zeros((len(all_papers), len(all_materials)))
    for data in all_models_data.values():
        for doi, mats in data.items():
            i = all_papers.index(doi)
            for mat in mats:
                j = all_materials.index(mat)
                matrix[i, j] += 1

    if figsize_override is not None:
        width, height = figsize_override
    else:
        width = min(max(14, len(all_materials) * 0.5), 24)
        height = min(max(8, len(all_papers) * 0.4), 18)
    fig, ax = plt.subplots(figsize=(width, height))
    im = ax.imshow(matrix, cmap=cmap_name, aspect='auto', vmin=vmin, vmax=vmax)

    ax.set_xticks(np.arange(len(all_materials)))
    ax.set_xticklabels([get_mat_label(m) for m in all_materials], rotation=rotation,
                       ha='right', fontsize=label_font_size)
    ax.set_yticks(np.arange(len(all_papers)))
    ax.set_yticklabels([get_alias(d) for d in all_papers], fontsize=label_font_size)

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, fontsize=cbar_label_size, fontweight='bold')
    cbar.set_ticks([0, 1, 2, 3])
    cbar.set_ticklabels(['0', '1', '2', '3'])

    for i in range(len(all_papers)):
        for j in range(len(all_materials)):
            if matrix[i, j] > 0:
                ax.text(j, i, int(matrix[i, j]), ha="center", va="center",
                        color="white" if matrix[i, j] > 1.5 else "black",
                        fontweight='bold', fontsize=cell_label_size)

    ax.set_title(title_text, fontsize=title_size, fontweight='bold', pad=12)
    ax.set_xlabel(xlabel, fontsize=axis_label_size, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=axis_label_size, fontweight='bold')
    fig.tight_layout()
    return fig

# ------------------------------------------------------------------
# v2.4 CIRCOS — Enhanced Padding + Smart Label Rotation + Multi-Model Title
# ------------------------------------------------------------------
def draw_circos_clean(all_models_data, figsize=(14, 14), inner_r=1.0,
                      track_h=0.5, gap_deg=1.5, fs=9, show_labels=True,
                      max_bar_scale=1.0, cmap_name='viridis',
                      label_padding=0.40, label_buffer=0.15,
                      label_rotation_mode='auto',
                      show_legend=True, legend_position='upper right',
                      bar_alpha=0.92, bar_edge_width=0.4,
                      bar_edge_color='black', rim_edge_width=0.3,
                      rim_edge_color='black', rim_alpha=0.9,
                      label_color='#2c3e50', label_fontweight='bold',
                      show_title=True,
                      title_text='Falcon 10B, Mistral 7B, Qwen 14B, Qwen 7B — Circos Radial Histogram',
                      title_size=16, title_pad=20, title_color='#1a1a2e',
                      legend_title='Model Track', legend_title_fontsize=None):
    """
    v2.4 Circos with:
    - Enhanced label padding + buffer to prevent overlap
    - Smart rotation: text always readable (never upside down)
    - Better gap distribution
    - Auto colormap fallback
    - REMOVED: inner bar count numbers
    - UPDATED: Title includes all 4 LLMs and has a show/hide toggle.
    """
    figsize = (min(figsize[0], 24), min(figsize[1], 24))

    mat_model = defaultdict(lambda: defaultdict(int))
    for mk, data in all_models_data.items():
        for doi, mats in data.items():
            for mat, cnt in mats.items():
                mat_model[mat][mk] += cnt

    mats_sorted = sorted(mat_model.keys())
    n_mats = len(mats_sorted)
    if n_mats == 0:
        return None

    actual_cmap = cmap_name
    qual_cmaps = ['tab20', 'tab10', 'Set1', 'Set2', 'Set3', 'Paired', 'Dark2', 'Accent', 'Pastel1', 'Pastel2']
    if actual_cmap in qual_cmaps and n_mats > 20:
        actual_cmap = 'turbo'
    elif actual_cmap in qual_cmaps and n_mats > 10:
        actual_cmap = 'tab20'

    cmap = plt.get_cmap(actual_cmap, max(n_mats, 1))
    rim_colors = {mat: mcolors.to_hex(cmap(i)) for i, mat in enumerate(mats_sorted)}

    avail = 2 * np.pi - np.radians(gap_deg)
    step = avail / n_mats if n_mats > 0 else 0

    n_tracks = len(MODEL_META)
    outer_extent = inner_r + n_tracks * track_h + label_padding + label_buffer + 0.15

    fig = plt.figure(figsize=figsize, facecolor='white')
    ax = fig.add_subplot(111, polar=True)
    ax.set_facecolor('white')

    for i, mat in enumerate(mats_sorted):
        ma = i * step + step / 2
        max_cnt = max(mat_model[mat].values()) if mat_model[mat] else 1

        for ti, (mk, meta) in enumerate(MODEL_META.items()):
            cnt = mat_model[mat].get(mk, 0)
            if cnt == 0:
                continue
            bottom = inner_r + ti * track_h
            h = track_h * (0.15 + 0.85 * cnt / max(1, max_cnt)) * max_bar_scale
            ax.bar(ma, h, width=step * 0.85, bottom=bottom,
                   color=meta['color'], alpha=bar_alpha,
                   edgecolor=bar_edge_color, linewidth=bar_edge_width, zorder=3)

        # Outer rim indicator
        rim_bottom = inner_r + n_tracks * track_h + 0.04
        ax.bar(ma, 0.08, width=step * 0.88, bottom=rim_bottom,
               color=rim_colors[mat], alpha=rim_alpha,
               edgecolor=rim_edge_color, linewidth=rim_edge_width, zorder=5)

        # Improved label positioning with enhanced padding
        if show_labels:
            lbl = get_mat_label(mat)
            label_r = inner_r + n_tracks * track_h + label_padding

            rot_deg = np.degrees(ma)
            rot_deg_norm = rot_deg % 360

            # Smart rotation: always keep text readable
            if label_rotation_mode == 'auto':
                if 90 < rot_deg_norm < 270:
                    text_rot = rot_deg_norm - 180
                    ha = 'right' # Push text outward to the left
                    va = 'center'
                else:
                    text_rot = rot_deg_norm
                    ha = 'left' # Push text outward to the right
                    va = 'center'
            else:
                text_rot = 0
                ha = 'center'
                va = 'center'

            ax.text(ma, label_r, lbl,
                    ha=ha, va=va, fontsize=fs - 1,
                    fontweight=label_fontweight, color=label_color, zorder=6,
                    rotation=text_rot,
                    rotation_mode='anchor')

    ax.set_ylim(0, outer_extent)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines['polar'].set_visible(False)

    if show_title:
        ax.set_title(title_text, fontsize=title_size, fontweight='bold',
                     pad=title_pad, color=title_color)

    if show_legend:
        handles = [mpatches.Patch(facecolor=meta['color'], edgecolor=bar_edge_color, label=meta['short'])
                   for meta in MODEL_META.values()]
        bbox_map = {
            'upper right': (1.22, 1.08),
            'lower right': (1.22, -0.08),
            'upper left': (-0.22, 1.08),
            'lower left': (-0.22, -0.08),
            'center right': (1.22, 0.5),
            'center left': (-0.22, 0.5),
            'best': None,
        }
        bbox = bbox_map.get(legend_position, None)
        legend_kw = {
            'loc': legend_position, 'fontsize': fs,
            'framealpha': 0.95, 'title': legend_title,
            'title_fontsize': legend_title_fontsize if legend_title_fontsize else fs + 1,
            'edgecolor': bar_edge_color, 'fancybox': True
        }
        if bbox is not None:
            legend_kw['bbox_to_anchor'] = bbox
        ax.legend(handles=handles, **legend_kw)
    return fig

# ------------------------------------------------------------------
# UMAP FEATURE BUILDER (v2.5.2: .get guards for filtered-out model keys)
# ------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner="Building UMAP features...")
def build_umap_features_cached(all_models_data_json):
    import json
    all_models_data = json.loads(all_models_data_json)
    all_mats = sorted({m for data in all_models_data.values() for mats in data.values() for m in mats})
    cat_list = list(TAXONOMY.keys())
    features, labels, categories, presence_list, totals, doi_counts = [], [], [], [], [], []
    for mat in all_mats:
        vec = []
        total = 0
        presence = []
        for mk in MODEL_META.keys():
            cnt = sum(data.get(mat, 0) for data in all_models_data.get(mk, {}).values())
            vec.append(np.log1p(cnt))
            total += cnt
            presence.append(1 if cnt > 0 else 0)
        cat = get_category(mat)
        for c in cat_list:
            vec.append(1 if c == cat else 0)
        n_dois = len({doi for mk, data in all_models_data.items()
                      for doi, mats in data.items() if mat in mats})
        vec.append(np.log1p(n_dois))
        features.append(vec)
        labels.append(mat)
        categories.append(cat)
        presence_list.append(presence)
        totals.append(total)
        doi_counts.append(n_dois)
    return {
        'features': features,
        'labels': labels,
        'categories': categories,
        'presence': presence_list,
        'totals': totals,
        'doi_counts': doi_counts
    }

# ------------------------------------------------------------------
# v2.5.2: 3D EMBEDDING — UMAP with deterministic PCA fallback (never crashes)
# ------------------------------------------------------------------
def draw_umap_3d(all_models_data, n_neighbors=5, min_dist=0.3, metric='euclidean',
                  marker_size=None, marker_line_width=1.2, marker_line_color='black',
                  marker_sizemin=6, opacity=0.9,
                  title_text='3D UMAP Material Embedding',
                  title_font_size=18, title_font_family='serif',
                  xaxis_title='UMAP 1', yaxis_title='UMAP 2', zaxis_title='UMAP 3',
                  camera_eye_x=1.6, camera_eye_y=1.6, camera_eye_z=1.3,
                  paper_bgcolor='white', plot_bgcolor='white',
                  margin_l=0, margin_r=0, margin_t=50, margin_b=0):
    """Returns (fig, note). note is '' on pure UMAP success, an informational
    message when the PCA fallback was used, or an error string when fig is None."""
    if not HAS_SKLEARN:
        return None, "scikit-learn not installed. `pip install scikit-learn`."
    if not HAS_PLOTLY:
        return None, "Plotly not installed. `pip install plotly`."

    import json
    data_json = json.dumps(all_models_data)
    cached = build_umap_features_cached(data_json)
    features = np.array(cached['features'])
    labels = cached['labels']
    categories = cached['categories']
    presence = cached['presence']
    totals = cached['totals']
    doi_counts = cached['doi_counts']

    n_samples = len(labels)
    if n_samples < 3:
        return None, "Need ≥3 materials for a 3D embedding."
    nn = min(n_neighbors, n_samples - 1)

    fallback_note = ""
    emb = None
    if HAS_UMAP and nn >= 2:
        emb_list = compute_umap_embedding_cached(tuple(map(tuple, features)), nn, min_dist, metric)
        if emb_list is not None:
            emb = np.array(emb_list)

    if emb is None:
        try:
            emb = compute_pca_fallback_3d(features)
            fallback_note = ("UMAP unavailable or failed — deterministic 3D PCA fallback shown. " + UMAP_PROBLEM).strip()
            title_text = title_text + " (PCA fallback)"
            xaxis_title, yaxis_title, zaxis_title = 'PC 1', 'PC 2', 'PC 3'
        except Exception as e:
            return None, f"UMAP and PCA fallback both failed: {e}"

    df = pd.DataFrame({
        'UMAP1': emb[:, 0], 'UMAP2': emb[:, 1], 'UMAP3': emb[:, 2],
        'Material': [get_mat_label(m) for m in labels],
        'RawMaterial': labels,
        'Category': categories, 'TotalCount': totals,
        'DOIs': doi_counts,
        'InA': [p[0] for p in presence], 'InB': [p[1] for p in presence],
        'InC': [p[2] for p in presence], 'InD': [p[3] for p in presence],
    })
    color_map = {cat: CATEGORY_COLORS.get(cat, '#cccccc') for cat in set(categories)}
    scatter_kwargs = dict(
        color='Category', size='TotalCount',
        hover_data=['RawMaterial', 'TotalCount', 'DOIs', 'InA', 'InB', 'InC', 'InD'],
        color_discrete_map=color_map,
        title=title_text,
        opacity=opacity,
    )
    if marker_size is not None:
        scatter_kwargs['size'] = None
        scatter_kwargs['marker'] = dict(size=marker_size)
    fig = px.scatter_3d(df, x='UMAP1', y='UMAP2', z='UMAP3', **scatter_kwargs)
    fig.update_traces(marker=dict(line=dict(width=marker_line_width, color=marker_line_color),
                                 sizemin=marker_sizemin))
    fig.update_layout(
        scene=dict(
            xaxis_title=xaxis_title, yaxis_title=yaxis_title, zaxis_title=zaxis_title,
            camera=dict(eye=dict(x=camera_eye_x, y=camera_eye_y, z=camera_eye_z)),
            aspectmode='cube'
        ),
        paper_bgcolor=paper_bgcolor, plot_bgcolor=plot_bgcolor,
        margin=dict(l=margin_l, r=margin_r, t=margin_t, b=margin_b),
        title=dict(font=dict(size=title_font_size, family=title_font_family))
    )
    return fig, fallback_note

# ------------------------------------------------------------------
# ANIMATION DATA BUILDERS
# ------------------------------------------------------------------
def build_animation_data(all_models_data):
    rows = []
    mat_totals = defaultdict(int)
    for mk, meta in MODEL_META.items():
        data = all_models_data.get(mk, {})
        for doi, mats in data.items():
            for mat, cnt in mats.items():
                mat_totals[mat] += cnt

    top_mats = sorted(mat_totals.keys(), key=lambda x: mat_totals[x], reverse=True)[:50]

    for mk, meta in MODEL_META.items():
        data = all_models_data.get(mk, {})
        mat_counts = defaultdict(int)
        mat_cats = {}
        for doi, mats in data.items():
            for mat, cnt in mats.items():
                if mat in top_mats:
                    mat_counts[mat] += cnt
                    mat_cats[mat] = get_category(mat)
        for mat, cnt in mat_counts.items():
            rows.append({
                'Frame': meta['short'],
                'Model': meta['name'],
                'Material': get_mat_label(mat),
                'Count': cnt,
                'Category': mat_cats[mat],
                'LogCount': np.log1p(cnt)
            })
    return pd.DataFrame(rows)

def build_consensus_animation_data(all_models_data):
    all_mats = sorted({m for data in all_models_data.values() for mats in data.values() for m in mats})

    mat_totals = defaultdict(int)
    for mk, data in all_models_data.items():
        for doi, mats in data.items():
            for mat, cnt in mats.items():
                mat_totals[mat] += cnt
    top_mats = sorted(mat_totals.keys(), key=lambda x: mat_totals[x], reverse=True)[:50]
    all_mats = [m for m in all_mats if m in top_mats]

    mat_agreement = {}
    mat_maxcnt = {}
    for mat in all_mats:
        models_found = []
        max_cnt = 0
        for mk in MODEL_META.keys():
            cnt = sum(data.get(mat, 0) for data in all_models_data.get(mk, {}).values())
            if cnt > 0:
                models_found.append(mk)
            max_cnt = max(max_cnt, cnt)
        mat_agreement[mat] = len(models_found)
        mat_maxcnt[mat] = max_cnt

    rows = []
    for level in [1, 2, 3, 4]:
        for mat, ag in mat_agreement.items():
            if ag >= level:
                rows.append({
                    'Frame': f'≥{level} Model{"s" if level > 1 else ""}',
                    'Material': get_mat_label(mat),
                    'Category': get_category(mat),
                    'MaxCount': mat_maxcnt[mat],
                    'Agreement': ag
                })
    return pd.DataFrame(rows)

# ------------------------------------------------------------------
# LOAD & INITIALIZE
# ------------------------------------------------------------------
raw_data = load_data_from_disk_or_default()
all_dois = sorted({d for data in raw_data.values() for d in data})
all_materials = sorted({m for data in raw_data.values() for mats in data.values() for m in mats})
init_aliases(all_dois, all_materials)

if 'validation_cache' not in st.session_state:
    st.session_state.validation_cache = {}

# ------------------------------------------------------------------
# PUBLICATION-QUALITY PRESETS & FONT HELPERS (per-tab customization)
# ------------------------------------------------------------------
# Each preset is a dict mapping widget-key -> value, scoped per tab.
# `apply_preset(tab, preset_name)` writes them into st.session_state and
# triggers a rerun so every widget picks up its new value.
# v2.5.2 NOTE: every widget whose key appears here is created WITHOUT an
# explicit default value/index — the seeded session state is the single
# source of truth (eliminates the "default value + Session State API" warning).
PRESETS = {
    # ---- DEFAULT (matches original sidebar slider defaults) ----
    'default': {
        # Global typography
        'g_font_family': 'Serif (Times New Roman)',
        'g_dpi_default': 300,
        'g_format_default': 'PNG',
        'g_axes_linewidth': 1.2,

        # Chord
        'chord_w': 16, 'chord_h': 16, 'chord_dpi': 300, 'chord_fmt': 'PNG',
        'chord_fs': 10, 'chord_title_size': 18, 'chord_title_pad': 20,
        'chord_title_text': 'Unified Cross-Model Extraction Chord',
        'chord_r': 1.0, 'chord_nw': 0.08, 'chord_ra': 0.55,
        'chord_minrw': 0.8, 'chord_maxrw': 6.0, 'chord_ct': 0.35,
        'chord_gap': 0.015, 'chord_lo': 0.20,
        'chord_label_mode': 'radial',
        'chord_cmap': 'turbo', 'chord_dc': '#34495E',
        'chord_consensus_color': '#8E44AD',
        'chord_node_edgecolor': 'black', 'chord_node_edgewidth': 0.8,
        'chord_wedge_alpha': 0.9, 'chord_label_color': '#1a1a2e',
        'chord_show_a': True, 'chord_show_b': True,
        'chord_show_c': True, 'chord_show_d': True,
        'chord_show_cons': True, 'chord_show_doi': True,
        'chord_show_leg': True, 'chord_leg_pos': 'lower right',
        'chord_legend_fs': 10,

        # v2.5.0: EDITABLE CHORD LEGEND TEXTS (defaults mirror MODEL_META)
        'chord_leg_title': 'Legend',
        'chord_leg_title_fs': 11,
        'chord_leg_label_a': MODEL_META['modelA']['name'],
        'chord_leg_label_b': MODEL_META['modelB']['name'],
        'chord_leg_label_c': MODEL_META['modelC']['name'],
        'chord_leg_label_d': MODEL_META['modelD']['name'],
        'chord_leg_label_cons': 'Consensus (≥2 models)',
        'chord_leg_label_doi': 'Document (DOI)',

        # Sankey
        'sankey_fs': 12, 'sankey_title': '',
        'sankey_node_pad': 18, 'sankey_node_thick': 22, 'sankey_node_line': 0.6,
        'sankey_link_alpha': 0.25,
        'sankey_src_color': '#F39C12', 'sankey_tgt_color': '#2C3E50',

        # Network
        'net_height': 720, 'net_gravity': -9000, 'net_central_grav': 0.35,
        'net_spring_len': 140, 'net_spring_str': 0.04, 'net_damping': 0.09,
        'net_stab_iters': 200,
        'net_paper_size': 18, 'net_paper_fs': 14,
        'net_mat_size': 14, 'net_mat_fs': 12,
        'net_edge_cap': 4, 'net_show_legend': True,

        # Heatmap
        'heat_w': 14, 'heat_h': 8, 'heat_dpi': 300, 'heat_fmt': 'PNG',
        'heat_fs': 10, 'heat_label_fs': 10, 'heat_cell_fs': 9,
        'heat_title_size': 16, 'heat_axis_label_size': 13,
        'heat_rotation': 55, 'heat_vmin': 0, 'heat_vmax': 3,
        'heat_cmap': 'YlOrRd',
        'heat_title': 'Model Agreement Heatmap: Document × Material',
        'heat_xlabel': 'Material / Concept', 'heat_ylabel': 'Document Alias',
        'heat_cbar_label': 'Model Agreement Count',

        # Circos
        'circ_w': 14, 'circ_h': 14, 'circ_dpi': 300, 'circ_fmt': 'PNG',
        'circ_fs': 9, 'circ_title_size': 16,
        'circ_inner_r': 1.0, 'circ_track_h': 0.5, 'circ_gap_deg': 1.5,
        'circ_max_scale': 1.0, 'circ_show_labels': True,
        'circ_label_pad': 0.40, 'circ_label_buf': 0.15,
        'circ_rot_mode': 'auto', 'circ_cmap': 'viridis',
        'circ_bar_alpha': 0.92, 'circ_bar_edge_w': 0.4,
        'circ_show_legend': True, 'circ_leg_pos': 'upper right',
        'circ_show_title': True,
        'circ_title_text': 'Falcon 10B, Mistral 7B, Qwen 14B, Qwen 7B — Circos Radial Histogram',

        # UMAP
        'umap_nn': 5, 'umap_md': 0.3, 'umap_met': 'euclidean',
        'umap_marker_line_w': 1.2, 'umap_marker_sizemin': 6, 'umap_opacity': 0.9,
        'umap_title_size': 18, 'umap_cam_x': 1.6, 'umap_cam_y': 1.6, 'umap_cam_z': 1.3,

        # Animation
        'anim_type': 'Model Sweep', 'anim_speed': 1000,
        'anim_height': 650, 'anim_marker_line_w': 1,
    },

    # ---- PUBLICATION (Nature/Science single-column style) ----
    'pub': {
        'g_font_family': 'Serif (Times New Roman)',
        'g_dpi_default': 600,
        'g_format_default': 'PDF',
        'g_axes_linewidth': 0.8,

        'chord_w': 7.0, 'chord_h': 7.0, 'chord_dpi': 600, 'chord_fmt': 'PDF',
        'chord_fs': 7, 'chord_title_size': 11, 'chord_title_pad': 12,
        'chord_r': 1.0, 'chord_nw': 0.06, 'chord_ra': 0.50,
        'chord_minrw': 0.5, 'chord_maxrw': 4.0, 'chord_ct': 0.35,
        'chord_gap': 0.012, 'chord_lo': 0.18,
        'chord_cmap': 'tab10', 'chord_dc': '#34495E',
        'chord_consensus_color': '#8E44AD',
        'chord_node_edgewidth': 0.5, 'chord_wedge_alpha': 0.95,
        'chord_show_leg': True, 'chord_leg_pos': 'lower right',
        'chord_legend_fs': 7,

        'sankey_fs': 9, 'sankey_node_pad': 12, 'sankey_node_thick': 16,
        'sankey_node_line': 0.4, 'sankey_link_alpha': 0.18,

        'net_paper_fs': 9, 'net_mat_fs': 8, 'net_paper_size': 12, 'net_mat_size': 10,

        'heat_w': 7.2, 'heat_h': 3.5, 'heat_dpi': 600, 'heat_fmt': 'PDF',
        'heat_fs': 7, 'heat_label_fs': 7, 'heat_cell_fs': 6,
        'heat_title_size': 10, 'heat_axis_label_size': 8,
        'heat_rotation': 45,

        'circ_w': 6.0, 'circ_h': 6.0, 'circ_dpi': 600, 'circ_fmt': 'PDF',
        'circ_fs': 7, 'circ_title_size': 10,
        'circ_inner_r': 1.0, 'circ_track_h': 0.4, 'circ_label_pad': 0.35,
        'circ_label_buf': 0.10, 'circ_bar_edge_w': 0.25,
        'circ_show_leg': True, 'circ_leg_pos': 'upper right',
        'circ_show_title': True,
        'circ_title_text': 'Falcon 10B, Mistral 7B, Qwen 14B, Qwen 7B — Circos Radial Histogram',

        'umap_marker_line_w': 0.6, 'umap_marker_sizemin': 4, 'umap_opacity': 0.85,
        'umap_title_size': 11,

        'anim_height': 450, 'anim_marker_line_w': 0.5, 'anim_speed': 1500,
    },

    # ---- PRESENTATION (large fonts, bold colors, low DPI) ----
    'pres': {
        'g_font_family': 'Sans-serif (Helvetica)',
        'g_dpi_default': 150,
        'g_format_default': 'PNG',
        'g_axes_linewidth': 1.6,

        'chord_w': 18, 'chord_h': 18, 'chord_dpi': 150, 'chord_fmt': 'PNG',
        'chord_fs': 14, 'chord_title_size': 24, 'chord_title_pad': 24,
        'chord_r': 1.0, 'chord_nw': 0.10, 'chord_ra': 0.65,
        'chord_minrw': 1.2, 'chord_maxrw': 9.0, 'chord_ct': 0.40,
        'chord_gap': 0.02, 'chord_lo': 0.25,
        'chord_cmap': 'plasma',
        'chord_node_edgewidth': 1.0, 'chord_wedge_alpha': 0.95,
        'chord_legend_fs': 13,

        'sankey_fs': 16, 'sankey_node_pad': 24, 'sankey_node_thick': 28,
        'sankey_node_line': 1.0, 'sankey_link_alpha': 0.35,

        'net_paper_fs': 18, 'net_mat_fs': 16, 'net_paper_size': 24, 'net_mat_size': 18,
        'net_height': 900,

        'heat_w': 18, 'heat_h': 10, 'heat_dpi': 150, 'heat_fmt': 'PNG',
        'heat_fs': 14, 'heat_label_fs': 12, 'heat_cell_fs': 11,
        'heat_title_size': 20, 'heat_axis_label_size': 16,

        'circ_w': 16, 'circ_h': 16, 'circ_dpi': 150, 'circ_fmt': 'PNG',
        'circ_fs': 13, 'circ_title_size': 22,
        'circ_track_h': 0.7, 'circ_label_pad': 0.50, 'circ_label_buf': 0.18,
        'circ_bar_edge_w': 0.5,
        'circ_show_title': True,
        'circ_title_text': 'Falcon 10B, Mistral 7B, Qwen 14B, Qwen 7B — Circos Radial Histogram',

        'umap_marker_line_w': 1.5, 'umap_marker_sizemin': 8, 'umap_opacity': 0.95,
        'umap_title_size': 22,

        'anim_height': 800, 'anim_marker_line_w': 1.5, 'anim_speed': 700,
    },

    # ---- COMPACT (dense layout for inline / supplementary) ----
    'compact': {
        'g_font_family': 'Sans-serif (Helvetica)',
        'g_dpi_default': 300,
        'g_format_default': 'PNG',
        'g_axes_linewidth': 0.6,

        'chord_w': 6, 'chord_h': 6, 'chord_dpi': 300, 'chord_fmt': 'PNG',
        'chord_fs': 6, 'chord_title_size': 10, 'chord_title_pad': 8,
        'chord_r': 1.0, 'chord_nw': 0.05, 'chord_ra': 0.40,
        'chord_minrw': 0.3, 'chord_maxrw': 3.0, 'chord_ct': 0.30,
        'chord_gap': 0.010, 'chord_lo': 0.15,
        'chord_cmap': 'tab10',
        'chord_show_leg': False, 'chord_legend_fs': 6,

        'sankey_fs': 8, 'sankey_node_pad': 10, 'sankey_node_thick': 14,
        'sankey_node_line': 0.3, 'sankey_link_alpha': 0.15,

        'net_paper_fs': 9, 'net_mat_fs': 8, 'net_paper_size': 12, 'net_mat_size': 10,
        'net_height': 480,

        'heat_w': 6, 'heat_h': 3, 'heat_dpi': 300, 'heat_fmt': 'PNG',
        'heat_fs': 7, 'heat_label_fs': 6, 'heat_cell_fs': 6,
        'heat_title_size': 10, 'heat_axis_label_size': 8, 'heat_rotation': 45,

        'circ_w': 5, 'circ_h': 5, 'circ_dpi': 300, 'circ_fmt': 'PNG',
        'circ_fs': 6, 'circ_title_size': 9,
        'circ_track_h': 0.35, 'circ_label_pad': 0.30, 'circ_label_buf': 0.08,
        'circ_bar_edge_w': 0.2, 'circ_show_leg': False,
        'circ_show_title': True,
        'circ_title_text': 'Falcon 10B, Mistral 7B, Qwen 14B, Qwen 7B — Circos Radial Histogram',

        'umap_marker_line_w': 0.4, 'umap_marker_sizemin': 3, 'umap_opacity': 0.85,
        'umap_title_size': 10,

        'anim_height': 400, 'anim_marker_line_w': 0.4, 'anim_speed': 600,
    },

    # ---- COLORBLIND-SAFE (Viridis family + high contrast) ----
    # Overlays colors / edges only; preserves current geometry.
    'cb': {
        'chord_cmap': 'cividis',
        'circ_cmap': 'cividis',
        'heat_cmap': 'cividis',
        'chord_dc': '#000000',
        'chord_consensus_color': '#D55E00',
        'sankey_src_color': '#0072B2',
        'sankey_tgt_color': '#D55E00',
        'chord_node_edgewidth': 1.0,
        'circ_bar_edge_w': 0.6,
        'umap_marker_line_w': 1.0,
    },
}

# Per-tab canonical key lists (used to gate which keys a preset touches
# when its button is clicked inside one specific tab).
# NOTE (v2.5.0): the chord_leg_* editable-legend keys start with 'chord_',
# so they are automatically included in the chord tab's preset scope.
TAB_PRESET_KEYS = {
    'global': ['g_font_family', 'g_dpi_default', 'g_format_default', 'g_axes_linewidth'],
    'chord':   [k for k in PRESETS['default'] if k.startswith('chord_')],
    'sankey':  [k for k in PRESETS['default'] if k.startswith('sankey_')],
    'network': [k for k in PRESETS['default'] if k.startswith('net_')],
    'heatmap': [k for k in PRESETS['default'] if k.startswith('heat_')],
    'circos':  [k for k in PRESETS['default'] if k.startswith('circ_')],
    'umap':    [k for k in PRESETS['default'] if k.startswith('umap_')],
    'anim':    [k for k in PRESETS['default'] if k.startswith('anim_')],
}


def apply_preset(tab, preset_name):
    """Write preset values into st.session_state for every key the given tab owns.

    For preset_name == 'cb' (colorblind-safe), only the color/edge keys are
    overlaid; geometry is preserved.
    """
    preset = PRESETS.get(preset_name)
    if preset is None:
        return
    keys = TAB_PRESET_KEYS.get(tab, [])
    for k in keys:
        if k in preset:
            st.session_state[k] = preset[k]
    if preset_name == 'cb':
        # Overlay color/edge keys across all tabs
        for k, v in preset.items():
            if k.startswith(('chord_', 'sankey_', 'net_', 'heat_',
                              'circ_', 'umap_', 'anim_')):
                st.session_state[k] = v
    st.rerun()


def apply_font_family(font_family_label):
    """Update matplotlib rcParams live based on the user's font family choice."""
    label = font_family_label or ''
    if 'Times' in label or 'Serif' in label:
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif',
                                      'Computer Modern Roman', 'Noto Serif SC']
    elif 'Arial' in label:
        plt.rcParams['font.family'] = 'sans-serif'
        plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans',
                                           'Noto Sans SC']
    elif 'Helvetica' in label:
        plt.rcParams['font.family'] = 'sans-serif'
        plt.rcParams['font.sans-serif'] = ['Helvetica', 'Arial', 'DejaVu Sans',
                                           'Noto Sans SC']
    elif 'Monospace' in label:
        plt.rcParams['font.family'] = 'monospace'
        plt.rcParams['font.monospace'] = ['Courier New', 'DejaVu Sans Mono',
                                          'Noto Sans Mono CJK SC']
    else:
        plt.rcParams['font.family'] = 'sans-serif'
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Noto Sans SC']


def preset_row(tab_key, key_prefix):
    """Render a row of 5 preset buttons inside a customization expander."""
    st.markdown("**Quick presets:**")
    pc = st.columns(5)
    labels = [('Default', 'default'), ('Publication', 'pub'),
              ('Presentation', 'pres'), ('Compact', 'compact'),
              ('CB-Safe', 'cb')]
    for i, (lbl, pname) in enumerate(labels):
        if pc[i].button(lbl, key=f"{key_prefix}_preset_{pname}",
                        width='stretch'):
            apply_preset(tab_key, pname)
    st.markdown("---")


# ------------------------------------------------------------------
# v2.5.0: EDITABLE CHORD LEGEND — key registry + callback-safe quick actions
# ------------------------------------------------------------------
# These run as st.button(on_click=...) callbacks, i.e. BEFORE the next script
# run, so writing to widget-bound session keys here never triggers the
# "cannot be modified after the widget ... is instantiated" exception.
CHORD_LEGEND_TEXT_KEYS = [
    'chord_leg_title', 'chord_leg_title_fs',
    'chord_leg_label_a', 'chord_leg_label_b',
    'chord_leg_label_c', 'chord_leg_label_d',
    'chord_leg_label_cons', 'chord_leg_label_doi',
]

def reset_chord_legend_text():
    """Restore every chord legend text/title/size to the default preset values."""
    for k in CHORD_LEGEND_TEXT_KEYS:
        st.session_state[k] = PRESETS['default'][k]

def chord_legend_short_names():
    """One-click compact legend: short model names + terse consensus/DOI labels."""
    st.session_state['chord_leg_label_a'] = MODEL_META['modelA']['short']
    st.session_state['chord_leg_label_b'] = MODEL_META['modelB']['short']
    st.session_state['chord_leg_label_c'] = MODEL_META['modelC']['short']
    st.session_state['chord_leg_label_d'] = MODEL_META['modelD']['short']
    st.session_state['chord_leg_label_cons'] = 'Consensus (≥2)'
    st.session_state['chord_leg_label_doi'] = 'DOI'


# ------------------------------------------------------------------
# v2.5.1: CROSS-TAB NAVIGATION — Chord ⇄ DOI Legend Panel (Legend tab)
# ------------------------------------------------------------------
# Streamlit's st.tabs has no Python API to activate a tab. Pattern used here:
#   1. Bottom button (on_click callback) sets st.session_state['tab_jump_target']
#      and force-enables the destination tab's sidebar toggle (safe: callbacks
#      run BEFORE widgets are instantiated on the rerun).
#   2. AFTER st.tabs(...) has rendered all tab containers, a 1-px iframe
#      (v2.5.2: height=0 is illegal on Streamlit >= 1.69) injects JS into the
#      same-origin parent document, finds the tab button whose text contains
#      the target label, and .click()s it (with retries).
#   3. The flag is consumed (popped) so the injection fires exactly once.
# Fallback: an inline "DOI Legend Quick View" expander at the bottom of the
# Chord tab works even on deployments that sandbox component iframes.
TAB_JUMP_TARGETS = {'legend': 'Legend', 'chord': 'Unified Chord'}

def build_tab_jump_html(target_label: str) -> str:
    """Return a <script> payload that activates the st.tabs tab whose label
    contains `target_label`. Retries every 100 ms for up to 6 s to tolerate
    React render latency; silently no-ops if the parent doc is unreachable."""
    payload = json.dumps(target_label)
    js = r"""
<script>
(function () {
    var TARGET = __TARGET__;
    var MAX_TRIES = 60;
    var INTERVAL_MS = 100;
    var tries = 0;
    function parentDoc() {
        try { if (window.parent && window.parent.document) { return window.parent.document; } } catch (e) {}
        try { if (window.top && window.top.document) { return window.top.document; } } catch (e) {}
        return document;
    }
    function attempt() {
        tries += 1;
        var doc = parentDoc();
        var tabs = doc.querySelectorAll('button[role="tab"], [data-baseweb="tab"]');
        for (var i = 0; i < tabs.length; i++) {
            var txt = (tabs[i].textContent || '').replace(/\s+/g, ' ').trim();
            if (txt.indexOf(TARGET) !== -1) {
                tabs[i].click();
                try { tabs[i].scrollIntoView({ behavior: 'smooth', block: 'center' }); } catch (e) {}
                clearInterval(timer);
                return;
            }
        }
        if (tries >= MAX_TRIES) { clearInterval(timer); }
    }
    var timer = setInterval(attempt, INTERVAL_MS);
    attempt();
})();
</script>
"""
    return js.replace('__TARGET__', payload)

def jump_to_legend_tab():
    """on_click: request activation of the 📋 Legend tab; auto-enable its panel."""
    st.session_state['tab_jump_target'] = TAB_JUMP_TARGETS['legend']
    st.session_state['show_legend_panel_toggle'] = True

def jump_to_chord_tab():
    """on_click: request activation of the 🔵 Unified Chord tab; auto-enable it."""
    st.session_state['tab_jump_target'] = TAB_JUMP_TARGETS['chord']
    st.session_state['show_chord_toggle'] = True


# Seed session_state with default-preset values on first run so widgets
# have well-defined starting points even before the user opens an expander.
# v2.5.2: this is the ONLY source of initial values for seeded widget keys —
# the widgets themselves pass no explicit default (no Session-State warning).
if not st.session_state.get('_presets_seeded', False):
    for k, v in PRESETS['default'].items():
        if k not in st.session_state:
            st.session_state[k] = v
    st.session_state['_presets_seeded'] = True


# ------------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 📁 Data Source")
    upload_mode = st.radio("Input mode", ["Auto-detect / Embedded defaults", "Manual upload"], index=0)
    if upload_mode == "Manual upload":
        fA = st.file_uploader("Model A CSV (Falcon 10B)", type="csv", key="fa")
        fB = st.file_uploader("Model B CSV (Mistral 7B)", type="csv", key="fb")
        fC = st.file_uploader("Model C CSV (Qwen 14B)", type="csv", key="fc")
        fD = st.file_uploader("Model D CSV (Qwen 7B)", type="csv", key="fd")
        if fA:
            raw_data['modelA'] = parse_alloys_csv_cached(fA.getvalue().decode('utf-8'), 'modelA')
            st.cache_data.clear()
        if fB:
            raw_data['modelB'] = parse_alloys_csv_cached(fB.getvalue().decode('utf-8'), 'modelB')
            st.cache_data.clear()
        if fC:
            raw_data['modelC'] = parse_alloys_csv_cached(fC.getvalue().decode('utf-8'), 'modelC')
            st.cache_data.clear()
        if fD:
            raw_data['modelD'] = parse_alloys_csv_cached(fD.getvalue().decode('utf-8'), 'modelD')
            st.cache_data.clear()
        all_dois = sorted({d for data in raw_data.values() for d in data})
        all_materials = sorted({m for data in raw_data.values() for mats in data.values() for m in mats})
        init_aliases(all_dois, all_materials)

    st.markdown("---")
    st.markdown("## 🧬 Material Validator")
    st.markdown("<small>Regex + Periodic-Table hybrid. Toggle to filter non-materials.</small>", unsafe_allow_html=True)
    enable_validator = st.checkbox("Enable validation", value=True, key="en_val")
    materials_only = st.checkbox("Show ONLY validated materials", value=False, key="mat_only")
    st.markdown("<small>When enabled, non-material nodes/edges are erased, dynamically altering diagram morphology.</small>", unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("## 🏷️ Alias Editors")

    with st.expander("✏️ DOI Aliases", expanded=False):
        alias_search = st.text_input("Filter DOIs", "", key="alias_filter")
        filtered_dois = [d for d in all_dois if not alias_search or alias_search.lower() in d.lower()]
        if filtered_dois:
            doi_df = pd.DataFrame({
                "DOI": filtered_dois,
                "Alias": [st.session_state.doi_aliases.get(d, f"[{chr(65 + all_dois.index(d))}]" if all_dois.index(d) < 26 else f"[{all_dois.index(d) + 1}]") for d in filtered_dois]
            })
            edited_doi_df = st.data_editor(doi_df, hide_index=True, width='stretch', key="doi_editor")
            if st.button("💾 Save DOI Alias Changes", key="save_doi_aliases", type="primary"):
                for _, row in edited_doi_df.iterrows():
                    st.session_state.doi_aliases[row["DOI"]] = row["Alias"]
                st.success("✅ DOI Alias changes saved!")
                st.rerun()

    with st.expander("✏️ Material Labels", expanded=False):
        mat_search = st.text_input("Filter materials", "", key="mat_filter")
        filtered_mats = [m for m in all_materials if not mat_search or mat_search.lower() in m.lower()]
        if filtered_mats:
            mat_df = pd.DataFrame({
                "Raw Material": filtered_mats,
                "Display Label": [st.session_state.material_aliases.get(m, prettify_material(m)) for m in filtered_mats]
            })
            edited_mat_df = st.data_editor(mat_df, hide_index=True, width='stretch', key="mat_editor")
            if st.button("💾 Save Material Label Changes", key="save_mat_aliases", type="primary"):
                for _, row in edited_mat_df.iterrows():
                    st.session_state.material_aliases[row["Raw Material"]] = row["Display Label"]
                st.success("✅ Material Label changes saved!")
                st.rerun()

    st.markdown("---")
    st.markdown("## ⚙️ Diagram Toggles")
    # v2.5.1: chord & legend-panel toggles are KEYED so the cross-tab
    # navigation callbacks can force-enable the destination tab safely.
    show_chord = st.checkbox("Unified Chord", value=True, key='show_chord_toggle')
    show_sankey = st.checkbox("Sankey Flow", value=True)
    show_network = st.checkbox("Network Graph", value=HAS_PYVIS)
    show_heatmap = st.checkbox("Agreement Heatmap", value=True)
    show_circos = st.checkbox("Circos Radial", value=True)
    # v2.5.2: available with UMAP OR with the PCA fallback (scikit-learn only).
    show_umap = st.checkbox("3D UMAP", value=(HAS_UMAP or HAS_SKLEARN),
                            help="Uses UMAP when 'umap-learn' is healthy; otherwise a deterministic 3D PCA fallback.")
    show_animation = st.checkbox("Animated Transitions", value=HAS_PLOTLY)
    show_validation = st.checkbox("Validation Table", value=True)
    show_legend_panel = st.checkbox("DOI Legend Panel", value=True, key='show_legend_panel_toggle')

    st.markdown("---")
    st.markdown("## 🎨 Global Typography")
    st.markdown("<small>Applies to every figure. Per-tab customization panels live at the top of each tab.</small>", unsafe_allow_html=True)
    # v2.5.2: seeded keys → NO explicit default/index (values from session state).
    g_font_family = st.selectbox(
        "Font family",
        ['Serif (Times New Roman)', 'Sans-serif (Helvetica)',
         'Sans-serif (Arial)', 'Monospace'],
        key='g_font_family',
        help="Sets matplotlib rcParams font.family live."
    )
    apply_font_family(g_font_family)

    g_axes_linewidth = st.slider(
        "Axes / spine linewidth", 0.3, 3.0, step=0.1, key='g_axes_linewidth',
        help="Affects every figure's axis linewidth."
    )
    plt.rcParams['axes.linewidth'] = g_axes_linewidth

    g_dpi_default = st.slider(
        "Default raster DPI", 100, 600, step=50, key='g_dpi_default',
        help="Used by per-tab panels as the starting DPI for PNG exports."
    )
    g_format_default = st.selectbox(
        "Default export format", ['PNG', 'PDF', 'SVG'], key='g_format_default',
        help="PNG = raster (uses DPI), PDF/SVG = vector (DPI ignored, ideal for publication)."
    )

    st.markdown("**Apply preset to ALL tabs:**")
    gp = st.columns(5)
    for i, (lbl, pname) in enumerate([('Default', 'default'), ('Pub', 'pub'),
                                       ('Pres', 'pres'), ('Compact', 'compact'),
                                       ('CB', 'cb')]):
        if gp[i].button(lbl, key=f"global_preset_{pname}",
                        width='stretch', help=f"Apply '{lbl}' preset to every tab."):
            _preset = PRESETS.get(pname)
            if _preset is not None:
                for _k, _v in _preset.items():
                    st.session_state[_k] = _v
            st.rerun()

    st.markdown("---")
    with st.expander("🩺 System Diagnostics", expanded=False):
        process = psutil.Process(os.getpid())
        mem_mb = process.memory_info().rss / 1024 / 1024
        mem_warn = mem_mb > 1500

        st.markdown(f"""
        <div style="font-family:monospace; font-size:0.85rem;">
            <span class="diag-metric">🧠 Memory: <span class="{'diag-warn' if mem_warn else 'diag-ok'}">{mem_mb:.1f} MB</span></span>
            <span class="diag-metric">🔑 Session Keys: {len(st.session_state)}</span>
            <span class="diag-metric">💾 Cache: Auto-managed (TTL + max_entries)</span>
            <span class="diag-metric">🧭 UMAP: <span class="{'diag-ok' if HAS_UMAP else 'diag-warn'}">{'OK' if HAS_UMAP else 'PCA fallback'}</span></span>
        </div>
        """, unsafe_allow_html=True)

        if not HAS_UMAP and UMAP_PROBLEM:
            st.warning(UMAP_PROBLEM)

        if mem_warn:
            st.warning("⚠️ Memory usage high! Consider clearing cache or reducing dataset size.")

        if st.button("🗑️ Force GC + Clear Caches", key="diag_clear"):
            plt.close('all')
            gc.collect()
            st.cache_data.clear()
            st.cache_resource.clear()
            st.success("Caches cleared! Rerunning...")
            st.rerun()

# ------------------------------------------------------------------
# FILTER DATA
# ------------------------------------------------------------------
import json
raw_data_plain = {k: dict(v) for k, v in raw_data.items()}
display_data = filter_data_by_validation_cached(
    tuple((k, tuple(sorted(v.items()))) for k, v in raw_data_plain.items()),
    materials_only,
    enable_validator
)

# ------------------------------------------------------------------
# MAIN HEADER
# ------------------------------------------------------------------
st.markdown('<div class="main-header">AlloyExtraction Nexus v2.5.2</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Memory-Hardened • 50+ Colormaps • Editable Chord Legend • Cross-Tab Navigation • UMAP/PCA Resilience</div>', unsafe_allow_html=True)

# Context-limit banner for Model A
st.markdown("""
<div style="background: linear-gradient(135deg, #fef9e7 0%, #fdebd0 100%); border: 2px solid #f39c12; border-left: 5px solid #f39c12; padding: 1.2rem; border-radius: 8px; margin-bottom: 1.5rem; box-shadow: 0 2px 8px rgba(243,156,18,0.15);">
    <strong>⚠️ Context Limit Distinction — Model A (Falcon 10B)</strong><br>
    Model A was evaluated with a <strong>10,000-character</strong> input limit, while Models B, C, and D used <strong>50,000 characters</strong>.
    This five-fold difference in available context affects extraction completeness — shorter contexts favor precision over recall.
    Model A's lower counts should be interpreted in light of this constraint.
</div>
""", unsafe_allow_html=True)

cols = st.columns(len(MODEL_META))
for i, (key, meta) in enumerate(MODEL_META.items()):
    data = display_data.get(key, {})
    n_doi = len(data)
    n_mat = len({m for mats in data.values() for m in mats})
    n_conn = sum(len(mats) for mats in data.values())
    context_badge = f'<span style="display:inline-block; background-color:#f39c12; color:white; font-size:0.65rem; font-weight:800; padding:1px 6px; border-radius:3px; margin-left:6px; vertical-align:middle;">{meta["context_note"]}</span>' if meta.get("is_limited") else ""
    highlight_class = ["gold", "red", "green", "blue"][i]
    with cols[i]:
        st.markdown(f'<div class="metric-card highlight-{highlight_class}">'
            f'<strong>{meta["name"]}</strong>{context_badge}<br>'
            f'<span style="font-size:1.3rem">{n_doi}</span> docs &nbsp;|&nbsp;'
            f'<span style="font-size:1.3rem">{n_mat}</span> unique concepts &nbsp;|&nbsp;'
            f'<span style="font-size:1.3rem">{n_conn}</span> extractions'
            f'</div>', unsafe_allow_html=True)

st.markdown("---")

# ------------------------------------------------------------------
# TABS
# ------------------------------------------------------------------
tab_labels = []
if show_chord:      tab_labels.append("🔵 Unified Chord")
if show_sankey:     tab_labels.append("🌊 Sankey")
if show_network:    tab_labels.append("🕸️ Network")
if show_heatmap:    tab_labels.append("🔥 Heatmap")
if show_circos:     tab_labels.append("🧬 Circos")
if show_umap:       tab_labels.append("🔮 3D UMAP")
if show_animation:  tab_labels.append("🎬 Animation")
if show_validation: tab_labels.append("🧪 Validation")
if show_legend_panel: tab_labels.append("📋 Legend")

if not tab_labels:
    st.warning("Enable at least one diagram in the sidebar.")
    st.stop()

tabs = st.tabs(tab_labels)
t_idx = 0

# ------------------------------------------------------------------
# TAB 1: UNIFIED CHORD (v2.5.2 — Label Modes + Editable Legend + Legend-Tab Link)
# ------------------------------------------------------------------
if show_chord:
    with tabs[t_idx]:
        st.markdown("### Unified Multi-Model Chord Diagram")
        st.markdown("<div class='caption'>v2.5.2: 4 label modes + per-model/consensus/DOI toggles + fully editable legend texts + bottom button linking to the 📋 DOI Legend Panel tab.</div>", unsafe_allow_html=True)
        with st.expander("🎨 Customize Chord Diagram", expanded=False):
            preset_row('chord', 'chord')

            st.markdown("📐 **Figure & Export**")
            _c = st.columns(4)
            chord_w = _c[0].slider("Width (in)", 4, 24, key='chord_w')
            chord_h = _c[1].slider("Height (in)", 4, 24, key='chord_h')
            chord_dpi = _c[2].slider("DPI", 100, 600, step=50, key='chord_dpi')
            chord_fmt = _c[3].selectbox("Format", ['PNG', 'PDF', 'SVG'], key='chord_fmt')

            st.markdown("🔤 **Typography**")
            _c = st.columns(3)
            chord_fs = _c[0].slider("Label font size", 5, 24, key='chord_fs')
            chord_title_size = _c[1].slider("Title size", 8, 32, key='chord_title_size')
            chord_title_pad = _c[2].slider("Title pad", 0, 50, key='chord_title_pad')
            chord_title_text = st.text_input("Title text", key='chord_title_text')

            st.markdown("⭕ **Chord Geometry**")
            _c = st.columns(4)
            chord_r = _c[0].slider("Radius", 0.5, 2.8, step=0.05, key='chord_r')
            chord_nw = _c[1].slider("Node arc width", 0.02, 0.32, step=0.01, key='chord_nw')
            chord_gap = _c[2].slider("Gap padding", 0.0, 0.08, step=0.005, key='chord_gap')
            chord_lo = _c[3].slider("Label offset", 0.10, 0.60, step=0.01, key='chord_lo')

            st.markdown("🌐 **Ribbons & Curves**")
            _c = st.columns(4)
            chord_ra = _c[0].slider("Ribbon alpha", 0.1, 1.0, step=0.05, key='chord_ra')
            chord_minrw = _c[1].slider("Min ribbon width", 0.2, 6.0, step=0.1, key='chord_minrw')
            chord_maxrw = _c[2].slider("Max ribbon width", 1.0, 20.0, step=0.2, key='chord_maxrw')
            chord_ct = _c[3].slider("Curve tension", 0.15, 0.60, step=0.05, key='chord_ct')

            st.markdown("🎨 **Colors, Labels & Legend**")
            _c = st.columns(3)
            chord_cmap = _c[0].selectbox("Colormap", ALL_COLORMAPS, key='chord_cmap')
            chord_dc = _c[1].color_picker("DOI color", key='chord_dc')
            chord_consensus_color = _c[2].color_picker("Consensus color", key='chord_consensus_color')
            _c = st.columns(3)
            chord_label_mode = _c[0].selectbox("Label mode", ['radial', 'parallel', 'vertical', 'inclined'], key='chord_label_mode')
            chord_node_edgecolor = _c[1].color_picker("Node edge color", key='chord_node_edgecolor')
            chord_node_edgewidth = _c[2].slider("Node edge width", 0.0, 3.0, step=0.1, key='chord_node_edgewidth')
            _c = st.columns(3)
            chord_wedge_alpha = _c[0].slider("Wedge alpha", 0.3, 1.0, step=0.05, key='chord_wedge_alpha')
            chord_label_color = _c[1].color_picker("Label color", key='chord_label_color')
            chord_legend_fs = _c[2].slider("Legend font size", 5, 18, key='chord_legend_fs')

            st.markdown("<small><b>Visibility & Legend</b></small>", unsafe_allow_html=True)
            _c = st.columns(4)
            chord_show_a = _c[0].checkbox("Model A", key='chord_show_a')
            chord_show_b = _c[1].checkbox("Model B", key='chord_show_b')
            chord_show_c = _c[2].checkbox("Model C", key='chord_show_c')
            chord_show_d = _c[3].checkbox("Model D", key='chord_show_d')
            _c = st.columns(3)
            chord_show_cons = _c[0].checkbox("Consensus", key='chord_show_cons')
            chord_show_doi = _c[1].checkbox("DOI nodes", key='chord_show_doi')
            chord_show_leg = _c[2].checkbox("Show legend", key='chord_show_leg')
            chord_leg_pos = st.selectbox("Legend position",
                ['lower right', 'upper right', 'upper left', 'lower left', 'center right', 'center left', 'best'],
                key='chord_leg_pos')

            # ------------------------------------------------------
            # v2.5.0: LEGEND TEXT EDITOR — every legend entry is editable
            # ------------------------------------------------------
            st.markdown("🏷️ **Legend Text Editor** <small>(edit every legend entry; leave a field blank to restore its default label)</small>", unsafe_allow_html=True)
            _c = st.columns(2)
            chord_leg_title = _c[0].text_input("Legend title", key='chord_leg_title',
                                               help="Title displayed above the chord legend box.")
            chord_leg_title_fs = _c[1].slider("Legend title size", 6, 24, key='chord_leg_title_fs')

            _cons_col = st.session_state.get('chord_consensus_color', '#8E44AD')
            _doi_col = st.session_state.get('chord_dc', '#34495E')

            _c = st.columns(2)
            with _c[0]:
                st.markdown(color_chip_html(MODEL_META['modelA']['color']) + "<b>Model A entry</b>", unsafe_allow_html=True)
                chord_leg_label_a = st.text_input("Model A legend text", key='chord_leg_label_a',
                                                  label_visibility='collapsed',
                                                  help="Blank → default 'Model A (Falcon 10B)'.")
            with _c[1]:
                st.markdown(color_chip_html(MODEL_META['modelB']['color']) + "<b>Model B entry</b>", unsafe_allow_html=True)
                chord_leg_label_b = st.text_input("Model B legend text", key='chord_leg_label_b',
                                                  label_visibility='collapsed',
                                                  help="Blank → default 'Model B (Mistral 7B)'.")
            _c = st.columns(2)
            with _c[0]:
                st.markdown(color_chip_html(MODEL_META['modelC']['color']) + "<b>Model C entry</b>", unsafe_allow_html=True)
                chord_leg_label_c = st.text_input("Model C legend text", key='chord_leg_label_c',
                                                  label_visibility='collapsed',
                                                  help="Blank → default 'Model C (Qwen 14B)'.")
            with _c[1]:
                st.markdown(color_chip_html(MODEL_META['modelD']['color']) + "<b>Model D entry</b>", unsafe_allow_html=True)
                chord_leg_label_d = st.text_input("Model D legend text", key='chord_leg_label_d',
                                                  label_visibility='collapsed',
                                                  help="Blank → default 'Model D (Qwen 7B)'.")
            _c = st.columns(2)
            with _c[0]:
                st.markdown(color_chip_html(_cons_col) + "<b>Consensus entry</b>", unsafe_allow_html=True)
                chord_leg_label_cons = st.text_input("Consensus legend text", key='chord_leg_label_cons',
                                                     label_visibility='collapsed',
                                                     help="Blank → default 'Consensus (≥2 models)'.")
            with _c[1]:
                st.markdown(color_chip_html(_doi_col) + "<b>Document (DOI) entry</b>", unsafe_allow_html=True)
                chord_leg_label_doi = st.text_input("DOI legend text", key='chord_leg_label_doi',
                                                    label_visibility='collapsed',
                                                    help="Blank → default 'Document (DOI)'.")

            _c = st.columns(2)
            _c[0].button("↩️ Reset legend text", key='chord_leg_reset_btn',
                         on_click=reset_chord_legend_text, width='stretch',
                         help="Restore all legend entry texts, title and title size to defaults.")
            _c[1].button("⚡ Short model names", key='chord_leg_short_btn',
                         on_click=chord_legend_short_names, width='stretch',
                         help="Falcon 10B / Mistral 7B / Qwen 14B / Qwen 7B / Consensus (≥2) / DOI.")

            st.markdown("📂 **Category Filter**")
            all_cats = sorted(list(TAXONOMY.keys()) + ['Other'])
            selected_cats = st.multiselect("Toggle Categories", options=all_cats,
                default=all_cats, key='chord_cat_filter',
                help="Deselecting erases nodes and links.")

        # Category Filter (data-side)
        chord_data = {}
        for mk, data in display_data.items():
            fdata = {}
            for doi, mats in data.items():
                fmats = {m: c for m, c in mats.items() if get_category(m) in selected_cats}
                if fmats:
                    fdata[doi] = fmats
            if fdata:
                chord_data[mk] = fdata

        show_models_dict = {
            'modelA': chord_show_a, 'modelB': chord_show_b,
            'modelC': chord_show_c, 'modelD': chord_show_d,
            'consensus': chord_show_cons, 'doi_nodes': chord_show_doi,
        }

        # v2.5.0: assemble the editable legend texts for the renderer
        chord_legend_labels = {
            'modelA': chord_leg_label_a,
            'modelB': chord_leg_label_b,
            'modelC': chord_leg_label_c,
            'modelD': chord_leg_label_d,
            'consensus': chord_leg_label_cons,
            'doi_nodes': chord_leg_label_doi,
        }

        fig = draw_unified_chord(
            chord_data, figsize=(chord_w, chord_h), radius=chord_r,
            node_width=chord_nw, ribbon_alpha=chord_ra, font_size=chord_fs,
            min_ribbon_width=chord_minrw, max_ribbon_width=chord_maxrw,
            cmap_name=chord_cmap, gap_padding=chord_gap,
            label_offset=chord_lo, curve_tension=chord_ct,
            label_mode=chord_label_mode,
            show_models=show_models_dict,
            show_legend=chord_show_leg, legend_position=chord_leg_pos,
            title_text=chord_title_text, title_size=chord_title_size,
            title_pad=chord_title_pad,
            doi_color=chord_dc, consensus_color=chord_consensus_color,
            node_edgecolor=chord_node_edgecolor, node_edgewidth=chord_node_edgewidth,
            wedge_alpha=chord_wedge_alpha, label_color=chord_label_color,
            legend_fontsize=chord_legend_fs,
            legend_title=chord_leg_title,
            legend_title_fontsize=chord_leg_title_fs,
            legend_labels=chord_legend_labels,
        )
        render_matplotlib_figure(fig, "unified_chord", chord_dpi, chord_fmt)
        del fig
        gc.collect()

        # ----------------------------------------------------------
        # v2.5.1: BOTTOM NAVIGATION — link to the 📋 DOI Legend Panel tab
        # ----------------------------------------------------------
        st.markdown("---")
        with st.expander("📋 DOI Legend — Quick View (inline, no tab switch)", expanded=False):
            st.markdown("<div class='caption'>Same alias table as the 📋 Legend tab, rendered inline for convenience. "
                        "This view always works, even if your deployment sandboxes navigation scripts.</div>",
                        unsafe_allow_html=True)
            _qv_rows = [
                {"Alias": get_alias(doi), "DOI": doi,
                 "Models Found In": ", ".join([MODEL_META[k]['short'] for k in display_data if doi in display_data[k]])}
                for doi in all_dois
            ]
            _qv_df = pd.DataFrame(_qv_rows).drop_duplicates(subset=['Alias'])
            st.dataframe(_qv_df, width='stretch', height=300)
            del _qv_rows, _qv_df
            gc.collect()

        _nav = st.columns([2, 3])
        _nav[0].button("📋 Open DOI Legend Panel →", key='chord_open_legend_btn',
                       on_click=jump_to_legend_tab, type='primary', width='stretch',
                       help="Jump to the 📋 Legend tab. If the DOI Legend Panel is disabled "
                            "in the sidebar, it is re-enabled automatically.")
        _nav[1].markdown(
            "<div class='caption' style='margin-top:0.4rem;'>"
            "<b>Cross-tab navigation:</b> this button switches the app to the "
            "<b>📋 Legend</b> tab (full DOI alias table + JSON export/import). "
            "If your deployment sandboxes component iframes and the jump does not fire, "
            "use the inline <b>Quick View</b> expander above instead.</div>",
            unsafe_allow_html=True)
    t_idx += 1

# ------------------------------------------------------------------
# TAB 2: SANKEY
# ------------------------------------------------------------------
if show_sankey:
    with tabs[t_idx]:
        st.markdown("### Hierarchical Sankey Flow")
        st.markdown("<div class='caption'>Per-model paper-to-material flow. Useful for spotting coverage gaps.</div>", unsafe_allow_html=True)
        with st.expander("🎨 Customize Sankey", expanded=False):
            preset_row('sankey', 'sankey')
            st.markdown("📐 **Layout & Title**")
            _c = st.columns(3)
            sankey_fs = _c[0].slider("Font size", 6, 24, key='sankey_fs')
            sankey_title = _c[1].text_input("Title suffix (blank = auto per model)", key='sankey_title')
            sankey_link_alpha = _c[2].slider("Link alpha", 0.05, 1.0, step=0.05, key='sankey_link_alpha')
            st.markdown("🧱 **Nodes**")
            _c = st.columns(3)
            sankey_node_pad = _c[0].slider("Node pad (px)", 4, 60, key='sankey_node_pad')
            sankey_node_thick = _c[1].slider("Node thickness (px)", 6, 60, key='sankey_node_thick')
            sankey_node_line = _c[2].slider("Node line width", 0.0, 3.0, step=0.1, key='sankey_node_line')
            st.markdown("🎨 **Colors**")
            _c = st.columns(2)
            sankey_src_color = _c[0].color_picker("Paper / source color", key='sankey_src_color')
            sankey_tgt_color = _c[1].color_picker("Material / target color", key='sankey_tgt_color')

        if not HAS_PLOTLY:
            st.warning("Plotly not installed. `pip install plotly` to enable.")
        else:
            for key, meta in MODEL_META.items():
                if key not in display_data:
                    continue
                _title = (sankey_title if sankey_title else None)
                fig = draw_sankey(display_data[key], meta['name'], meta['color'],
                                  title_text=_title, font_size=sankey_fs,
                                  node_pad=sankey_node_pad, node_thickness=sankey_node_thick,
                                  node_line_width=sankey_node_line,
                                  link_alpha=sankey_link_alpha,
                                  paper_color=sankey_src_color,
                                  material_color=sankey_tgt_color)
                if fig:
                    st.plotly_chart(fig, width='stretch')
                    try:
                        _html_buf = BytesIO()
                        fig.write_html(_html_buf, include_plotlyjs='cdn')
                        _html_buf.seek(0)
                        st.download_button(f"⬇️ Download Sankey {meta['short']} (HTML)", _html_buf,
                                           file_name=f"sankey_{key}.html", mime="text/html",
                                           key=f"dl_sankey_{key}_html")
                    except Exception:
                        pass
                    del fig
                    gc.collect()
                else:
                    st.info(f"No Sankey data for {meta['short']}.")
    t_idx += 1

# ------------------------------------------------------------------
# TAB 3: NETWORK (CACHED)
# ------------------------------------------------------------------
if show_network:
    with tabs[t_idx]:
        st.markdown("### Interactive Bipartite Network")
        st.markdown("<div class='caption'>Force-directed physics. ▭ = document; ● = material. Edge color = model. Drag, zoom, hover.</div>", unsafe_allow_html=True)
        with st.expander("🎨 Customize Network", expanded=False):
            preset_row('network', 'network')
            st.markdown("📐 **Canvas**")
            _c = st.columns(3)
            net_height = _c[0].slider("Canvas height (px)", 320, 1200, step=20, key='net_height')
            net_stab_iters = _c[1].slider("Stabilization iters", 50, 600, step=10, key='net_stab_iters')
            net_edge_cap = _c[2].slider("Max edge width", 1, 12, key='net_edge_cap')
            st.markdown("🧲 **Physics**")
            _c = st.columns(3)
            net_gravity = _c[0].slider("Gravity", -20000, 0, step=100, key='net_gravity')
            net_central_grav = _c[1].slider("Central gravity", 0.0, 2.0, step=0.05, key='net_central_grav')
            net_damping = _c[2].slider("Damping", 0.0, 0.5, step=0.01, key='net_damping')
            _c = st.columns(2)
            net_spring_len = _c[0].slider("Spring length", 30, 400, step=10, key='net_spring_len')
            net_spring_str = _c[1].slider("Spring strength", 0.005, 0.20, step=0.005, key='net_spring_str')
            st.markdown("🔲 **Node Sizes & Fonts**")
            _c = st.columns(4)
            net_paper_size = _c[0].slider("Paper size", 6, 40, key='net_paper_size')
            net_paper_fs = _c[1].slider("Paper font", 6, 28, key='net_paper_fs')
            net_mat_size = _c[2].slider("Mat size", 6, 40, key='net_mat_size')
            net_mat_fs = _c[3].slider("Mat font", 6, 28, key='net_mat_fs')
            net_show_legend = st.checkbox("Show legend", key='net_show_legend')

        if not HAS_PYVIS:
            st.warning("PyVis not installed. `pip install pyvis` to enable.")
        else:
            display_data_json = json.dumps(display_data)
            html, legend_html = get_network_html_cached(
                display_data_json,
                height_px=net_height,
                gravity=net_gravity, central_gravity=net_central_grav,
                spring_length=net_spring_len, spring_strength=net_spring_str,
                damping=net_damping, stabilization_iters=net_stab_iters,
                paper_size=net_paper_size, paper_font_size=net_paper_fs,
                mat_size=net_mat_size, mat_font_size=net_mat_fs,
                edge_width_cap=net_edge_cap, show_legend=net_show_legend,
            )
            if html:
                # v2.5.2: safe wrapper (height clamped >= 1; legacy fallback)
                render_html_component(html, height_px=net_height + 40)
                if legend_html:
                    st.markdown(legend_html, unsafe_allow_html=True)
                st.download_button("⬇️ Download Network HTML", html.encode('utf-8'),
                                   "alloy_network.html", "text/html")
                del html
                gc.collect()
    t_idx += 1

# ------------------------------------------------------------------
# TAB 4: HEATMAP
# ------------------------------------------------------------------
if show_heatmap:
    with tabs[t_idx]:
        st.markdown("### Model Agreement Heatmap")
        st.markdown("<div class='caption'>Cell value = number of models extracting that material for that DOI. Darker = higher agreement.</div>", unsafe_allow_html=True)
        with st.expander("🎨 Customize Heatmap", expanded=False):
            preset_row('heatmap', 'heatmap')
            st.markdown("📐 **Figure & Export**")
            _c = st.columns(4)
            heat_w = _c[0].slider("Width (in)", 4, 24, key='heat_w')
            heat_h = _c[1].slider("Height (in)", 3, 16, key='heat_h')
            heat_dpi = _c[2].slider("DPI", 100, 600, step=50, key='heat_dpi')
            heat_fmt = _c[3].selectbox("Format", ['PNG', 'PDF', 'SVG'], key='heat_fmt')
            st.markdown("🔤 **Typography**")
            _c = st.columns(4)
            heat_fs = _c[0].slider("Tick font", 5, 24, key='heat_fs')
            heat_label_fs = _c[1].slider("Label font", 5, 24, key='heat_label_fs')
            heat_cell_fs = _c[2].slider("Cell label font", 5, 18, key='heat_cell_fs')
            heat_rotation = _c[3].slider("X-tick rotation", 0, 90, key='heat_rotation')
            _c = st.columns(3)
            heat_title_size = _c[0].slider("Title size", 8, 32, key='heat_title_size')
            heat_axis_label_size = _c[1].slider("Axis label size", 6, 24, key='heat_axis_label_size')
            heat_cbar_label = _c[2].text_input("Colorbar label", key='heat_cbar_label')
            _c = st.columns(2)
            heat_title = _c[0].text_input("Title", key='heat_title')
            heat_xlabel = _c[1].text_input("X label", key='heat_xlabel')
            _c = st.columns(2)
            heat_ylabel = _c[0].text_input("Y label", key='heat_ylabel')
            heat_cmap = _c[1].selectbox("Colormap", ALL_COLORMAPS, key='heat_cmap')
            _c = st.columns(2)
            heat_vmin = _c[0].slider("Color vmin", 0, 5, key='heat_vmin')
            heat_vmax = _c[1].slider("Color vmax", 1, 10, key='heat_vmax')

        fig_h = draw_heatmap(
            display_data, cmap_name=heat_cmap, vmin=heat_vmin, vmax=heat_vmax,
            label_font_size=heat_label_fs, rotation=heat_rotation,
            title_text=heat_title, xlabel=heat_xlabel, ylabel=heat_ylabel,
            title_size=heat_title_size, axis_label_size=heat_axis_label_size,
            cell_label_size=heat_cell_fs, cbar_label=heat_cbar_label,
            figsize_override=(heat_w, heat_h),
        )
        render_matplotlib_figure(fig_h, "agreement_heatmap", heat_dpi, heat_fmt)
        del fig_h
        gc.collect()
    t_idx += 1

# ------------------------------------------------------------------
# TAB 5: CIRCOS (v2.4 — Enhanced Padding, Numbers Removed, Multi-Model Title)
# ------------------------------------------------------------------
if show_circos:
    with tabs[t_idx]:
        st.markdown("### Circos-Style Radial Histogram")
        st.markdown("<div class='caption'>Enhanced label padding + buffer prevents text-image overlap. Smart rotation keeps labels readable. Inner bar count numbers removed. Title includes all 4 LLMs with show/hide toggle.</div>", unsafe_allow_html=True)
        with st.expander("🎨 Customize Circos", expanded=False):
            preset_row('circos', 'circos')
            st.markdown("📐 **Figure & Export**")
            _c = st.columns(4)
            circ_w = _c[0].slider("Width (in)", 4, 24, key='circ_w')
            circ_h = _c[1].slider("Height (in)", 4, 24, key='circ_h')
            circ_dpi = _c[2].slider("DPI", 100, 600, step=50, key='circ_dpi')
            circ_fmt = _c[3].selectbox("Format", ['PNG', 'PDF', 'SVG'], key='circ_fmt')
            st.markdown("🔤 **Typography & Title**")
            _c = st.columns(3)
            circ_fs = _c[0].slider("Label font size", 5, 24, key='circ_fs')
            circ_title_size = _c[1].slider("Title size", 8, 32, key='circ_title_size')
            circ_show_labels = _c[2].checkbox("Show labels", key='circ_show_labels')
            circ_show_title = st.checkbox("Show title", key='circ_show_title')
            circ_show_legend = st.checkbox("Show legend", key='circ_show_legend')
            circ_title_text = st.text_input("Title text", key='circ_title_text')
            st.markdown("⭕ **Geometry**")
            _c = st.columns(4)
            circ_inner_r = _c[0].slider("Inner radius", 0.3, 4.0, step=0.05, key='circ_inner_r')
            circ_track_h = _c[1].slider("Track height", 0.2, 3.0, step=0.05, key='circ_track_h')
            circ_gap_deg = _c[2].slider("Gap (°)", 0.0, 20.0, step=0.5, key='circ_gap_deg')
            circ_max_scale = _c[3].slider("Bar scale", 0.3, 4.0, step=0.05, key='circ_max_scale')
            _c = st.columns(2)
            circ_label_pad = _c[0].slider("Label padding", 0.10, 1.0, step=0.05, key='circ_label_pad')
            circ_label_buf = _c[1].slider("Label buffer", 0.05, 0.50, step=0.05, key='circ_label_buf')
            st.markdown("🎨 **Bars, Rim & Colors**")
            _c = st.columns(4)
            circ_bar_alpha = _c[0].slider("Bar alpha", 0.3, 1.0, step=0.02, key='circ_bar_alpha')
            circ_bar_edge_w = _c[1].slider("Bar edge width", 0.0, 2.0, step=0.1, key='circ_bar_edge_w')
            circ_rot_mode = _c[2].selectbox("Rotation", ['auto', 'horizontal'], key='circ_rot_mode')
            circ_cmap = _c[3].selectbox("Rim colormap", ALL_COLORMAPS, key='circ_cmap')
            circ_leg_pos = st.selectbox("Legend position",
                ['upper right', 'lower right', 'upper left', 'lower left', 'center right', 'center left', 'best'],
                key='circ_leg_pos')

        fig_circ = draw_circos_clean(
            display_data, figsize=(circ_w, circ_h), inner_r=circ_inner_r,
            track_h=circ_track_h, gap_deg=circ_gap_deg, fs=circ_fs,
            show_labels=circ_show_labels,
            max_bar_scale=circ_max_scale, cmap_name=circ_cmap,
            label_padding=circ_label_pad, label_buffer=circ_label_buf,
            label_rotation_mode=circ_rot_mode,
            show_legend=circ_show_legend, legend_position=circ_leg_pos,
            bar_alpha=circ_bar_alpha, bar_edge_width=circ_bar_edge_w,
            show_title=circ_show_title,
            title_text=circ_title_text,
            title_size=circ_title_size,
        )
        render_matplotlib_figure(fig_circ, "circos_radial", circ_dpi, circ_fmt)
        del fig_circ
        gc.collect()
    t_idx += 1

# ------------------------------------------------------------------
# TAB 6: 3D UMAP (v2.5.2 — CACHED, with deterministic PCA fallback)
# ------------------------------------------------------------------
if show_umap:
    with tabs[t_idx]:
        st.markdown("### 3D UMAP Clustering of Materials")
        st.markdown("<div class='caption'>UMAP on occurrence vectors (PCA fallback if 'umap-learn' is unhealthy). Color = taxonomy; size = total count. Black edges for visibility.</div>", unsafe_allow_html=True)
        with st.expander("🎨 Customize UMAP", expanded=False):
            preset_row('umap', 'umap')
            st.markdown("🧠 **UMAP Algorithm**")
            _c = st.columns(3)
            umap_nn = _c[0].slider("Neighbors", 2, 30, step=2, key='umap_nn')
            umap_md = _c[1].slider("Min distance", 0.05, 1.8, step=0.05, key='umap_md')
            umap_met = _c[2].selectbox("Metric", ['euclidean', 'cosine', 'correlation'], key='umap_met')
            st.markdown("⭐ **Markers**")
            _c = st.columns(3)
            umap_marker_line_w = _c[0].slider("Marker edge width", 0.2, 4.0, step=0.1, key='umap_marker_line_w')
            umap_marker_sizemin = _c[1].slider("Min marker size", 2, 20, key='umap_marker_sizemin')
            umap_opacity = _c[2].slider("Opacity", 0.3, 1.0, step=0.05, key='umap_opacity')
            st.markdown("🔤 **Title & Camera**")
            _c = st.columns(4)
            umap_title_size = _c[0].slider("Title size", 8, 32, key='umap_title_size')
            umap_cam_x = _c[1].slider("Camera X", 0.5, 3.0, step=0.1, key='umap_cam_x')
            umap_cam_y = _c[2].slider("Camera Y", 0.5, 3.0, step=0.1, key='umap_cam_y')
            umap_cam_z = _c[3].slider("Camera Z", 0.5, 3.0, step=0.1, key='umap_cam_z')

        if not HAS_SKLEARN:
            st.warning("scikit-learn missing. `pip install scikit-learn` to enable UMAP or the PCA fallback.")
        else:
            if not HAS_UMAP:
                st.info(UMAP_PROBLEM)
            fig_umap, err = draw_umap_3d(display_data, n_neighbors=umap_nn,
                                         min_dist=umap_md, metric=umap_met,
                                         marker_line_width=umap_marker_line_w,
                                         marker_sizemin=umap_marker_sizemin,
                                         opacity=umap_opacity,
                                         title_font_size=umap_title_size,
                                         camera_eye_x=umap_cam_x,
                                         camera_eye_y=umap_cam_y,
                                         camera_eye_z=umap_cam_z)
            if err:
                st.info(err)
            if fig_umap:
                st.plotly_chart(fig_umap, width='stretch')
                html_str = fig_umap.to_html(include_plotlyjs='cdn')
                st.download_button("⬇️ Download UMAP HTML", html_str.encode('utf-8'),
                                   "umap_3d.html", "text/html")
                del fig_umap, html_str
                gc.collect()
    t_idx += 1

# ------------------------------------------------------------------
# TAB 7: ANIMATION
# ------------------------------------------------------------------
if show_animation:
    with tabs[t_idx]:
        st.markdown("### Animated Transitions")
        st.markdown("<div class='caption'>Press play to sweep across models or watch consensus build up. (Limited to Top 50 materials for performance).</div>", unsafe_allow_html=True)
        with st.expander("🎨 Customize Animation", expanded=False):
            preset_row('anim', 'anim')
            st.markdown("🎬 **Animation**")
            _c = st.columns(3)
            anim_type = _c[0].selectbox("Mode", ["Model Sweep", "Consensus Buildup"], key='anim_type')
            anim_speed = _c[1].slider("Frame duration (ms)", 400, 6000, step=100, key='anim_speed')
            anim_height = _c[2].slider("Chart height (px)", 350, 1000, step=25, key='anim_height')
            anim_marker_line_w = st.slider("Marker edge width", 0.0, 4.0, step=0.1, key='anim_marker_line_w')

        if not HAS_PLOTLY:
            st.warning("Plotly not installed. `pip install plotly` to enable.")
        else:
            cat_color_map = {k: CATEGORY_COLORS.get(k, '#cccccc') for k in list(TAXONOMY.keys()) + ['Other']}
            if anim_type == "Model Sweep":
                df_anim = build_animation_data(display_data)
                if df_anim.empty:
                    st.info("No animation data.")
                else:
                    ymax = max(1, df_anim['Count'].max() * 1.15)
                    anim_key = f"anim_model_{hash(str(display_data)) % 10000}"
                    fig_anim = px.scatter(df_anim, x='Material', y='Count', animation_frame='Frame',
                                          color='Category', size='Count',
                                          color_discrete_map=cat_color_map,
                                          range_y=[0, ymax],
                                          title='Model Extraction Landscape',
                                          height=anim_height)
                    fig_anim.update_traces(marker=dict(line=dict(width=anim_marker_line_w, color='black')))
                    if fig_anim.layout.updatemenus:
                        fig_anim.layout.updatemenus[0].buttons[0].args[1]['frame']['duration'] = anim_speed
                        fig_anim.layout.updatemenus[0].buttons[0].args[1]['transition']['duration'] = anim_speed // 2
                    st.plotly_chart(fig_anim, width='stretch', key=anim_key)
                    del df_anim, fig_anim
                    gc.collect()
            else:
                df_cons = build_consensus_animation_data(display_data)
                if df_cons.empty:
                    st.info("No consensus animation data.")
                else:
                    ymax = max(1, df_cons['MaxCount'].max() * 1.15)
                    anim_key = f"anim_consensus_{hash(str(display_data)) % 10000}"
                    fig_cons = px.scatter(df_cons, x='Material', y='MaxCount', animation_frame='Frame',
                                          color='Category', size='MaxCount',
                                          color_discrete_map=cat_color_map,
                                          range_y=[0, ymax],
                                          title='Consensus Buildup',
                                          height=anim_height)
                    fig_cons.update_traces(marker=dict(line=dict(width=anim_marker_line_w, color='black')))
                    if fig_cons.layout.updatemenus:
                        fig_cons.layout.updatemenus[0].buttons[0].args[1]['frame']['duration'] = anim_speed
                        fig_cons.layout.updatemenus[0].buttons[0].args[1]['transition']['duration'] = anim_speed // 2
                    st.plotly_chart(fig_cons, width='stretch', key=anim_key)
                    del df_cons, fig_cons
                    gc.collect()
    t_idx += 1

# ------------------------------------------------------------------
# TAB 8: VALIDATION TABLE
# ------------------------------------------------------------------
if show_validation:
    with tabs[t_idx]:
        st.markdown("### Hybrid Material Validation Results")
        st.markdown("<div class='caption'>Regex + periodic-table classification. Toggle 'Show ONLY validated materials' to filter diagrams.</div>", unsafe_allow_html=True)
        val_rows = []
        for mat in sorted(all_materials):
            if mat not in st.session_state.validation_cache:
                st.session_state.validation_cache[mat] = validate_material(mat, use_llm=False)
            res = st.session_state.validation_cache[mat]
            val_rows.append({
                'Term': mat,
                'Display Label': get_mat_label(mat),
                'Is Material': '✅ Yes' if res['is_material'] else '❌ No',
                'Method': res['method'],
                'Reason': res['reason']
            })
        df_val = pd.DataFrame(val_rows)
        st.dataframe(df_val, width='stretch', height=500)
        csv_val = df_val.to_csv(index=False).encode('utf-8')
        st.download_button("⬇️ Download Validation CSV", csv_val, "material_validation.csv", "text/csv")
        del df_val, val_rows, csv_val
        gc.collect()
    t_idx += 1

# ------------------------------------------------------------------
# TAB 9: LEGEND (reachable via the Chord tab's bottom button)
# ------------------------------------------------------------------
if show_legend_panel:
    with tabs[t_idx]:
        st.markdown("### DOI Alias Legend")
        st.markdown("<div class='caption'>Each alias maps to exactly one DOI, globally across all models. Export/import JSON for reproducibility. Reachable from the 🔵 Unified Chord tab via its bottom “📋 Open DOI Legend Panel →” button.</div>", unsafe_allow_html=True)
        legend_df = pd.DataFrame([
            {"Alias": get_alias(doi), "DOI": doi, "Models Found In": ", ".join([
                MODEL_META[k]['short'] for k in display_data if doi in display_data[k]
            ])}
            for doi in all_dois
        ]).drop_duplicates(subset=['Alias'])
        st.dataframe(legend_df, width='stretch', height=500)

        alias_json = json.dumps(st.session_state.doi_aliases, indent=2)
        st.download_button("⬇️ Export Aliases JSON", alias_json.encode('utf-8'),
                           "doi_aliases.json", "application/json")

        uploaded_aliases = st.file_uploader("Import Aliases JSON", type="json", key="alias_import")
        if uploaded_aliases is not None:
            imported = json.load(uploaded_aliases)
            st.session_state.doi_aliases.update(imported)
            st.success("Aliases imported! Click Rerun to refresh all diagrams.")
            st.button("🔄 Rerun", on_click=lambda: st.rerun())
        del legend_df, alias_json
        gc.collect()

        # ----------------------------------------------------------
        # v2.5.1: ROUND-TRIP NAVIGATION — back to the Unified Chord tab
        # ----------------------------------------------------------
        st.markdown("---")
        _nav = st.columns([2, 3])
        _nav[0].button("↩️ Back to Unified Chord", key='legend_back_chord_btn',
                       on_click=jump_to_chord_tab, width='stretch',
                       help="Return to the 🔵 Unified Chord tab. If the Chord diagram is "
                            "disabled in the sidebar, it is re-enabled automatically.")
        _nav[1].markdown(
            "<div class='caption' style='margin-top:0.4rem;'>"
            "<b>Round-trip navigation:</b> returns you to the chord diagram "
            "with all customization settings preserved.</div>",
            unsafe_allow_html=True)
    t_idx += 1

# ------------------------------------------------------------------
# v2.5.2: CROSS-TAB NAVIGATION INJECTION (must run AFTER st.tabs above)
# ------------------------------------------------------------------
# Consume the one-shot jump flag set by the navigation button callbacks.
# FIX: Streamlit >= 1.69 forbids height=0 → render_html_component clamps to
# a 1-px (visually invisible) iframe; flag is popped so it fires exactly once.
_jump_target = st.session_state.pop('tab_jump_target', None)
if _jump_target:
    render_html_component(build_tab_jump_html(_jump_target), height_px=1)

# ------------------------------------------------------------------
# FINAL MEMORY CLEANUP
# ------------------------------------------------------------------
plt.close('all')
gc.collect()

# ------------------------------------------------------------------
# FOOTER
# ------------------------------------------------------------------
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#666; font-size:0.88rem; padding:1rem 0; font-family:serif;">
    <strong>v2.5.2 Error Fixes:</strong>
    ✅ <strong>StreamlitInvalidHeightError resolved</strong> — <code>st.iframe(height=0)</code> is illegal on Streamlit ≥ 1.69
    (height must be a positive integer, 'stretch', or 'content'); new <code>render_html_component()</code> clamps to ≥ 1 px
    and falls back to <code>st.components.v1.html</code> on older builds |
    ✅ <strong>UMAP AttributeError resolved</strong> — robust import shim detects the 'umap' vs 'umap-learn' package conflict,
    attempts <code>umap.umap_</code> recovery, and otherwise renders a deterministic <strong>3D PCA fallback</strong>
    (requirements.txt: keep <code>umap-learn</code>, remove <code>umap</code>) |
    ✅ <strong>Session-State warning eliminated</strong> — all preset-seeded widgets omit explicit defaults/index;
    seeded session state is the single source of truth |
    ✅ UMAP cache guarded (never raises); feature builders use <code>.get()</code> guards for filtered-out model keys<br><br>
    <strong>Carried over from v2.5.1:</strong>
    ✅ Chord → Legend cross-tab link (bottom “📋 Open DOI Legend Panel →” button; callback → flag → post-tabs JS injection) |
    ✅ Destination tab auto-enabled if hidden; inline “DOI Legend — Quick View” sandbox-proof fallback |
    ✅ Round-trip “↩️ Back to Unified Chord” button; one-shot flag consumption<br><br>
    <strong>Carried over from v2.5.0:</strong>
    ✅ Editable Chord Legend Texts (Models A–D, Consensus, Document/DOI) with color chips |
    ✅ Editable Legend Title + Legend Title Font Size |
    ✅ Callback-safe “↩️ Reset legend text” / “⚡ Short model names” quick actions |
    ✅ Blank legend text falls back to its default label; <code>chord_leg_*</code> keys integrated into presets<br><br>
    <strong>Carried over from v2.4.2:</strong>
    ✅ <code>width='stretch'</code> migration | <code>st.iframe</code> migration |
    ✅ Model A (Falcon 10B) 10k-character context limit |
    ✅ 4 Label Modes (radial / parallel / vertical / inclined) with <code>rotation_mode='anchor'</code> |
    ✅ Chord Legend Toggles (per-model + consensus + DOI nodes) |
    ✅ Chord & Circos Legend Position Control (7 positions) + ON/OFF Toggle |
    ✅ Enhanced Circos Padding | Circos Inner Numbers Removed | Circos Title includes all 4 LLMs |
    ✅ 50+ Colormaps (turbo, jet, inferno, rainbow, plasma, magma, cividis, etc.)<br><br>
    <strong>Context Limit Note:</strong> Model A (Falcon 10B) results were obtained under a 10,000-character context limit;
    Models B, C, and D used 50,000 characters. Direct extraction count comparisons should account for this five-fold difference.<br><br>
    <strong>Memory Hardening:</strong> All expensive operations remain wrapped in <code>@st.cache_data</code> or
    <code>@st.cache_resource(max_entries=3)</code>. Matplotlib figures are force-closed via
    <code>plt.close()</code> + <code>gc.collect()</code> after every render.
</div>
""", unsafe_allow_html=True)
