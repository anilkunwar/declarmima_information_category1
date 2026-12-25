
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Laser-Microstructure Interaction in Multicomponent Alloys Concept Graph v6.3 + QDWA + Configurations
================================================================================================
Multi-level reasoning concept graph for laser-microstructure interaction in multicomponent alloys,
with the Query Distillation & Weighted Allocation (QDWA) strategy fully integrated and the
specific physics of the six numerical configurations (A-F) layered on top of the JSON ground-truth.
Focus: Laser beam geometry, thermophysical properties, melt pool dynamics, defect formation,
       and computational-model physics (Configs. A-F: Gaussian/Flat-Top/Ring beams on Al-Si-Mg/Sn-Ag-Cu/HEA, solid & powder states).

v7.7 composite image-reading upgrade
------------------------------------
* NEW: Stitch & Label Pass 0 combines 2–4 uploaded scientific figures into one
  labeled composite canvas and sends that canvas in a single VLM inference call.
* NEW: Figure attribution is requested and validated per entity, panel, stage
  and relationship; records are split back into independent figure readings
  before ontology/QDWA integration.
* NEW: The stitched composite is retained in Streamlit session state and shown
  in the MED image customization panel for visual inspection.
* SAFETY: More than four images retain the original sequential reader. If a
  composite response cannot be attributed reliably, the reader automatically
  falls back to independent per-image inference instead of guessing provenance.

v6.6 patch notes
----------------
* NEW: `CONFIG_DISPLAY_NAMES` / `get_config_display_name()` /
  `display_config_dataframe()` / `display_config_text()` — render-time mapping
  of the internal keys "Config. A"…"Config. F" (and user-uploaded "Config. G", …) to
  the user-facing labels "Config. A"…"Config. F".  Internal keys are unchanged
  everywhere (`NUMERICAL_CONFIGS_PHYSICS`, `CONFIG_TO_CONCEPT_KEY`, VLM JSON
  schemas/prompts/parsers, similarity math, ontology wiring, the
  `model_physics_overrides.json` format); only what the GUI renders changes.
* Tab renamed: "Computational Models Physics" → "Laser-Processing
  Configurations"; "Model-Abstract Association" → "Configuration-Abstract
  Association".  Tables, Plotly charts, heatmaps, expanders, CSV exports and
  LLM/VLM answer text show the configuration labels.
* NEW: `display_config_description()` (expander titles: drops the description's
  leading self-label) and `describe_categorical_blocks()` (the heatmap caption
  now lists the pairs that share beam profile + defect-risk level from the
  matrix itself; the former hard-coded pairs A↔D, B↔E, C↔F share no beam
  profile in `NUMERICAL_CONFIGS_PHYSICS` — the real pairs are A↔C and B↔F).
* FIX: custom X/Y labels are accepted when their count matches the matrix
  (was a hard-coded 6, which crashed the heatmap once a user-added
  configuration such as "Config. G" was loaded through the JSON uploader).
  Keys stay internal: the VLM JSON schema, manifest/caption parser examples
  ('Figure 1 = Config. A', `Config_A.png`) and the overrides JSON format.
* Second audit round — category names that reach the GUI through dictionaries
  rather than string literals: the eight-pillar weight gauge, the QDWA
  dominance highlight and detail table (`display_qdwa_category()`), the main
  concept-graph node labels (`display_hierarchy_label()`, e.g.
  "Configurations -> Config. A") and the concept-type legend.  The QDWA
  caption and math text now list the eight pillars that are actually computed.

v6.3 patch notes
----------------
* NEW: `NUMERICAL_CONFIGS_PHYSICS` hardcoded dict encoding the canonical physics
  of the 6 manuscript configurations (A-F) across all 5 categories:
  laser beam geometry, thermophysical, melt pool dynamics, defect formation, computational models.
* NEW: Sidebar uploader for an additional `model_physics_overrides.json` that
  extends or overrides the hardcoded defaults at runtime (hybrid source).
* NEW: Configs. A-F added to `DomainOntology` as `ConceptType.MODEL` nodes with
  causal edges (`CONSTRAINS`, `DETERMINES`, `SUPPRESSES`, `MODELS`) to their
  key physics parameters and growth metrics.
* NEW: QDWA extended from 4 to 5 pillars. `numerical_models` is the 5th category
  with the six model concepts as seeds. `math.log(4)` is now `math.log(N)` so
  the concentration index remains well-defined. The 32 LatentMoE experts keep
  their original 4-category mapping (the 5th pillar acts at the QDWA weight
  level only).
* NEW: `MultiImageVLMQueryAnalyzer` accepts up to 6 figures with per-figure
  captions and 4000-char LaTeX context, replacing the single-image path.
* NEW: `associate_configs_with_abstracts()` computes a 6×N model↔abstract
  similarity matrix using SentenceTransformer embeddings; a dedicated tab
  renders the heatmap plus per-configuration top-abstract listings.
* NEW: "Computational Models Physics" tab showing the 6 configurations' physics as an
  editable table and a normalized radar chart.

v6.2 patch notes
----------------
* Fixes StreamlitAPIException: "st.session_state.<key> cannot be modified after
  the widget with key=<key> is instantiated."
* Introduces `_MT_WIDGET_DEFAULTS` + `init_widget_defaults()` which seeds widget
  keys BEFORE any widget is created. Widget panels (Microtransformer #2, QDWA)
  no longer write to their own widget-backed session-state keys.
* `render_microtransformer_postprocessing_panel`, `render_qdwa_customization_panel`
  use callback-based resets and return their configuration dict directly.
* `render_qdwa_tab` consumes the panel's returned dict instead of reading the
  widget-backed key from `st.session_state`.
"""

# ============================================================================
# IMPORTS
# ============================================================================
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.sparse as sparse
import torch.optim as optim
import networkx as nx
import numpy as np
import pandas as pd
import re
import json
import math
import os
import sys
import tempfile
import warnings
import traceback
import gc
import hashlib
import functools
import time
import threading
import io
import base64
import copy
from collections import defaultdict, Counter, deque
from datetime import datetime
from typing import List, Dict, Optional, Tuple, Union, Any, Set, Iterator
from pathlib import Path
from enum import Enum
from dataclasses import dataclass, field
from sklearn.linear_model import Ridge
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    silhouette_score, r2_score, mean_absolute_error,
    mean_squared_error, davies_bouldin_score, pairwise_distances
)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from scipy import stats
from scipy.stats import pearsonr, spearmanr
from scipy.spatial.distance import pdist, squareform

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors
import matplotlib.patches as mpatches
import seaborn as sns

from sentence_transformers import SentenceTransformer
from pyvis.network import Network
import plotly.graph_objects as go
import plotly.express as px
from concurrent.futures import ThreadPoolExecutor, as_completed

# ============================================================================
# v6.5 — FFT MECHANICAL SOLVER DEPENDENCIES (Numba JIT + scipy.fft)
# ----------------------------------------------------------------------------
# Numba accelerates the pointwise eigenstrain / stress / energy kernels by
# ~50-100x via JIT compilation.  If unavailable, a pure-Python fallback keeps
# the solver functional (slower).  scipy.fft provides the FFT convolution
# for the Green's function mechanical equilibrium solve.
# ============================================================================
try:
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        """Fallback decorator when Numba is not installed."""
        def decorator(func):
            return func
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return decorator
    prange = range

from scipy.fft import fft2, ifft2, fftfreq

warnings.filterwarnings('ignore')

# --- LLM & Query Analysis imports ---
from abc import ABC, abstractmethod
from enum import Enum as PyEnum

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, pipeline
except ImportError:
    pipeline = None

# --- VLM (Vision-Language Model) imports ---
from PIL import Image
try:
    from transformers import AutoProcessor, AutoModelForVision2Seq
except ImportError:
    AutoProcessor = None
    AutoModelForVision2Seq = None

# --- Ollama backend (local model server) ---
try:
    import ollama
    from ollama import chat as ollama_chat
    OLLAMA_AVAILABLE = True
except ImportError:
    ollama = None
    OLLAMA_AVAILABLE = False


# ============================================================================
# OLLAMA BACKEND HELPERS
# ============================================================================
OLLAMA_BASE_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

@st.cache_data(ttl=60, show_spinner=False)
def _check_ollama_available() -> Dict[str, Any]:
    """Check if Ollama server is running and which models are pulled locally.
    Returns {'running': bool, 'models': {tag: size_gb, ...}, 'error': str|None}
    """
    result: Dict[str, Any] = {"running": False, "models": {}, "error": None}
    if not OLLAMA_AVAILABLE:
        result["error"] = "`ollama` Python package not installed (pip install ollama)"
        return result
    try:
        client = ollama.Client(host=OLLAMA_BASE_URL)
        resp = client.list()
        # ollama>=0.4 returns a ListResponse; older versions return a dict
        models = getattr(resp, "models", None) or resp.get("models", [])
        for m in models:
            tag = getattr(m, "model", None) or m.get("name", "")
            size_bytes = getattr(m, "size", 0) or m.get("size", 0)
            size_gb = round(size_bytes / (1024 ** 3), 2)
            result["models"][tag] = size_gb
        result["running"] = True
    except Exception as e:
        result["error"] = f"Ollama server unreachable at {OLLAMA_BASE_URL}: {e}"
    return result


def _ollama_has_model(tag: str) -> bool:
    """Check if a specific Ollama model tag is pulled locally."""
    info = _check_ollama_available()
    if not info["running"]:
        return False
    # Ollama tags are case-insensitive; match with or without ':latest'
    pulled = {m.lower() for m in info["models"].keys()}
    return tag.lower() in pulled or f"{tag}:latest".lower() in pulled


def _ollama_size_gb(tag: str) -> float:
    info = _check_ollama_available()
    return info["models"].get(tag, 0.0)


def _pil_to_b64(img: "Image.Image", max_side: int = 2048) -> str:
    """Convert a PIL image to a base64 PNG string for the Ollama API.

    Ollama's `chat()` `images` field only accepts base64 strings (or bytes /
    paths) — never PIL objects.  We also downscale only very large figures; the dedicated schematic pass also reads overlapping high-resolution tiles so that small panel labels remain legible.
    """
    if max_side and max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    if img.mode not in ("RGB", "RGBA", "L"):
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _ollama_content(response: Any) -> str:
    """Return the assistant message text from an Ollama chat response.

    Compatible with both dict-style (ollama ≤0.3) and pydantic-style
    (ollama ≥0.4) client return values.
    """
    try:
        return response["message"]["content"]
    except (TypeError, KeyError):
        try:
            return response.message.content
        except AttributeError:
            return ""


# ============================================================================
# PERFORMANCE MONITORING DECORATOR
# ============================================================================
class PerformanceMonitor:
    _timings: Dict[str, float] = {}
    _call_counts: Dict[str, int] = {}

    @classmethod
    def reset(cls) -> None:
        cls._timings.clear()
        cls._call_counts.clear()

    @classmethod
    def get_report(cls) -> str:
        report = []
        for func_name, total_time in sorted(
            cls._timings.items(), key=lambda x: x[1], reverse=True
        ):
            count = cls._call_counts.get(func_name, 1)
            avg_time = total_time / count
            report.append(
                f"  {func_name}: {total_time:.3f}s total "
                f"({count} calls, {avg_time:.4f}s avg)"
            )
        return "\n".join(report)


# ============================================================================
# RUNTIME COMPUTATIONAL METRICS LOGGER
# ============================================================================
def get_memory_usage_mb() -> float:
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024
    except Exception:
        return 0.0

class RunMetricsLogger:
    """Central logger for runtime computational metrics (steps + resources)."""
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.start_wall = time.time()
        self.steps: List[Dict[str, Any]] = []
        self.resources: List[Dict[str, Any]] = []
        self.counters: Dict[str, Any] = {}
        self._step_open: Optional[Dict[str, Any]] = None

    def start_step(self, name: str) -> None:
        self._sample_resources(tag=name, phase="start")
        self._step_open = {
            "name": name, "start": time.perf_counter(),
            "mem_start": get_memory_usage_mb(),
            "wall_start": time.time(),
        }

    def end_step(self, extra: Optional[Dict[str, Any]] = None) -> None:
        if not self._step_open:
            return
        s = self._step_open
        elapsed = time.perf_counter() - s["start"]
        mem = get_memory_usage_mb()
        entry = {
            "name": s["name"],
            "duration_s": elapsed,
            "mem_start_mb": s["mem_start"],
            "mem_end_mb": mem,
            "mem_delta_mb": mem - s["mem_start"],
            "wall_clock": datetime.now().strftime("%H:%M:%S"),
            "elapsed_total_s": time.time() - self.start_wall,
        }
        if extra:
            entry["extra"] = extra
        self.steps.append(entry)
        self._sample_resources(tag=s["name"], phase="end")
        self._step_open = None

    def _sample_resources(self, tag: str, phase: str = "") -> None:
        self.resources.append({
            "wall_clock": datetime.now().strftime("%H:%M:%S"),
            "elapsed_s": time.time() - self.start_wall,
            "rss_mb": get_memory_usage_mb(),
            "threads": getattr(torch, "get_num_threads", lambda: 1)(),
            "cuda": torch.cuda.is_available(),
            "tag": f"{tag}:{phase}" if phase else tag,
        })

    def set(self, key: str, value: Any) -> None:
        self.counters[key] = value

    def add(self, key: str, value: int = 1) -> None:
        self.counters[key] = self.counters.get(key, 0) + value

    def step_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.steps)

    def resource_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.resources)

    def summary(self) -> Dict[str, Any]:
        df = self.step_df()
        total = float(df["duration_s"].sum()) if not df.empty else 0.0
        peak = max((r["rss_mb"] for r in self.resources), default=get_memory_usage_mb())
        return {
            "run_id": self.run_id,
            "total_duration_s": total,
            "wall_clock_s": time.time() - self.start_wall,
            "n_steps": len(self.steps),
            "peak_memory_mb": peak,
            "final_memory_mb": get_memory_usage_mb(),
            "counters": dict(self.counters),
            "function_timings": PerformanceMonitor.get_report(),
        }

    def save_log(self, folder: Optional[str] = None) -> str:
        folder = folder or os.path.join(SCRIPT_DIR, "metrics_logs")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"run_metrics_{self.run_id}.json")
        payload = {
            "summary": self.summary(),
            "steps": self.steps,
            "resources": self.resources,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
        return path

def get_metrics_logger() -> RunMetricsLogger:
    if "metrics_logger" not in st.session_state:
        st.session_state.metrics_logger = RunMetricsLogger()
    return st.session_state.metrics_logger

def render_live_metrics_panel(metrics: RunMetricsLogger, container) -> None:
    with container.container():
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Steps completed", len(metrics.steps))
        c2.metric("Total time", f"{time.time() - metrics.start_wall:.1f}s")
        c3.metric("Memory (RSS)", f"{get_memory_usage_mb():.0f} MB")
        df = metrics.step_df()
        if not df.empty:
            last = df.iloc[-1]
            c4.metric("Last step", last["name"],
                      delta=f"{last['duration_s']:.2f}s", delta_color="off")
        with st.expander("📋 Live step table", expanded=False):
            if not df.empty:
                st.dataframe(
                    df[["name", "duration_s", "mem_start_mb",
                        "mem_end_mb", "mem_delta_mb", "wall_clock"]],
                    width="stretch",
                )
        rdf = metrics.resource_df()
        if len(rdf) > 1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=rdf["elapsed_s"], y=rdf["rss_mb"],
                mode="lines+markers", name="RSS Memory",
                text=rdf["tag"], hovertemplate=(
                    "<b>%{text}</b><br>Elapsed: %{x:.1f}s<br>Memory: %{y:.0f} MB"
                    "<extra></extra>"
                ),
            ))
            fig.update_layout(
                height=220, margin=dict(l=10, r=10, t=30, b=10),
                title="Memory timeline", xaxis_title="Elapsed (s)",
                yaxis_title="MB",
            )
            st.plotly_chart(fig, width="stretch")

def render_metrics_dashboard(metrics: RunMetricsLogger) -> None:
    if not metrics.steps:
        st.info("No metrics recorded yet — run an analysis first.")
        return
    df = metrics.step_df()
    rdf = metrics.resource_df()
    total = df["duration_s"].sum()
    peak = rdf["rss_mb"].max() if not rdf.empty else get_memory_usage_mb()

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total runtime", f"{total:.2f} s")
    k2.metric("Wall clock", f"{time.time() - metrics.start_wall:.2f} s")
    k3.metric("Peak memory", f"{peak:.1f} MB")
    k4.metric("Steps executed", len(df))
    k5.metric("Avg step time", f"{df['duration_s'].mean():.2f} s")

    st.markdown("### ⏱️ Per-step duration")
    step_fig = px.bar(
        df.sort_values("duration_s", ascending=False),
        x="duration_s", y="name", orientation="h",
        color="duration_s", color_continuous_scale="Turbo",
        text=df["duration_s"].map(lambda v: f"{v:.2f}s"),
    )
    step_fig.update_layout(height=max(300, 25 * len(df)), yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(step_fig, width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        pie = px.pie(df, names="name", values="duration_s", hole=0.45,
                     title="Share of total runtime")
        st.plotly_chart(pie, width="stretch")
    with col_b:
        mem_fig = go.Figure()
        mem_fig.add_trace(go.Bar(x=df["name"], y=df["mem_start_mb"],
                                 name="Mem start", marker_color="#3b82f6"))
        mem_fig.add_trace(go.Bar(x=df["name"], y=df["mem_end_mb"],
                                 name="Mem end", marker_color="#ef4444"))
        mem_fig.update_layout(title="Memory before/after each step (MB)",
                              barmode="group", xaxis_tickangle=-45)
        st.plotly_chart(mem_fig, width="stretch")

    if len(rdf) > 1:
        st.markdown("### 💾 Resource timeline")
        timeline = go.Figure()
        timeline.add_trace(go.Scatter(
            x=rdf["elapsed_s"], y=rdf["rss_mb"], mode="lines+markers",
            name="RSS", text=rdf["tag"],
            hovertemplate="<b>%{text}</b><br>%{x:.1f}s — %{y:.0f} MB<extra></extra>",
        ))
        timeline.update_layout(xaxis_title="Elapsed (s)", yaxis_title="MB", height=280)
        st.plotly_chart(timeline, width="stretch")

    st.markdown("### 🔢 Numeric step log")
    st.dataframe(df, width="stretch")
    with st.expander("Raw resource samples"):
        st.dataframe(rdf, width="stretch")

    st.markdown("### 🧮 Pipeline counters")
    if metrics.counters:
        counter_df = pd.DataFrame(
            list(metrics.counters.items()), columns=["Counter", "Value"]
        )
        st.dataframe(counter_df, width="stretch")
    else:
        st.info("No counters recorded.")

    with st.expander("⚙️ Function-level timings (PerformanceMonitor)"):
        st.code(PerformanceMonitor.get_report() or "No timing data.", language="text")

    st.markdown("### 📥 Save log")
    if st.button("💾 Write metrics log to disk"):
        path = metrics.save_log()
        st.success(f"Log saved to `{path}`")
    json_str = json.dumps(
        {"summary": metrics.summary(), "steps": metrics.steps,
         "resources": metrics.resources},
        indent=2, default=str,
    )
    st.download_button("⬇️ Download metrics JSON", json_str.encode("utf-8"),
                       file_name=f"run_metrics_{metrics.run_id}.json",
                       mime="application/json")

def timed(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        func_name = func.__qualname__
        PerformanceMonitor._timings[func_name] = (
            PerformanceMonitor._timings.get(func_name, 0) + elapsed
        )
        PerformanceMonitor._call_counts[func_name] = (
            PerformanceMonitor._call_counts.get(func_name, 0) + 1
        )
        return result
    return wrapper


# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Laser-Microstructure Interaction Concept Graph v7.7 + Composite Pass 0",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================================
# PATHS & DIRECTORIES
# ============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_METADATA_DIR = os.path.join(SCRIPT_DIR, "json_metadatabase")
os.makedirs(JSON_METADATA_DIR, exist_ok=True)


# ============================================================================
# WIDGET SESSION-STATE DEFAULTS  (v6.2 FIX)
# ----------------------------------------------------------------------------
# Streamlit forbids writing to st.session_state[K] AFTER a widget with key=K has
# been rendered during the same script run. The old code violated this rule in
# several panels (notably `mt_cmap` and `qdwa_cmap`).
#
# The fix: seed every widget-backed key here, ONCE, BEFORE any widget is
# created. `init_widget_defaults()` is called at the very top of `main()`.
# ============================================================================
_MT_WIDGET_DEFAULTS: Dict[str, Any] = {
    # --- Microtransformer #2 chart customization ---
    "mt_cmap": "viridis",
    "mt_font_family": "Inter, Segoe UI, Roboto, sans-serif",
    "mt_font_size": 11,
    "mt_title_size": 15,
    "mt_cbar_len": 0.8,
    "mt_cbar_thick": 14,
    "mt_cbar_title": "Weight",
    "mt_show_grid": False,
    "mt_seed": 42,

    # --- Microtransformer #2 postprocessing panel ---
    "mt_post_cmap": "viridis",
    "mt_post_cmap_reverse": False,
    "mt_post_font_size": 11,
    "mt_post_title_size": 15,
    "mt_post_sankey_pad": 15,
    "mt_post_sankey_opacity": 0.4,
    "mt_post_bar_text_pos": "outside",
    "mt_post_bar_text_size": 12,

    # --- QDWA customization ---
    "qdwa_cmap": "viridis",
    "qdwa_cmap_reverse": False,
    "qdwa_post_font_size": 11,
    "qdwa_post_title_size": 15,
    "qdwa_post_font_family": "Inter, Segoe UI, Roboto, sans-serif",
    "qdwa_post_sankey_pad": 20,
    "qdwa_post_sankey_thick": 25,
    "qdwa_post_sankey_opacity": 0.4,
    "qdwa_post_bar_text_pos": "outside",
    "qdwa_post_bar_text_size": 10,

    # --- v6.3.5: Hybrid physics similarity α (categorical weight) ---
    "qdwa_sim_alpha": 0.4,

    # --- v6.3.7: QDWA bar chart major-marker padding (% of axis range) ---
    "qdwa_major_padding_pct": 6,
}


def init_widget_defaults() -> None:
    """Idempotently seed widget-backed keys in st.session_state.

    MUST be called at the top of ``main()`` — before ``st.sidebar`` and before
    any ``st.tabs()`` or widget inside them is instantiated. Writing to a
    widget-backed key after its widget has rendered raises StreamlitAPIException.
    """
    for _k, _v in _MT_WIDGET_DEFAULTS.items():
        if _k not in st.session_state:
            st.session_state[_k] = _v


# ============================================================================
# COLORMAP REGISTRY (50+)
# ============================================================================
SUPPORTED_COLORMAPS = {
    "viridis": "Viridis", "plasma": "Plasma", "inferno": "Inferno", "magma": "Magma",
    "cividis": "Cividis", "turbo": "Turbo", "jet": "Jet", "rainbow": "Rainbow",
    "hsv": "Hsv", "nipy_spectral": "NipySpectral", "gist_rainbow": "GistRainbow",
    "coolwarm": "Coolwarm", "RdBu": "RdBu", "seismic": "Seismic", "Spectral": "Spectral",
    "tab10": "Set1", "tab20": "Set2", "tab20b": "Set3", "Accent": "Accent",
    "Dark2": "Dark2", "Paired": "Paired", "Pastel1": "Pastel1", "Pastel2": "Pastel2",
    "cubehelix": "Cubehelix", "bone": "Bone", "gray": "Gray", "pink": "Pink",
    "spring": "Spring", "summer": "Summer", "autumn": "Autumn", "winter": "Winter",
    "cool": "Cool", "hot": "Hot", "twilight": "Twilight", "copper": "Copper",
    "YlOrRd": "YlOrRd", "OrRd": "OrRd", "PuRd": "PuRd", "RdPu": "RdPu",
    "BuPu": "BuPu", "GnBu": "GnBu", "YlGnBu": "YlGnBu", "PuBuGn": "PuBuGn",
    "BuGn": "BuGn", "YlGn": "YlGn", "Greys": "Greys", "afmhot": "Afmhot",
    "gist_earth": "GistEarth", "terrain": "Terrain", "ocean": "Ocean",
    "prism": "Prism", "flag": "Flag", "gnuplot": "Gnuplot", "gnuplot2": "Gnuplot2",
    "brg": "BRG", "bwr": "BWR", "cmrmap": "CMRmap",
    "gist_gray": "GistGray", "gist_heat": "GistHeat", "gist_stern": "GistStern",
    "gist_yarg": "GistYarg", "binary": "Binary"
}


def get_colormap_colors(cmap_name: str, n: int) -> List[str]:
    try:
        cmap = matplotlib.colormaps.get_cmap(cmap_name).resampled(n)
        return [matplotlib.colors.to_hex(cmap(i)) for i in range(n)]
    except Exception:
        try:
            cmap = cm.get_cmap(cmap_name, n)
            return [matplotlib.colors.to_hex(cmap(i)) for i in range(n)]
        except Exception:
            try:
                cmap = matplotlib.colormaps.get_cmap("viridis").resampled(n)
            except Exception:
                cmap = cm.get_cmap("viridis", n)
            return [matplotlib.colors.to_hex(cmap(i)) for i in range(n)]


# ============================================================================
# MICROTRANSFORMER CHART STYLING HELPERS
# ============================================================================
def plotly_continuous_scale(cmap_key: str, n: int = 12) -> List[str]:
    """Return a list of n hex colors from a matplotlib colormap."""
    return get_colormap_colors(cmap_key, n)

def apply_mt_chart_style(fig, theme: Dict, is_axial: bool = True):
    """Unify font/background/colorbar for microtransformer charts."""
    fam = st.session_state.get("mt_font_family", "Inter, Segoe UI, Roboto, sans-serif")
    tsize = int(st.session_state.get("mt_font_size", 11))
    fig.update_layout(
        font=dict(family=fam, size=tsize, color=theme["font"]),
        title_font=dict(family=fam, size=int(st.session_state.get("mt_title_size", 15))),
        paper_bgcolor=theme["plotly_paper"], plot_bgcolor=theme["plotly_bg"],
    )
    if is_axial:
        try:
            for ax in (fig.update_xaxes, fig.update_yaxes):
                ax(
                    showgrid=st.session_state.get("mt_show_grid", False),
                    gridcolor=theme["grid_color"],
                    tickfont=dict(family=fam, size=tsize, color=theme["axis_color"]),
                    title_font=dict(family=fam, size=tsize + 1),
                )
        except Exception:
            pass
    try:
        fig.update_layout(
            coloraxis=dict(
                colorbar=dict(
                    title=dict(text=st.session_state.get("mt_cbar_title", "Weight"),
                               font=dict(family=fam, size=tsize + 1, color=theme["font"])),
                    tickfont=dict(family=fam, size=max(8, tsize - 1), color=theme["axis_color"]),
                    thickness=st.session_state.get("mt_cbar_thick", 14),
                    outlinewidth=0,
                    len=st.session_state.get("mt_cbar_len", 0.8),
                )
            )
        )
    except Exception:
        pass
    return fig

def robust_load_file(filepath: Path):
    suffix = filepath.suffix.lower()
    if suffix == '.bib':
        return parse_bibtex_file(filepath)

    text = filepath.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise ValueError(f"File is empty (0 bytes or only whitespace).")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    sanitized = re.sub(r'NaN', 'null', text)
    sanitized = re.sub(r'Infinity', 'null', sanitized)
    sanitized = re.sub(r'-Infinity', 'null', sanitized)
    sanitized = re.sub(r',(\s*[}\]])', r'\1', sanitized)
    try:
        return json.loads(sanitized)
    except json.JSONDecodeError:
        pass

    records = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    if records:
        return records

    try:
        df = pd.read_csv(filepath)
        return df.to_dict(orient="records")
    except Exception:
        pass

    preview = text[:300]
    raise ValueError(
        f"Could not parse {filepath.name}. First 200 chars: {preview[:200]}..."
    )


def parse_bibtex_file(filepath: Path) -> List[Dict]:
    try:
        import bibtexparser
        from bibtexparser.bparser import BibTexParser
        from bibtexparser.customization import convert_to_unicode
        with open(filepath, 'r', encoding='utf-8') as bibfile:
            parser = BibTexParser()
            parser.customization = convert_to_unicode
            bib_database = bibtexparser.load(bibfile, parser=parser)
            records = []
            for entry in bib_database.entries:
                record = {
                    'title': entry.get('title', ''),
                    'abstract': entry.get('abstract', ''),
                    'author': entry.get('author', ''),
                    'year': entry.get('year', ''),
                    'journal': entry.get('journal', entry.get('booktitle', '')),
                    'doi': entry.get('doi', ''),
                    'keywords': entry.get('keywords', ''),
                    'entry_type': entry.get('ENTRYTYPE', ''),
                    'id': entry.get('ID', ''),
                    '_source_file': filepath.name,
                }
                records.append(record)
            return records
    except ImportError:
        st.warning(
            "bibtexparser not installed. Install with: pip install bibtexparser"
        )
        return []
    except Exception as e:
        st.error(f"BibTeX parse error for {filepath.name}: {e}")
        return []


@st.cache_data(show_spinner=False)
def load_all_json_files(directory):
    files = (
        sorted(Path(directory).glob("*.json"))
        + sorted(Path(directory).glob("*.bib"))
        + sorted(Path(directory).glob("*.csv"))
    )
    if not files:
        return []
    loaded = []
    for fp in files:
        try:
            data = robust_load_file(fp)
            if isinstance(data, list):
                loaded.append((str(fp.name), data))
            elif isinstance(data, dict):
                loaded.append((str(fp.name), [data]))
            else:
                loaded.append((str(fp.name), []))
        except Exception as e:
            st.error(f"Error loading `{fp.name}`: {e}")
            try:
                raw_bytes = fp.read_bytes()[:300]
                hex_str = raw_bytes.hex()
                formatted = ' '.join(
                    hex_str[i:i + 2] for i in range(0, len(hex_str), 2)
                )
                st.code(
                    f"Hex preview (first {len(raw_bytes)} bytes):\n{formatted}",
                    language="text",
                )
            except Exception:
                pass
    return loaded


@st.cache_data(show_spinner=False)
def build_master_dataframe(file_records):
    rows = []
    for fname, records in file_records:
        for rec in records:
            if not isinstance(rec, dict):
                continue
            rec = dict(rec)
            rec["_source_file"] = fname
            rows.append(rec)
    if not rows:
        return pd.DataFrame()
    df = pd.json_normalize(rows)
    df = df.replace({
        float("nan"): pd.NA, None: pd.NA, "NaN": pd.NA, "": pd.NA
    })
    year_cols = [c for c in df.columns if 'year' in c.lower()]
    if year_cols:
        df["Year"] = pd.to_numeric(df[year_cols[0]], errors="coerce")
    elif "Year" in df.columns:
        df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    return df


# ============================================================================
# ENHANCED ONTOLOGY & NLP REASONING SYSTEM (LASER-MICROSTRUCTURE DOMAIN)
# ============================================================================
class ConceptType(Enum):
    MATERIAL = "material"
    PROCESS = "process"
    PROPERTY = "property"
    PHENOMENON = "phenomenon"
    METHOD = "method"
    PARAMETER = "parameter"
    MICROSTRUCTURE = "microstructure"
    MODEL = "model"
    GENERAL = "general"


class RelationshipType(Enum):
    SYNONYM = "synonym"
    HYPERNYM = "hypernym"
    HYPONYM = "hyponym"
    CAUSES = "causes"
    RESULTS_IN = "results_in"
    REPRESENTS = "represents"
    INFLUENCES = "influences"
    DEPENDS_ON = "depends_on"
    PART_OF = "part_of"
    HAS_PART = "has_part"
    CO_OCCURS = "co_occurs"
    SEMANTIC = "semantic"
    INFERRED = "inferred"
    BRIDGE = "bridge"
    CONSTRAINS = "constrains"
    MODIFIES = "modifies"
    DETERMINES = "determines"
    SUPPRESSES = "suppresses"
    CORRECTS = "corrects"
    SELECTS = "selects"
    INITIATES = "initiates"
    DRIVES = "drives"
    TRANSITIONS_TO = "transitions_to"
    REPLACES = "replaces"
    TRAINS = "trains"
    OUTPUTS = "outputs"
    LEARNS = "learns"
    CAPTURES = "captures"
    PARALLELIZES = "parallelizes"
    POSITIONS = "positions"
    IDENTIFIES = "identifies"
    FORMS = "forms"
    PROCESSES = "processes"
    STABILIZES = "stabilizes"
    PRESERVES = "preserves"
    GENERATES = "generates"
    COMPOSES = "composes"
    QUALIFIES = "qualifies"
    ENABLES = "enables"
    DISCOVERS = "disovers"
    PRE_TRAINS = "pre_trains"
    GENERALIZES = "generalizes"
    QUERIES = "queries"
    OPTIMIZES = "optimizes"
    VALIDATES = "validates"
    BOUNDS = "bounds"
    QUANTIFIES = "quantifies"
    EVALUATES = "evaluates"
    COMPARES = "compares"
    COMPUTES = "computes"
    MODELS = "models"
    AVERAGES = "averages"
    MAPS = "maps"
    SIMULATES = "simulates"
    DETECTS = "detects"
    INTEGRATES = "integrates"
    COUPLES = "couples"
    UPSCALES = "upscales"
    RESOLVES = "resolves"
    SYNCHRONIZES = "synchronizes"
    CHARACTERIZES = "characterizes"
    DECOMPOSES = "decomposes"
    DESIGNS = "designs"
    APPROXIMATES = "approximates"
    STRENGTHENS = "strengthens"
    EXPLAINS = "explains"
    INTERPRETS = "interprets"
    GROUPS = "groups"
    VISUALIZES = "visualizes"
    CONSTRUCTS = "constructs"
    FRAMES = "frames"
    ACCELERATES = "accelerates"
    ENFORCES = "enforces"
    CORRELATES = "correlates"


# ============================================================================
# RELATIONSHIP MAPPING FOR MICROTRANSFORMER
# ============================================================================
RELATIONSHIP_TO_IDX = {rel.name: i for i, rel in enumerate(RelationshipType)}
NUM_EDGE_TYPES = len(RelationshipType)

# 32 Specialized Latent Experts for Laser-Microstructure Interaction in Multicomponent Alloys
LASER_EXPERT_LABELS = [
    "Laser Beam Profiles", "Gaussian Beam", "Flat-Top Beam",
    "Ring Beam", "Bessel Beam", "Melt Pool Dynamics",
    "Marangoni Convection", "Thermal Distribution", "Phase Transformation",
    "Phase Field Method", "Order Parameter Evolution", "Gibbs Free Energy",
    "Interfacial Energy", "Thermal Conductivity", "Absorptivity & Reflectivity",
    "Multicomponent Alloys", "High Entropy Alloys", "Al-based Alloys",
    "Sn-based Alloys", "Intermetallic Compounds", "Cu6Sn5 Growth",
    "Ti3Au Formation", "Powder Bed Characteristics", "Particle Size Distribution",
    "Selective Laser Melting", "Laser Powder Bed Fusion", "Spatter Formation",
    "Porosity Evolution", "Defect Evolution Rate", "Microstructure Evolution",
    "Physics-Informed Digital Twins", "Process-Structure-Property"
]

# ============================================================================
# v6.3 — HARDCODED NUMERICAL MODELS PHYSICS DATABASE (Configs. A–F)
# ----------------------------------------------------------------------------
# Canonical physics for the six numerical configurations from the manuscript, layered
# on top of the existing JSON ground-truth (abstracts, BibTeX, CSV) in
# `json_metadatabase/`.  These values are the *certain* knowledge baked into
# the app; the user can attach an additional `model_physics_overrides.json`
# via the sidebar uploader to extend or override any of these at runtime.
#
# Layout: 3 geometries × 2 S/L ratios = 6 configurations.
#   * Horizontal layering  (Configs. A, D)
#   * Vertical stripes     (Configs. B, E)
#   * Random inclusions    (Configs. C, F)
# S/L ratios: 4:1 (high-solid, Configs. A–C) and 1:1 (balanced, Configs. D–F).
#
# All values are in SI-friendly units; Joule densities are J/m^3, stress in
# MPa, length in micrometres, current density in mA/cm^2, concentration in
# mol/L, overpotential in mV.
# ============================================================================
# v6.5 — BASE_CONFIG_NAMES is the hardcoded baseline.  Users can extend this
# at runtime via `model_physics_overrides.json` (sidebar uploader); the union
# of baseline + user-defined names is returned by `get_dynamic_config_names()`.
BASE_CONFIG_NAMES: List[str] = ["Config. A", "Config. B", "Config. C",
                                "Config. D", "Config. E", "Config. F"]

# Backward-compat alias: legacy code references `NUMERICAL_CONFIG_NAMES`.
NUMERICAL_CONFIG_NAMES: List[str] = BASE_CONFIG_NAMES

# ============================================================================
# v6.3.1 — GLOBAL MATERIAL PROPERTIES & SIMULATION PARAMETERS
# ----------------------------------------------------------------------------
# Thermophysical properties for multicomponent laser-AM systems.  These values
# are SHARED across all 6 baseline models; each model's per-configuration dict below
# references them for convenience, but the authoritative source is this dict.
#
# v6.5 CLEANUP: The previous comment block cited Li-ion battery references
# (Li metal Young's modulus, LiPF6 electrolyte, LLZO solid electrolyte,
# mobility coefficients M_e/M_s, conductivities σ_e/σ_φ/σ_s, concentrations
# c_s_eq/c_0_eq).  None of those quantities appear in the dict below — the
# dict contains only laser-AM thermophysical properties (thermal conductivity,
# specific heat, density, latent heat, surface tension, Marangoni coefficient)
# for Al-Si-Mg / Sn-Ag-Cu / HEA systems.  The stale references have been
# removed to prevent misinterpretation.
#
# Representative sources for the laser-AM values below:
#   * Al-Si-Mg:  ASM Handbook Vol. 2 / Mills (2002) recommended values
#   * Sn-Ag-Cu: NIST database / Siewert (2002) for lead-free solder alloys
#   * HEA:      Tsai & Yeh (2019) high-entropy alloys textbook
# ============================================================================
GLOBAL_MATERIAL_PROPERTIES: Dict[str, Any] = {
    "thermal_conductivity_al_simg": 150.0, "thermal_conductivity_sn_ag_cu": 60.0, "thermal_conductivity_hea": 25.0,
    "specific_heat_al_simg": 900.0, "specific_heat_sn_ag_cu": 250.0, "specific_heat_hea": 450.0,
    "density_al_simg": 2700.0, "density_sn_ag_cu": 7400.0, "density_hea": 8000.0,
    "latent_heat_al_simg": 3.9e5, "latent_heat_sn_ag_cu": 6.0e4, "latent_heat_hea": 2.8e5,
    "surface_tension_al_simg": 0.9, "surface_tension_sn_ag_cu": 0.5, "surface_tension_hea": 1.8,
    "marangoni_coefficient_al": -0.0003, "marangoni_coefficient_sn": -0.0001, "marangoni_coefficient_hea": -0.0005,
}

GLOBAL_SIMULATION_PARAMETERS: Dict[str, Any] = {
    "domain_size_x_um": 500.0, "domain_size_y_um": 200.0, "domain_size_z_um": 100.0,
    "grid_spacing_um": 1.0, "time_step_us": 1.0,
    "laser_power_w": 200.0, "scan_speed_mm_s": 800.0, "beam_radius_um": 50.0,
    "absorptivity": 0.35, "ambient_temperature_k": 300.0, "convection_coefficient_w_m2k": 20.0,
}

# ============================================================================
# v6.3.1 / v6.5 — PER-MODEL PHYSICS (laser-AM phase-field instances)
# ----------------------------------------------------------------------------
# Six canonical laser-AM configurations spanning 3 beam profiles × 3 material
# systems × 2 states (solid substrate / powder bed).  These are the BASELINE
# configs; additional configurations (Config. G, H, ...) can be added at runtime via the
# sidebar `model_physics_overrides.json` uploader and are discovered
# automatically by `get_dynamic_config_names()`.
#
# v6.5 CLEANUP: The previous comment block referenced "solid-electrolyte
# boundary layer" and "alternating electrolyte layers" — that was stale Li-ion
# battery terminology from a repurposed codebase.  The actual models describe
# laser beam profiles on multicomponent alloy substrates/powder beds.  The
# stale manuscript-specific metrics (microstructure length %, time to max,
# area fraction, von Mises stress) that did not appear in the dict have been
# removed; only the fields actually present in each model's dict are shown.
# ============================================================================
NUMERICAL_CONFIGS_PHYSICS: Dict[str, Dict[str, Any]] = {
    "Config. A": {
        "beam_profile": "Gaussian", "material_system": "Al-Si-Mg", "state": "Solid",
        "laser_power_w": 250.0, "scan_speed_mm_s": 1200.0,
        "melt_pool_depth_um": 104.0, "imc_thickness_um": 0.0,
        "spatter_risk": "Low", "porosity_risk": "Low",
        "description": "Config. A: Gaussian beam on solid Al-Si-Mg (SLM); illustrative reported-condition depth ~104 µm. Validate against source conditions.",
    },
    "Config. B": {
        "beam_profile": "Flat-Top", "material_system": "Al-Si-Mg", "state": "Solid",
        "laser_power_w": 350.0, "scan_speed_mm_s": 800.0,
        "melt_pool_depth_um": 128.0, "imc_thickness_um": 0.0,
        "spatter_risk": "Low", "porosity_risk": "Low",
        "description": "Config. B: Flat-Top beam on solid Al-Si-Mg; illustrative depth ~128 µm. Validate beam size, absorptivity and boundary conditions.",
    },
    "Config. C": {
        "beam_profile": "Gaussian", "material_system": "Sn-Ag-Cu", "state": "Solid",
        "laser_power_w": 50.0, "scan_speed_mm_s": 1.5,
        "melt_pool_depth_um": 200.0, "imc_thickness_um": 4.55,
        "spatter_risk": "Low", "porosity_risk": "Medium",
        "description": "Config. C: Sn-Ag-Cu laser soldering; 50 W at 1.5 mm/s and ~4.55 µm IMC are literature-condition examples, not transferable LPBF predictions.",
    },
    "Config. D": {
        "beam_profile": "Ring", "material_system": "Sn-Ag-Cu", "state": "Solid",
        "laser_power_w": 30.0, "scan_speed_mm_s": 3.0,
        "melt_pool_depth_um": 150.0, "imc_thickness_um": 2.0,
        "spatter_risk": "Low", "porosity_risk": "Low",
        "description": "Config. D: Ring beam on Sn-Ag-Cu; illustrative depth/IMC values. Confirm source alloy, spot geometry and thermal history.",
    },
    "Config. E": {
        "beam_profile": "Gaussian", "material_system": "High Entropy Alloy", "state": "Powder",
        "laser_power_w": 300.0, "scan_speed_mm_s": 800.0,
        "melt_pool_depth_um": 150.0, "imc_thickness_um": 0.0,
        "spatter_risk": "High", "porosity_risk": "Medium",
        "description": "Config. E: Gaussian HEA LPBF; representative process-scale values, with risk labels qualitative and alloy/parameter dependent.",
    },
    "Config. F": {
        "beam_profile": "Flat-Top", "material_system": "High Entropy Alloy", "state": "Powder",
        "laser_power_w": 300.0, "scan_speed_mm_s": 1000.0,
        "melt_pool_depth_um": 120.0, "imc_thickness_um": 0.0,
        "spatter_risk": "Medium", "porosity_risk": "Low",
        "description": "Config. F: Flat-Top HEA LPBF; representative values, not a validated defect-free operating window.",
    },
}

# Canonical model-name → ontology concept key mapping (used by the ontology
# builder and the abstract-association pipeline).
CONFIG_TO_CONCEPT_KEY: Dict[str, str] = {
    "Config. A": "config_a",
    "Config. B": "config_b",
    "Config. C": "config_c",
    "Config. D": "config_d",
    "Config. E": "config_e",
    "Config. F": "config_f",
}

# ============================================================================
# v6.7 — CONFIGURATION DISPLAY LAYER (identity)
# ----------------------------------------------------------------------------
# v6.7 REFACTOR: the internal keys ARE the user-facing labels now
# ("Config. A" … "Config. F" everywhere: NUMERICAL_CONFIGS_PHYSICS,
# CONFIG_TO_CONCEPT_KEY, VLM extraction/JSON schemas, similarity matrices,
# ontology wiring).  The old render-time mapping (CONFIG_DISPLAY_NAMES,
# regex-based display_config_text) has been removed; the functions below are
# kept as identity pass-throughs so every existing call site remains valid,
# but they perform no translation.
# ============================================================================

def get_config_display_name(internal_name: str) -> str:
    """Identity — internal key is already the display label ("Config. A")."""
    return internal_name


def display_config_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the column-header rename; values are already Config. X labels."""
    rename = {"Model": "Configuration", "Similar To": "Similar Configuration"}
    return df.rename(columns={c: n for c, n in rename.items() if c in df.columns})


def display_config_text(text: str) -> str:
    """Identity — text already contains the Config. X labels."""
    return text



def display_config_description(internal_name: str, description: str) -> str:
    """Expander title text for one configuration.

    The hardcoded descriptions start with their own key ("Config. A: Gaussian
    beam ..."), which would repeat the label the expander already shows
    ("Config. A — Config. A: ...").  The leading self-label is therefore
    dropped after mapping; a description that does not start with its own
    label is returned mapped but otherwise intact.
    """
    mapped = display_config_text(description)
    label = get_config_display_name(internal_name)
    if mapped.startswith(label + ":"):
        return mapped[len(label) + 1:].lstrip()
    return mapped


def describe_categorical_blocks(categorical: pd.DataFrame) -> str:
    """Caption text for the structural (categorical) similarity panel.

    A 1.0 cell off the diagonal means two configurations share both the beam
    profile and the defect-risk level.  The sentence is derived from the
    matrix at render time, so it stays correct when beam profiles are
    overridden through the sidebar JSON uploader.  (The caption it replaces
    hard-coded the pairs A↔D, B↔E, C↔F, none of which shares a beam profile
    in `NUMERICAL_CONFIGS_PHYSICS`.)
    """
    names = [str(n) for n in categorical.index]

    def _short(internal_name: str) -> str:
        return get_config_display_name(internal_name).replace("Config. ", "", 1)

    pairs, paired = [], set()
    for i, a in enumerate(names):
        for j in range(i + 1, len(names)):
            if float(categorical.iloc[i, j]) >= 0.999:
                pairs.append(f"{_short(a)}↔{_short(names[j])}")
                paired.update((a, names[j]))
    if not pairs:
        return ("No two configurations share both beam profile and defect-risk "
                "level, so the center panel has no 1.0 cell off the diagonal.")
    text = ("The 1.0 cells of the center panel mark configurations that share "
            f"both beam profile and defect-risk level (here {', '.join(pairs)}).")
    singletons = [get_config_display_name(n) for n in names if n not in paired]
    if singletons:
        if len(singletons) > 1:
            listing = ", ".join(singletons[:-1]) + " and " + singletons[-1]
        else:
            listing = singletons[0]
        verb = "have" if len(singletons) > 1 else "has"
        text += f" {listing} {verb} no exact categorical partner."
    return text


def display_hierarchy_label(concept_key: str, style: str = "arrow") -> str:
    """Render-only form of get_hierarchy_label() for the concept-graph nodes.

    Maps the configuration keys and the pillar label of the configurations
    ("Computational Models -> Config. A" becomes "Configurations -> Config. A").
    The parent labels in _HIERARCHY_PARENTS themselves are unchanged.
    """
    label = display_config_text(get_hierarchy_label(concept_key, style))
    return label.replace("Configurations", "Configurations")


def display_qdwa_category(category: str) -> str:
    """Render-only long name of a QDWA category key, taken from
    CATEGORY_DISPLAY (the eight-pillar gauge) so every part of the QDWA tab
    spells the pillars the same way.  QDWA keys are Title_Case while
    CATEGORY_DISPLAY is keyed in lower case, so the key is lower-cased for the
    lookup only; unknown keys fall back to a title-cased key.  QDWA_CATEGORIES,
    CATEGORY_COLORS and the weight DataFrame keep their internal keys."""
    return CATEGORY_DISPLAY.get(str(category).lower(), str(category).replace("_", " ").title())


# Geometry type → ontology concept key (v6.3.1 — updated to match manuscript
# figure caption terminology).
GEOMETRY_TO_CONCEPT_KEY: Dict[str, str] = {
    "gaussian_beam": "gaussian_beam", "flat_top_beam": "flat_top_beam",
    "ring_bessel_beam": "ring_bessel_beam",
}

# Physics field → ontology concept it constrains/determines (used to wire
# causal edges from each Model node into the existing ontology graph).
# v6.3.1: Updated to match the corrected field names from the manuscript.
PHYSICS_FIELD_TO_CONCEPT: Dict[str, str] = {
    "beam_profile": "beam_profile_configuration", "material_system": "material_composition",
    "state": "material_state", "laser_power_w": "laser_irradiance",
    "scan_speed_mm_s": "scan_speed", "melt_pool_depth_um": "melt_pool_depth",
    "imc_thickness_um": "imc_thickness", "spatter_risk": "spatter_formation",
    "porosity_risk": "porosity_formation",
}


def get_dynamic_config_names() -> List[str]:
    """v6.5: Union of hardcoded baseline + user-uploaded overrides, sorted.

    Returns model names in a stable order: baseline A–F first (by length then
    name), then any user-defined names (Model G, Model H, Config. Custom-1, …).
    This is the single source of truth for "how many models exist" — every
    visualization loop, ontology builder, and similarity matrix should call
    this instead of reading `NUMERICAL_CONFIG_NAMES` directly.
    """
    overrides = (st.session_state.get("model_physics_overrides", {})
                 if hasattr(st, "session_state") else {})
    all_names = set(BASE_CONFIG_NAMES) | set(overrides.keys())
    # Sort: lexicographic by length then name (Config. A < ... < Config. F < Model G < Config. Custom)
    return sorted(list(all_names), key=lambda x: (len(x), x))


def get_config_physics(model_name: str) -> Dict[str, Any]:
    """Return the physics dict for a model, merging hardcoded defaults with
    any user-uploaded overrides stored in `st.session_state['model_physics_overrides']`.

    v6.5: For brand-new configs (e.g. Config. G) not in `NUMERICAL_CONFIGS_PHYSICS`,
    initializes from a generic template so the radar chart / similarity matrix
    / ontology all have well-formed fields to work with.
    """
    if model_name in NUMERICAL_CONFIGS_PHYSICS:
        base = dict(NUMERICAL_CONFIGS_PHYSICS[model_name])
    else:
        # Generic template for user-defined models
        base = {
            "beam_profile": "Custom",
            "material_system": "Custom Alloy",
            "state": "Solid",
            "laser_power_w": 0.0,
            "scan_speed_mm_s": 0.0,
            "melt_pool_depth_um": 0.0,
            "imc_thickness_um": 0.0,
            "spatter_risk": "Unknown",
            "porosity_risk": "Unknown",
            "n_components": 2,
            "m_phases": 2,
            "description": f"User-defined configuration: {model_name}",
        }
    overrides = (st.session_state.get("model_physics_overrides", {})
                 if hasattr(st, "session_state") else {})
    if model_name in overrides:
        base.update(overrides[model_name])
    return base


def get_all_config_physics() -> Dict[str, Dict[str, Any]]:
    """Return physics for ALL models (baseline + dynamic user-defined)."""
    return {name: get_config_physics(name) for name in get_dynamic_config_names()}


def config_physics_to_text(model_name: str) -> str:
    """Flatten a model's physics dict into a single text blob for embedding.
    Used by `associate_configs_with_abstracts` to compute model↔abstract similarity."""
    p = get_config_physics(model_name)
    parts = [model_name, p.get("description", "")]
    for k, v in p.items():
        if k == "description":
            continue
        if isinstance(v, bool):
            parts.append(f"{k}: {v}")
        elif isinstance(v, (int, float)):
            parts.append(f"{k}: {v}")
        else:
            parts.append(f"{k}: {v}")
    return ". ".join(parts)


# ============================================================================
# v6.5 — GENERIC PHASE-FIELD EQUATION ENGINE (n components, m phases)
# ----------------------------------------------------------------------------
# Project-generic formulations.  The equations are templates that expand /
# contract based on the user-chosen n (number of components) and m (number of
# phases).  No author names; the equations are the standard multiphase-field
# framework used across the laser-AM / phase-field community.
# ============================================================================
def generate_pf_equations(n_components: int, m_phases: int) -> Dict[str, Dict[str, str]]:
    """Generate the full PDE set for an n-component, m-phase system.

    Returns a dict mapping equation-name → {latex, caption, domain}.  The
    caller (`render_equations_panel`) groups by domain and renders each group
    in an expander.
    """
    n_indep = max(1, n_components - 1)
    comp_list = [f"c_{{{i}}}" for i in range(1, n_indep + 1)]
    comp_rhs = r",\,".join(comp_list)
    eta_list = [rf"\eta_{{{i}}}" for i in range(1, m_phases + 1)]
    eta_rhs = r",\,".join(eta_list)

    return {
        "cahn_hilliard_system": {
            "latex": (rf"\frac{{\partial c_\alpha}}{{\partial t}} = "
                      rf"\nabla\cdot\left[\sum_i h_i M_i(T)\nabla"
                      rf"\frac{{\delta f_{{bulk}}}}{{\delta c_\alpha}}\right] "
                      rf"- \vec{{u}}\cdot\nabla c_\alpha, \quad "
                      rf"\alpha \in \{{{comp_rhs}\}}"),
            "caption": (f"{n_indep} independent Cahn-Hilliard equations "
                        f"(one per independent component)"),
            "domain": "diffusion",
        },
        "allen_cahn_system": {
            "latex": (rf"\frac{{\partial \eta_i}}{{\partial t}} = "
                      rf"-L_i(\eta)\left(\frac{{\partial f_{{bulk}}}}"
                      rf"{{\partial \eta_i}} - \nabla\cdot"
                      rf"\frac{{\partial f_{{int}}}}{{\partial \nabla\eta_i}}"
                      rf"\right), \quad i \in \{{{eta_rhs}\}}"),
            "caption": f"{m_phases} Allen-Cahn equations (one per phase)",
            "domain": "phase_evolution",
        },
        "heat_transfer": {
            "latex": (r"\rho\langle T\rangle C_p\langle T\rangle"
                      r"\left(\frac{\partial T}{\partial t} + "
                      r"\vec{u}\cdot\nabla T\right) = "
                      r"\nabla\cdot(k_{th}\nabla T) + Q_{laser}"),
            "caption": "Non-isothermal heat equation with generic laser source",
            "domain": "thermal",
        },
        "generic_laser_source": {
            "latex": (r"Q_L(\mathbf{x},t) = A_{abs}\,P(t)\,"
                      r"S_{\Lambda}(\mathbf{x}_{\parallel}-\mathbf{x}_s(t))\,"
                      r"D(z;\ell_{dep})"),
            "caption": ("Generic moving laser source: $S_\\Lambda$ is the "
                        "beam-profile kernel (Gaussian / Flat-Top / Ring / "
                        "Bessel / Custom)"),
            "domain": "laser",
        },
        "navier_stokes": {
            "latex": (r"\rho\left(\frac{\partial \vec{u}}{\partial t} + "
                      r"\vec{u}\cdot\nabla\vec{u}\right) = -\nabla p + "
                      r"\mu\nabla^2\vec{u} + \vec{F}_{boussinesq}"),
            "caption": "Incompressible melt-pool flow (active only where eta_LIQUID > 0)",
            "domain": "fluid_flow",
        },
        "total_free_energy": {
            "latex": (r"F_{total} = \int_V\left(\sum_i h_i f_i^{bulk}"
                      r"(c^i, T) + m f_{barrier} + \frac{\kappa}{2}"
                      r"\sum_i|\nabla\eta_i|^2\right)dV"),
            "caption": "Total free energy functional coupling bulk + interfacial contributions",
            "domain": "thermodynamics",
        },
        "phase_fraction_interpolation": {
            "latex": r"h_a(\eta) = \frac{\eta_a^2}{\sum_{b=1}^{q}\eta_b^2 + \epsilon}",
            "caption": f"Thermodynamically-consistent interpolation (q = {m_phases})",
            "domain": "phase_field",
        },
        "property_interpolation": {
            "latex": r"\Psi(\mathbf{x},t) = \sum_{a=1}^{q} h_a\,\Psi_a(\mathbf{c}^{a},T)",
            "caption": "Phase- and composition-dependent property interpolation",
            "domain": "materials",
        },
        "lewis_number": {
            "latex": r"Le_\alpha = \frac{k_{th}}{\rho C_p D_\alpha}",
            "caption": "Lewis number - ratio of thermal to chemical diffusivity",
            "domain": "diffusion_kinetics",
        },
    }


def render_equations_panel(n: int, m: int) -> None:
    """Render the equation registry for the chosen n, m, grouped by domain."""
    eqs = generate_pf_equations(n, m)
    domain_labels = {
        "thermodynamics":     "Thermodynamics",
        "phase_evolution":    "Phase Evolution",
        "phase_field":        "Phase-Field Interpolation",
        "diffusion":          "Chemical Diffusion",
        "diffusion_kinetics": "Diffusion Kinetics",
        "fluid_flow":         "Fluid Flow",
        "thermal":            "Thermal",
        "laser":              "Laser Source",
        "materials":          "Material Properties",
    }
    domains: Dict[str, List[Tuple[str, Dict]]] = {}
    for eq_name, eq_data in eqs.items():
        domains.setdefault(eq_data["domain"], []).append((eq_name, eq_data))

    for domain, eqs_in_domain in domains.items():
        with st.expander(domain_labels.get(domain, domain.title()), expanded=False):
            for eq_name, eq_data in eqs_in_domain:
                st.markdown(f"**{eq_name.replace('_', ' ').title()}**")
                st.latex(eq_data["latex"])
                st.caption(eq_data["caption"])


# ============================================================================
# v6.5 — FFT MECHANICAL SOLVER (Numba JIT, project-generic)
# ----------------------------------------------------------------------------
# Solves div(sigma) = 0 for heterogeneous microstructures via FFT-based
# Green's function convolution.  Returns elastic energy density E_mech(x)
# that feeds back into the phase-field bulk free energy as an additional
# driving force.  The solver is 2D plane-strain; extension to 3D is
# straightforward but requires 3D FFTs and a 3D Green's function tensor.
# ============================================================================
@njit(cache=True, parallel=True)
def _compute_eigenstrain_2d(c_field, vegard_coeffs, c_ref):
    """Eigenstrain field from composition via Vegard's law (isotropic)."""
    n_comp, Ny, Nx = c_field.shape
    eigenstrain = np.zeros((2, 2, Ny, Nx), dtype=np.float64)
    for y in prange(Ny):
        for x in range(Nx):
            trace = 0.0
            for alpha in range(n_comp):
                trace += vegard_coeffs[alpha] * (c_field[alpha, y, x] - c_ref[alpha])
            eigenstrain[0, 0, y, x] = trace / 2.0
            eigenstrain[1, 1, y, x] = trace / 2.0
    return eigenstrain


@njit(cache=True, parallel=True)
def _compute_stiffness_field_2d(eta_field, phase_stiffness):
    """Spatially-varying stiffness from phase-field interpolation."""
    m_phases, Ny, Nx = eta_field.shape
    C_field = np.zeros((2, 2, 2, 2, Ny, Nx), dtype=np.float64)
    for y in prange(Ny):
        for x in range(Nx):
            denom = 0.0
            for a in range(m_phases):
                denom += eta_field[a, y, x] ** 2
            denom = max(denom, 1e-12)
            for a in range(m_phases):
                h_a = (eta_field[a, y, x] ** 2) / denom
                for i in range(2):
                    for j in range(2):
                        for k in range(2):
                            for l in range(2):
                                C_field[i, j, k, l, y, x] += (
                                    h_a * phase_stiffness[a, i, j, k, l])
    return C_field


@njit(cache=True)
def _contract_stress(C_field, strain_field, eigenstrain_field):
    """Stress sigma = C : (eps - eps*) pointwise."""
    _, _, _, _, Ny, Nx = C_field.shape
    stress = np.zeros((2, 2, Ny, Nx), dtype=np.float64)
    for y in range(Ny):
        for x in range(Nx):
            for i in range(2):
                for j in range(2):
                    s = 0.0
                    for k in range(2):
                        for l in range(2):
                            eff = (strain_field[k, l, y, x]
                                   - eigenstrain_field[k, l, y, x])
                            s += C_field[i, j, k, l, y, x] * eff
                    stress[i, j, y, x] = s
    return stress


@njit(cache=True, parallel=True)
def _elastic_energy_density(stress_field, strain_field, eigenstrain_field):
    """E_mech = 0.5 * sigma : (eps - eps*) pointwise.

    stress_field, strain_field, and eigenstrain_field all have shape
    (2, 2, Ny, Nx) — a 2nd-order tensor field over a 2-D grid.
    """
    # FIX (v6.5.1): stress_field is 4-D (2,2,Ny,Nx); the old code
    # `_, Ny, Nx = stress_field.shape` unpacked 3 values from a 4-tuple,
    # which Numba's static type inference rejects at compile time.
    if stress_field.ndim != 4:
        raise ValueError(
            "Expected 4-D stress_field (2,2,Ny,Nx), got %d-D" % stress_field.ndim
        )
    _, _, Ny, Nx = stress_field.shape
    E_mech = np.zeros((Ny, Nx), dtype=np.float64)
    for y in prange(Ny):
        for x in range(Nx):
            e = 0.0
            for i in range(2):
                for j in range(2):
                    eff = (strain_field[i, j, y, x]
                           - eigenstrain_field[i, j, y, x])
                    e += stress_field[i, j, y, x] * eff
            E_mech[y, x] = 0.5 * e
    return E_mech


class FFTMechanicalSolver:
    """Lightweight FFT-based mechanical equilibrium solver (2D plane strain).

    Solves div(sigma) = 0 via iterative FFT convolution with the Green's
    function of the reference medium.  The heterogeneous stiffness field is
    interpolated from the phase-field order parameters.  The eigenstrain
    (stress-free transformation strain) is computed from composition via
    Vegard's law.

    Parameters
    ----------
    grid_size : Tuple[int, int]
        (Ny, Nx) of the simulation domain.
    reference_stiffness : float
        Young's modulus of the homogeneous reference medium (Pa).
    """

    def __init__(self, grid_size: Tuple[int, int] = (256, 256),
                 reference_stiffness: float = 100e9):
        self.Ny, self.Nx = grid_size
        self.C_ref = reference_stiffness
        self._green_func: Optional[np.ndarray] = None
        self._cache: Dict[str, Dict[str, np.ndarray]] = {}

    def _build_green_function(self) -> np.ndarray:
        if self._green_func is not None:
            return self._green_func
        ky = fftfreq(self.Ny, d=1.0 / self.Ny)
        kx = fftfreq(self.Nx, d=1.0 / self.Nx)
        KY, KX = np.meshgrid(ky, kx, indexing='ij')
        k2 = KY ** 2 + KX ** 2
        k2[0, 0] = 1.0  # avoid division by zero at DC
        green = np.zeros((2, 2, 2, 2, self.Ny, self.Nx), dtype=np.complex128)
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    for l in range(2):
                        ki = KY if i == 0 else KX
                        kj = KY if j == 0 else KX
                        kk = KY if k == 0 else KX
                        kl = KY if l == 0 else KX
                        term = np.zeros_like(k2, dtype=np.complex128)
                        if j == l:
                            term += ki * kk
                        if i == l:
                            term += kj * kk
                        if j == k:
                            term += ki * kl
                        if i == k:
                            term += kj * kl
                        green[i, j, k, l] = term / (2.0 * self.C_ref * k2)
        self._green_func = green
        return green

    def solve(self, c_field: np.ndarray, eta_field: np.ndarray,
              vegard_coeffs: np.ndarray, c_ref: np.ndarray,
              phase_stiffness: np.ndarray) -> Dict[str, np.ndarray]:
        """Run the FFT mechanical equilibrium solve.

        Parameters
        ----------
        c_field : ndarray, shape (n_comp, Ny, Nx)
            Composition fields for each component.
        eta_field : ndarray, shape (m_phases, Ny, Nx)
            Phase-field order parameters.
        vegard_coeffs : ndarray, shape (n_comp,)
            Vegard's law coefficients (lattice strain per unit composition).
        c_ref : ndarray, shape (n_comp,)
            Reference composition for eigenstrain = 0.
        phase_stiffness : ndarray, shape (m_phases, 2, 2, 2, 2)
            Isotropic stiffness tensor for each phase (Pa).

        Returns
        -------
        dict with keys: eigenstrain, stiffness_field, stress, elastic_energy,
                        strain, cache_key
        """
        cache_key = hashlib.md5(
            c_field.tobytes() + eta_field.tobytes()
            + vegard_coeffs.tobytes() + c_ref.tobytes()
        ).hexdigest()[:12]
        if cache_key in self._cache:
            return self._cache[cache_key]

        # Resize inputs if grid mismatch
        if c_field.shape[1:] != (self.Ny, self.Nx):
            from scipy.ndimage import zoom
            zy = self.Ny / c_field.shape[1]
            zx = self.Nx / c_field.shape[2]
            c_field = zoom(c_field, (1, zy, zx), order=1)
        if eta_field.shape[1:] != (self.Ny, self.Nx):
            from scipy.ndimage import zoom
            zy = self.Ny / eta_field.shape[1]
            zx = self.Nx / eta_field.shape[2]
            eta_field = zoom(eta_field, (1, zy, zx), order=1)

        eigenstrain = _compute_eigenstrain_2d(c_field, vegard_coeffs, c_ref)
        C_field = _compute_stiffness_field_2d(eta_field, phase_stiffness)
        strain = np.zeros_like(eigenstrain)
        green = self._build_green_function()

        # Fixed-point iteration (20 steps is sufficient for moderate contrast)
        for _ in range(20):
            stress = _contract_stress(C_field, strain, eigenstrain)
            stress_hat = np.zeros((2, 2, self.Ny, self.Nx), dtype=np.complex128)
            for i in range(2):
                for j in range(2):
                    stress_hat[i, j] = fft2(stress[i, j])
            delta_strain_hat = np.zeros_like(stress_hat)
            for i in range(2):
                for j in range(2):
                    for k in range(2):
                        for l in range(2):
                            delta_strain_hat[i, j] += (
                                green[i, j, k, l] * stress_hat[k, l])
            for i in range(2):
                for j in range(2):
                    strain[i, j] -= np.real(ifft2(delta_strain_hat[i, j]))

        stress = _contract_stress(C_field, strain, eigenstrain)
        E_mech = _elastic_energy_density(stress, strain, eigenstrain)

        result = {
            "eigenstrain": eigenstrain,
            "stiffness_field": C_field,
            "stress": stress,
            "elastic_energy": E_mech,
            "strain": strain,
            "cache_key": cache_key,
        }
        if len(self._cache) > 10:
            del self._cache[next(iter(self._cache))]
        self._cache[cache_key] = result
        return result


@st.cache_resource(show_spinner=False)
def get_fft_solver(grid_size: Tuple[int, int] = (256, 256)) -> FFTMechanicalSolver:
    """Cached singleton FFT solver instance."""
    return FFTMechanicalSolver(grid_size=grid_size)


# ============================================================================
# v6.5 — QWEN 30B FFT PARAMETER EXTRACTOR (uses existing Ollama backend)
# ----------------------------------------------------------------------------
# Prompts a local Qwen model (pulled via `ollama pull`) to extract mechanical
# solver parameters (Vegard coefficients, phase stiffness, interface width)
# from the user's natural-language query + JSON overrides + VLM figure
# descriptions.  Falls back to a built-in defaults table for common systems.
# ============================================================================
FFT_EXTRACTION_PROMPT = """You are an expert in computational mechanics and
phase-field modeling. Extract mechanical solver parameters from the user's
input. Return ONLY valid JSON with keys:
{"n_components": int, "m_phases": int,
 "components": [element symbols], "phases": [phase names],
 "vegard_coefficients": {element: float},
 "reference_composition": {element: float},
 "phase_stiffness_gpa": {phase: float},
 "interface_width_nm": float, "eigenstrain_magnitude": float}

Defaults for common systems:
- CoCrFeNi: vegard={Co:0.012,Cr:0.008,Fe:0.010,Ni:0.011},
            stiffness={FCC:200,LIQUID:0}, interface_width=10
- Ti-Au:    vegard={Ti:0.015,Au:0.018},
            stiffness={HCP:110,FCC:80,IMC:180,LIQUID:0}, interface_width=10
- Al-Si-Mg: vegard={Al:0.010,Si:0.008,Mg:0.012},
            stiffness={FCC:70,LIQUID:0}, interface_width=10"""


def _default_fft_parameters(system: str) -> Dict[str, Any]:
    """Built-in defaults for common multicomponent alloy systems."""
    defaults = {
        "CoCrFeNi": {
            "n_components": 4, "m_phases": 2,
            "components": ["Co", "Cr", "Fe", "Ni"],
            "phases": ["FCC", "LIQUID"],
            "vegard_coefficients": {"Co": 0.012, "Cr": 0.008,
                                    "Fe": 0.010, "Ni": 0.011},
            "reference_composition": {"Co": 0.25, "Cr": 0.25,
                                      "Fe": 0.25, "Ni": 0.25},
            "phase_stiffness_gpa": {"FCC": 200.0, "LIQUID": 0.0},
            "interface_width_nm": 10.0, "eigenstrain_magnitude": 0.01,
        },
        "Ti-Au": {
            "n_components": 2, "m_phases": 4,
            "components": ["Ti", "Au"],
            "phases": ["HCP", "FCC", "IMC", "LIQUID"],
            "vegard_coefficients": {"Ti": 0.015, "Au": 0.018},
            "reference_composition": {"Ti": 0.5, "Au": 0.5},
            "phase_stiffness_gpa": {"HCP": 110.0, "FCC": 80.0,
                                    "IMC": 180.0, "LIQUID": 0.0},
            "interface_width_nm": 10.0, "eigenstrain_magnitude": 0.015,
        },
        "Al-Si-Mg": {
            "n_components": 3, "m_phases": 2,
            "components": ["Al", "Si", "Mg"],
            "phases": ["FCC", "LIQUID"],
            "vegard_coefficients": {"Al": 0.010, "Si": 0.008, "Mg": 0.012},
            "reference_composition": {"Al": 0.90, "Si": 0.05, "Mg": 0.05},
            "phase_stiffness_gpa": {"FCC": 70.0, "LIQUID": 0.0},
            "interface_width_nm": 10.0, "eigenstrain_magnitude": 0.008,
        },
    }
    return defaults.get(system, defaults["CoCrFeNi"])


def extract_fft_parameters_with_qwen(user_input: str,
                                     model_tag: str = "qwen3:30b-a3b"
                                     ) -> Dict[str, Any]:
    """Use Qwen (Ollama) to extract FFT parameters from user input.

    Falls back to `_default_fft_parameters("CoCrFeNi")` if Ollama is
    unavailable, the model is not pulled, or the response cannot be parsed.
    """
    if not OLLAMA_AVAILABLE or not _ollama_has_model(model_tag):
        return _default_fft_parameters("CoCrFeNi")
    try:
        client = ollama.Client(host=OLLAMA_BASE_URL)
        response = client.chat(
            model=model_tag,
            messages=[
                {"role": "system", "content": FFT_EXTRACTION_PROMPT},
                {"role": "user", "content": user_input},
            ],
            options={"temperature": 0.1, "num_predict": 1024},
            format="json",
        )
        content = _ollama_content(response)
        json_match = re.search(r"\{.*\}", content, re.DOTALL)
        if json_match:
            params = json.loads(json_match.group())
            defaults = _default_fft_parameters("CoCrFeNi")
            for key in ["n_components", "m_phases", "components", "phases",
                        "vegard_coefficients", "reference_composition",
                        "phase_stiffness_gpa"]:
                if key not in params:
                    params[key] = defaults[key]
            return params
    except Exception as e:
        st.warning(f"Qwen FFT parameter extraction failed: {e}")
    return _default_fft_parameters("CoCrFeNi")


def build_phase_stiffness_tensor(params: Dict[str, Any]) -> np.ndarray:
    """Convert scalar Young's modulus to 4th-order isotropic stiffness tensor.

    Uses Poisson ratio nu = 0.3 (typical for metals).  Returns shape
    (m_phases, 2, 2, 2, 2) in Pa.
    """
    m_phases = params["m_phases"]
    phase_stiffness = np.zeros((m_phases, 2, 2, 2, 2), dtype=np.float64)
    nu = 0.3
    for a, phase in enumerate(params["phases"]):
        E = params["phase_stiffness_gpa"].get(phase, 0.0) * 1e9
        lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        mu = E / (2 * (1 + nu))
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    for l in range(2):
                        dij = 1.0 if i == j else 0.0
                        dkl = 1.0 if k == l else 0.0
                        dik = 1.0 if i == k else 0.0
                        djl = 1.0 if j == l else 0.0
                        dil = 1.0 if i == l else 0.0
                        djk = 1.0 if j == k else 0.0
                        phase_stiffness[a, i, j, k, l] = (
                            lam * dij * dkl + mu * (dik * djl + dil * djk))
    return phase_stiffness


def _generate_synthetic_fields(fft_params: Dict[str, Any],
                               grid_size: Tuple[int, int]
                               ) -> Tuple[np.ndarray, np.ndarray]:
    """Synthetic composition + phase fields for FFT demo.

    Generates a circular inclusion inside a matrix, with smooth diffuse
    interfaces whose width is controlled by `interface_width_nm`.  Used when
    the user has not uploaded real phase-field simulation snapshots.
    """
    n_comp = fft_params["n_components"]
    m_phases = fft_params["m_phases"]
    Ny, Nx = grid_size
    y, x = np.ogrid[:Ny, :Nx]
    center_y, center_x = Ny // 2, Nx // 2
    radius = min(Ny, Nx) // 4
    r = np.sqrt((y - center_y) ** 2 + (x - center_x) ** 2)
    eta_field = np.zeros((m_phases, Ny, Nx), dtype=np.float64)
    iw = fft_params.get("interface_width_nm", 10.0)
    eta_field[0] = 1.0 / (1.0 + np.exp(-(r - radius) / (iw / 5)))
    if m_phases > 1:
        eta_field[1] = 1.0 - eta_field[0]
    eta_sum = eta_field.sum(axis=0, keepdims=True)
    eta_sum[eta_sum == 0] = 1.0
    eta_field = eta_field / eta_sum
    c_field = np.zeros((n_comp, Ny, Nx), dtype=np.float64)
    c_ref = np.array([fft_params["reference_composition"].get(e, 0.25)
                      for e in fft_params["components"]])
    c_grain = c_ref * 1.1
    c_grain = c_grain / c_grain.sum()
    for alpha in range(n_comp):
        c_field[alpha] = ((1.0 - eta_field[min(1, m_phases - 1)]) * c_ref[alpha]
                          + eta_field[min(1, m_phases - 1)] * c_grain[alpha])
    return c_field, eta_field


def _run_fft_inference_pipeline(fft_model: str,
                                grid_size: Tuple[int, int],
                                manual_vegard: str = "",
                                manual_stiffness: str = "") -> None:
    """Execute the FFT inference pipeline (called from sidebar button).

    1. Extract mechanical parameters from query/JSON/VLM context using Qwen.
    2. Build phase stiffness tensors from scalar Young's moduli.
    3. Generate synthetic composition + phase fields (or use uploaded ones).
    4. Run the FFT mechanical equilibrium solver.
    5. Store results in session_state for the physics tab to display.
    """
    metrics = get_metrics_logger()
    metrics.start_step("FFT Mechanical Solver")
    with st.sidebar.spinner("Extracting FFT parameters with Qwen..."):
        qwen_input_parts = []
        if st.session_state.get("last_query_text"):
            qwen_input_parts.append(
                f"User query: {st.session_state['last_query_text']}")
        overrides = st.session_state.get("model_physics_overrides", {})
        if overrides:
            qwen_input_parts.append(
                f"JSON overrides: {json.dumps(overrides, indent=2)}")
        last_analysis = st.session_state.get("last_query_analysis")
        if last_analysis:
            model_desc = getattr(last_analysis, "config_descriptions", {})
            if model_desc:
                qwen_input_parts.append(
                    f"VLM figure descriptions: {json.dumps(model_desc)}")
        qwen_input = ("\n\n".join(qwen_input_parts) if qwen_input_parts
                      else "Extract FFT parameters for CoCrFeNi HEA.")
        fft_params = extract_fft_parameters_with_qwen(qwen_input, fft_model)
        if manual_vegard:
            try:
                fft_params["vegard_coefficients"] = json.loads(manual_vegard)
            except json.JSONDecodeError:
                pass
        if manual_stiffness:
            try:
                fft_params["phase_stiffness_gpa"] = json.loads(manual_stiffness)
            except json.JSONDecodeError:
                pass
    with st.sidebar.spinner("Building phase stiffness tensors..."):
        phase_stiffness = build_phase_stiffness_tensor(fft_params)
    with st.sidebar.spinner("Running FFT mechanical solver (Numba JIT)..."):
        solver = get_fft_solver(grid_size=grid_size)
        c_field, eta_field = _generate_synthetic_fields(fft_params, grid_size)
        vegard_array = np.array(
            [fft_params["vegard_coefficients"].get(e, 0.01)
             for e in fft_params["components"]], dtype=np.float64)
        c_ref = np.array(
            [fft_params["reference_composition"].get(e, 0.25)
             for e in fft_params["components"]], dtype=np.float64)
        fft_results = solver.solve(c_field=c_field, eta_field=eta_field,
                                   vegard_coeffs=vegard_array, c_ref=c_ref,
                                   phase_stiffness=phase_stiffness)
    st.session_state["fft_params"] = fft_params
    st.session_state["fft_results"] = fft_results
    st.session_state["fft_grid_size"] = grid_size
    metrics.end_step(extra={"grid_size": grid_size,
                            "n_components": fft_params["n_components"],
                            "m_phases": fft_params["m_phases"]})
    st.sidebar.success(
        f"FFT inference complete!  "
        f"Grid: {grid_size[0]}x{grid_size[1]}  |  "
        f"Components: {fft_params['n_components']}  |  "
        f"Phases: {fft_params['m_phases']}  |  "
        f"Peak elastic energy: {fft_results['elastic_energy'].max():.2e} J/m^3")


EDGE_COLOR_REGISTRY: Dict[RelationshipType, str] = {
    # --- Semantic / structural ---
    RelationshipType.SYNONYM:           "#AAAAAA",
    RelationshipType.HYPERNYM:          "#5B9BD5",
    RelationshipType.HYPONYM:           "#5B9BD5",
    RelationshipType.PART_OF:           "#70AD47",
    RelationshipType.HAS_PART:          "#70AD47",
    RelationshipType.CO_OCCURS:         "#BFBFBF",

    # --- Causal / directional ---
    RelationshipType.CAUSES:            "#FF4444",
    RelationshipType.RESULTS_IN:        "#E06040",
    RelationshipType.REPRESENTS:       "#E0B040",
    RelationshipType.INFLUENCES:        "#FF8C00",
    RelationshipType.DEPENDS_ON:        "#DAA520",
    RelationshipType.CONSTRAINS:        "#CC5500",
    RelationshipType.MODIFIES:          "#FF6347",
    RelationshipType.DETERMINES:        "#B8860B",
    RelationshipType.SUPPRESSES:        "#8B0000",
    RelationshipType.CORRECTS:          "#CD5C5C",
    RelationshipType.DRIVES:            "#DC143C",
    RelationshipType.ENABLES:           "#FF7F50",

    # --- Phase / thermodynamic transitions ---
    RelationshipType.TRANSITIONS_TO:    "#8A2BE2",
    RelationshipType.REPLACES:          "#9932CC",
    RelationshipType.FORMS:             "#9370DB",
    RelationshipType.STABILIZES:        "#7B68EE",
    RelationshipType.PRESERVES:         "#6A5ACD",

    # --- Computation / modeling ---
    RelationshipType.TRAINS:            "#00CED1",
    RelationshipType.OUTPUTS:           "#20B2AA",
    RelationshipType.LEARNS:            "#48D1CC",
    RelationshipType.CAPTURES:          "#40E0D0",
    RelationshipType.COMPUTES:          "#008B8B",
    RelationshipType.SIMULATES:         "#5F9EA0",
    RelationshipType.MODELS:            "#4682B4",
    RelationshipType.APPROXIMATES:      "#87CEEB",
    RelationshipType.MAPS:              "#00BFFF",

    # --- Analysis / evaluation ---
    RelationshipType.QUANTIFIES:        "#32CD32",
    RelationshipType.EVALUATES:         "#228B22",
    RelationshipType.COMPARES:          "#3CB371",
    RelationshipType.VALIDATES:         "#2E8B57",
    RelationshipType.AVERAGES:          "#66CDAA",
    RelationshipType.CORRELATES:        "#00FA9A",

    # --- Structural / architectural ---
    RelationshipType.PARALLELIZES:      "#FFD700",
    RelationshipType.POSITIONS:         "#FFC125",
    RelationshipType.IDENTIFIES:        "#F0E68C",
    RelationshipType.PROCESSES:         "#EEE8AA",
    RelationshipType.GROUPS:            "#DAA520",
    RelationshipType.INTEGRATES:        "#B8860B",
    RelationshipType.COUPLES:           "#CD950C",

    # --- Discovery / optimization ---
    RelationshipType.DISCOVERS:         "#FF69B4",
    RelationshipType.PRE_TRAINS:        "#FF1493",
    RelationshipType.GENERALIZES:       "#DB7093",
    RelationshipType.QUERIES:           "#C71585",
    RelationshipType.OPTIMIZES:         "#FF00FF",
    RelationshipType.DESIGNS:           "#BA55D3",
    RelationshipType.CONSTRUCTS:        "#DA70D6",

    # --- Advanced modeling ---
    RelationshipType.UPSCALES:          "#8B4513",
    RelationshipType.RESOLVES:          "#A0522D",
    RelationshipType.SYNCHRONIZES:      "#D2691E",
    RelationshipType.CHARACTERIZES:     "#CD853F",
    RelationshipType.DECOMPOSES:        "#DEB887",
    RelationshipType.FRAMES:            "#D2B48C",
    RelationshipType.COMPOSES:          "#BC8F8F",
    RelationshipType.QUALIFIES:         "#F4A460",

    # --- Explanation / visualization ---
    RelationshipType.STRENGTHENS:       "#7FFF00",
    RelationshipType.EXPLAINS:          "#ADFF2F",
    RelationshipType.INTERPRETS:        "#7CFC00",
    RelationshipType.VISUALIZES:        "#00FF7F",
    RelationshipType.ACCELERATES:       "#98FB98",
    RelationshipType.ENFORCES:          "#90EE90",

    # --- Generic fallback ---
    RelationshipType.SEMANTIC:          "#808080",
    RelationshipType.INFERRED:          "#A9A9A9",
    RelationshipType.BRIDGE:            "#C0C0C0",
    RelationshipType.SELECTS:           "#D3D3D3",
    RelationshipType.INITIATES:         "#696969",
    RelationshipType.DETECTS:           "#556B2F",
    RelationshipType.GENERATES:         "#6B8E23",
}

EDGE_COLOR_FALLBACK = "#888888"


def get_edge_color(rel_type: RelationshipType) -> str:
    return EDGE_COLOR_REGISTRY.get(rel_type, EDGE_COLOR_FALLBACK)


def get_edge_width(rel_type: RelationshipType) -> float:
    STRONG = {RelationshipType.CAUSES, RelationshipType.DRIVES,
              RelationshipType.FORMS, RelationshipType.STABILIZES,
              RelationshipType.DEPENDS_ON, RelationshipType.CONSTRAINS}
    MEDIUM = {RelationshipType.INFLUENCES, RelationshipType.RESULTS_IN,
              RelationshipType.MODIFIES, RelationshipType.ENABLES,
              RelationshipType.TRANSITIONS_TO, RelationshipType.COMPUTES}
    if rel_type in STRONG:
        return 3.0
    elif rel_type in MEDIUM:
        return 2.0
    return 1.0


def get_edge_style(rel_type: RelationshipType) -> str:
    DASHED = {RelationshipType.INFERRED, RelationshipType.CO_OCCURS,
              RelationshipType.SEMANTIC, RelationshipType.BRIDGE}
    return "dashed" if rel_type in DASHED else "solid"


def lighten_hex_color(hex_color: str, factor: float) -> str:
    if not hex_color.startswith('#'):
        return hex_color
    r = int(hex_color[1:3], 16)
    g = int(hex_color[3:5], 16)
    b = int(hex_color[5:7], 16)
    r = int(r + (255 - r) * factor)
    g = int(g + (255 - g) * factor)
    b = int(b + (255 - b) * factor)
    return f"#{r:02x}{g:02x}{b:02x}"


@dataclass
class ConceptNode:
    canonical_name: str
    concept_type: ConceptType
    synonyms: Set[str] = field(default_factory=set)
    hypernyms: Set[str] = field(default_factory=set)
    hyponyms: Set[str] = field(default_factory=set)
    related_processes: Set[str] = field(default_factory=set)
    related_properties: Set[str] = field(default_factory=set)
    definition: str = ""
    embedding: Optional[np.ndarray] = None

    def add_synonym(self, synonym: str) -> None:
        self.synonyms.add(synonym.lower().strip())

    def is_match(self, text: str) -> bool:
        text_lower = text.lower().strip()
        if text_lower == self.canonical_name.lower():
            return True
        return text_lower in self.synonyms


@dataclass
class Relationship:
    source: str
    target: str
    rel_type: RelationshipType
    confidence: float = 1.0
    evidence: str = ""
    inferred: bool = False


class DomainOntology:
    """Comprehensive ontology for Laser-Microstructure Interaction in Multicomponent Alloys."""

    def __init__(self) -> None:
        self.concepts: Dict[str, ConceptNode] = {}
        self.relationships: List[Relationship] = []
        self._build_ontology()

    def _build_ontology(self) -> None:
        # === 1. Materials & States ===
        self._add_concept("multicomponent_alloy", ConceptType.MATERIAL,
            synonyms={"alloy", "metallic system", "substrate"},
            definition="The base material undergoing laser processing, characterized by complex composition.")
        self._add_concept("high_entropy_alloy", ConceptType.MATERIAL,
            synonyms={"hea", "mpea", "multi-principal element alloy"},
            definition="Alloys with multiple principal elements exhibiting unique thermophysical properties.")
        self._add_concept("melt_pool", ConceptType.MATERIAL,
            synonyms={"molten pool", "liquid zone", "melt track"},
            definition="The localized region of molten material created by laser irradiation.")
        self._add_concept("solid_substrate", ConceptType.MATERIAL,
            synonyms={"solid film", "bulk material"},
            definition="The initial solid state of the material before laser heating.")
        self._add_concept("powder_bed", ConceptType.MATERIAL,
            synonyms={"powder layer", "granular medium"},
            definition="Discrete alloy particles used in Selective Laser Melting (SLM).")

        # === 2. Laser & Geometry ===
        self._add_concept("laser_beam_profile", ConceptType.PARAMETER,
            synonyms={"beam shape", "irradiance distribution", "heat source profile"},
            definition="Spatial distribution of laser energy (e.g., Gaussian, Flat-Top, Ring, Bessel).")
        self._add_concept("beam_profile_configuration", ConceptType.MICROSTRUCTURE,
            synonyms={"gaussian", "flat-top", "ring", "bessel"},
            definition="Specific geometric configuration of the laser beam affecting thermal gradients.")
        self._add_concept("melt_pool_geometry", ConceptType.PARAMETER,
            synonyms={"melt pool depth", "melt pool area", "melt pool width"},
            definition="Dimensional characteristics of the molten zone.")
        self._add_concept("powder_packing_density", ConceptType.PARAMETER,
            synonyms={"particle size distribution", "porosity", "packing fraction"},
            definition="Geometric arrangement and density of powder particles prior to melting.")

        # === 3. Thermophysical & Thermophysical Properties ===
        self._add_concept("thermal_conductivity", ConceptType.PROPERTY,
            synonyms={"heat conduction", "thermal diffusivity"},
            definition="Ability of the material to conduct heat, highly temperature-dependent.")
        self._add_concept("absorptivity", ConceptType.PROPERTY,
            synonyms={"absorptance", "reflectivity", "optical properties"},
            definition="Fraction of incident laser energy absorbed by the material surface.")
        self._add_concept("gibbs_free_energy", ConceptType.PROPERTY,
            synonyms={"free energy density", "thermodynamic potential"},
            definition="Thermodynamic driving force for phase transformations, represented as high-dimensional tensor data.")
        self._add_concept("interfacial_energy", ConceptType.PROPERTY,
            synonyms={"surface energy", "grain boundary energy"},
            definition="Energy associated with interfaces between different phases or grains.")
        self._add_concept("temperature_field", ConceptType.PARAMETER,
            synonyms={"thermal distribution", "temperature profile"},
            definition="Spatial-temporal variation of temperature induced by the laser heat source.")
        self._add_concept("phase_field_order_parameter", ConceptType.PARAMETER,
            synonyms={"order parameter", "phase variable"},
            definition="Continuous variable distinguishing different phases or grains in phase-field modeling.")

        # === 4. Melt Pool Dynamics & Kinetics ===
        self._add_concept("marangoni_convection", ConceptType.PROCESS,
            synonyms={"fluid flow", "thermocapillary flow", "melt pool dynamics"},
            definition="Fluid motion in the melt pool driven by surface tension gradients.")
        self._add_concept("heat_mass_transfer", ConceptType.PROCESS,
            synonyms={"thermal transport", "diffusion", "convection"},
            definition="Coupled transport of thermal energy and chemical species during laser processing.")
        self._add_concept("phase_transformation", ConceptType.PHENOMENON,
            synonyms={"solidification", "melting", "phase evolution"},
            definition="Change in material phase driven by thermal history.")
        self._add_concept("alloy_composition", ConceptType.PARAMETER,
            synonyms={"mole fraction", "weight fraction", "chemical composition"},
            definition="Local concentration of constituent elements in the multicomponent alloy.")

        # === 5. Defect Formation & Mechanical Response ===
        self._add_concept("spatter_formation", ConceptType.PHENOMENON,
            synonyms={"spatter ejection", "droplet expulsion"},
            definition="Ejection of molten material from the melt pool, leading to material loss and defects.")
        self._add_concept("porosity_formation", ConceptType.PHENOMENON,
            synonyms={"pore formation", "voids", "lack of fusion"},
            definition="Creation of gas or keyhole pores within the solidified microstructure.")
        self._add_concept("defect_suppression", ConceptType.PROCESS,
            synonyms={"defect mitigation", "quality control"},
            definition="Mechanisms or process optimizations that reduce spatter, porosity, and cracking.")
        self._add_concept("residual_stress", ConceptType.PROPERTY,
            synonyms={"thermomechanical stress", "thermal stress"},
            definition="Internal stresses locked into the material due to rapid heating and cooling cycles.")

        # === 6. Methods & Cross-cutting ===
        self._add_concept("phase_field_method", ConceptType.METHOD,
            synonyms={"pfm", "phase-field modeling", "multiphase field"},
            definition="Computational method using order parameters to simulate microstructure evolution.")
        self._add_concept("multiphysics_coupling", ConceptType.METHOD,
            synonyms={"coupled simulation", "multi-physics"},
            definition="Simultaneous solution of heat transfer, fluid flow, and phase-field equations.")
        self._add_concept("finite_element_analysis", ConceptType.METHOD,
            synonyms={"fea", "fem", "numerical simulation"},
            definition="Numerical technique used to solve continuum mechanics and heat transfer PDEs.")
        self._add_concept("microstructure_evolution", ConceptType.PHENOMENON,
            synonyms={"grain growth", "morphological change", "structural evolution"},
            definition="Temporal change in the size, shape, and distribution of phases and grains.")
        self._add_concept("physics_informed_digital_twins", ConceptType.METHOD,
            synonyms={"pidt", "digital twin", "learning laser"},
            definition="Integrated data-driven and physics-driven models that quantitatively capture laser-microstructure dynamics.")

        # === 7. Computational Models (DYNAMIC — supports Config. A, B, …, G, H, …) ===
        # v6.5: Iterate over `get_dynamic_config_names()` so user-defined models
        # added via `model_physics_overrides.json` are automatically registered
        # as ontology concept nodes with their own synonyms and definitions.
        for name in get_dynamic_config_names():
            physics = get_config_physics(name)
            key = name.lower().replace(" ", "_")
            self._add_concept(
                key, ConceptType.MODEL,
                synonyms={name.lower(),
                          f"{physics.get('beam_profile', 'Custom').lower()} beam",
                          f"{physics.get('material_system', 'Custom').lower()}"},
                definition=(f"{name}: {physics.get('beam_profile', 'Custom')} beam on "
                            f"{physics.get('material_system', 'Custom')} "
                            f"({physics.get('state', 'Custom')}). "
                            f"{physics.get('description', '')}")
            )

        # =====================================================================
        # v6.4 ADDITIVE EXTENSION — Three new QDWA pillars' seed concepts.
        # ---------------------------------------------------------------------
        # These concepts underpin the 3 new pillars added to FOUR_CATEGORIES:
        #   * materials_microstructure
        #   * multicomponent_alloy_systems
        #   * uncertainty_minimization
        # They MUST be registered in the ontology before _build_synonym_index()
        # so the resolver, extractor, and embedder pick them up; otherwise the
        # new QDWA pillars would have empty seed lists and zero weight.
        # =====================================================================
        # --- Materials Microstructure ---
        self._add_concept("grain_growth", ConceptType.PHENOMENON,
            synonyms={"grain coarsening", "grain refinement", "abnormal grain growth"},
            definition="Temporal change in grain size and morphology during solidification and post-solidification heat treatment.")
        self._add_concept("precipitate_distribution", ConceptType.MICROSTRUCTURE,
            synonyms={"precipitation", "second phase particles", "particle dispersion"},
            definition="Spatial arrangement, size distribution, and volume fraction of secondary phases within the matrix.")
        self._add_concept("texture_development", ConceptType.PHENOMENON,
            synonyms={"crystallographic texture", "preferred orientation", "anisotropy"},
            definition="Evolution of non-random crystallographic orientations driven by thermal gradients and solidification velocity.")
        self._add_concept("recrystallization", ConceptType.PHENOMENON,
            synonyms={"dynamic recrystallization", "static recrystallization", "nucleation of new grains"},
            definition="Formation of strain-free grains replacing deformed microstructure during or after laser processing.")
        self._add_concept("dendritic_growth", ConceptType.PHENOMENON,
            synonyms={"columnar dendrites", "equiaxed dendrites", "dendrite arm spacing"},
            definition="Directional solidification pattern governed by constitutional supercooling and the G/R ratio.")
        self._add_concept("solidification_structure", ConceptType.MICROSTRUCTURE,
            synonyms={"as-solidified microstructure", "solidification mode"},
            definition="Primary microstructural features established during rapid laser-induced melting and resolidification.")

        # --- Multicomponent Alloy Systems ---
        self._add_concept("alloy_design", ConceptType.METHOD,
            synonyms={"composition optimization", "CALPHAD-guided design", "machine learning alloy design"},
            definition="Systematic selection of elemental compositions to achieve target thermophysical and mechanical properties.")
        self._add_concept("element_partitioning", ConceptType.PHENOMENON,
            synonyms={"solute redistribution", "segregation coefficient", "k_eff"},
            definition="Non-uniform distribution of solute elements between solid and liquid phases during solidification.")
        self._add_concept("intermetallic_compounds_multicomponent", ConceptType.MATERIAL,
            synonyms={"complex intermetallics", "Laves phase", "sigma phase", "topologically close-packed"},
            definition="Ordered multi-element compounds that form in multicomponent alloys; often brittle but strengthening.")
        self._add_concept("solid_solution_strengthening", ConceptType.PROPERTY,
            synonyms={"lattice distortion", "solute hardening", "atomic size mismatch"},
            definition="Strengthening mechanism arising from solute atoms distorting the host lattice and impeding dislocation motion.")
        self._add_concept("composition_optimization", ConceptType.PARAMETER,
            synonyms={"multi-objective composition search", "Pareto-optimal alloy"},
            definition="Iterative adjustment of elemental fractions to balance competing properties (strength vs ductility vs corrosion).")

        # --- Uncertainty Minimization ---
        self._add_concept("process_stability", ConceptType.PARAMETER,
            synonyms={"parameter window", "processing robustness", "defect-free zone"},
            definition="Range of laser parameters (power, speed, hatch) that consistently produce defect-free deposits.")
        self._add_concept("parameter_sensitivity", ConceptType.PROPERTY,
            synonyms={"design sensitivity", "tolerance analysis", "robustness metric"},
            definition="Quantitative measure of how output quality varies with small perturbations in input process parameters.")
        self._add_concept("error_propagation", ConceptType.METHOD,
            synonyms={"uncertainty quantification", "Monte Carlo simulation", "polynomial chaos expansion"},
            definition="Tracking how measurement and model uncertainties propagate through the physics chain to final predictions.")
        self._add_concept("model_validation", ConceptType.METHOD,
            synonyms={"experimental validation", "benchmarking", "ground-truth comparison"},
            definition="Systematic comparison of computational predictions against experimental measurements to assess model fidelity.")
        self._add_concept("statistical_confidence", ConceptType.PROPERTY,
            synonyms={"confidence interval", "p-value", "Bayesian credible interval"},
            definition="Probabilistic measure of reliability for predicted quantities given finite data and model assumptions.")
        self._add_concept("robustness_optimization", ConceptType.METHOD,
            synonyms={"Taguchi method", "response surface methodology", "stochastic optimization"},
            definition="Optimization strategy that explicitly accounts for variability to find parameter settings insensitive to noise.")

        # =====================================================================
        # v6.5.1 — ONTOLOGY EXPANSION: Uncertainty, Melt Pool, Defects, Stress
        # ---------------------------------------------------------------------
        # Targeted expansion for queries about:
        #   "minimize uncertainty across melt pool dynamics, defect formation
        #    (porosity and spatter), and residual stress"
        # Each new concept is wired into the existing causal chains so the
        # whitelist builder can pull them transitively.
        # =====================================================================

        # --- Uncertainty Minimization (expanded from 6 → 18 concepts) ---
        self._add_concept("process_parameter_uncertainty", ConceptType.PARAMETER,
            synonyms={"parameter uncertainty", "input uncertainty", "process variability"},
            definition="Uncertainty in laser power, scan speed, hatch spacing, and layer thickness that propagates to melt pool and defect outcomes.")
        self._add_concept("measurement_uncertainty", ConceptType.PROPERTY,
            synonyms={"sensor noise", "pyrometer uncertainty", "in-situ monitoring error"},
            definition="Uncertainty in in-situ sensor readings (thermal imaging, photodiodes, acoustic emission) used for closed-loop control.")
        self._add_concept("model_form_uncertainty", ConceptType.PROPERTY,
            synonyms={"model discrepancy", "structural uncertainty", "physics-form error"},
            definition="Mismatch between the phase-field / FEM model structure and reality, distinct from parameter uncertainty.")
        self._add_concept("sensitivity_analysis", ConceptType.METHOD,
            synonyms={"sobol indices", "variance decomposition", "global sensitivity"},
            definition="Quantitative ranking of which input parameters contribute most to output variance.")
        self._add_concept("surrogate_model", ConceptType.METHOD,
            synonyms={"metamodel", "response surface", "gaussian process model", "kriging"},
            definition="Fast statistical emulator of the expensive physics simulation, used for UQ and optimization.")
        self._add_concept("bayesian_calibration", ConceptType.METHOD,
            synonyms={"bayesian inference", "mcmc calibration", "posterior estimation"},
            definition="Bayesian updating of model parameters against experimental data to quantify residual uncertainty.")
        self._add_concept("robust_parameter_design", ConceptType.METHOD,
            synonyms={"taguchi method", "robust optimization", "worst-case design"},
            definition="Selection of process parameters that minimize sensitivity of quality metrics to noise factors.")
        self._add_concept("reproducibility", ConceptType.PROPERTY,
            synonyms={"run-to-run consistency", "batch consistency", "inter-layer repeatability"},
            definition="Statistical consistency of melt pool geometry and defect metrics across repeated builds.")
        self._add_concept("confidence_interval", ConceptType.PROPERTY,
            synonyms={"credible interval", "prediction interval", "uncertainty band"},
            definition="Probabilistic bound on predicted quantities reflecting combined aleatoric and epistemic uncertainty.")
        self._add_concept("aleatoric_uncertainty", ConceptType.PROPERTY,
            synonyms={"statistical uncertainty", "irreducible uncertainty", "noise"},
            definition="Inherent variability in the process that cannot be reduced by more data (e.g., powder batch variation).")
        self._add_concept("epistemic_uncertainty", ConceptType.PROPERTY,
            synonyms={"model uncertainty", "reducible uncertainty", "knowledge uncertainty"},
            definition="Uncertainty due to incomplete knowledge of physics, reducible by better models or more data.")
        self._add_concept("polynomial_chaos_expansion", ConceptType.METHOD,
            synonyms={"pce", "spectral projection", "stochastic collocation"},
            definition="Spectral method for propagating input uncertainty through the phase-field model to output distributions.")

        # --- Melt Pool Dynamics (expanded) ---
        self._add_concept("keyhole_mode", ConceptType.PHENOMENON,
            synonyms={"deep penetration", "keyhole welding", "vapor capillary"},
            definition="High-energy-density regime where metal vaporizes, forming a deep vapor-filled cavity that drives keyhole porosity.")
        self._add_concept("conduction_mode", ConceptType.PHENOMENON,
            synonyms={"conduction limited", "shallow melt pool"},
            definition="Low-energy-density regime where heat transfer is dominated by conduction, producing wide shallow melt pools.")
        self._add_concept("mode_transition", ConceptType.PHENOMENON,
            synonyms={"conduction-keyhole transition", "regime shift"},
            definition="Sharp transition between conduction and keyhole modes as irradiance crosses a material-dependent threshold.")
        self._add_concept("recoil_pressure", ConceptType.PROPERTY,
            synonyms={"vaporization pressure", "evaporation recoil"},
            definition="Pressure exerted on the melt pool surface by metal evaporation, the primary driver of keyhole instability and spatter.")
        self._add_concept("melt_pool_depression", ConceptType.PHENOMENON,
            synonyms={"keyhole depression", "melt surface depression"},
            definition="Downward deflection of the melt pool free surface by recoil pressure; precursor to keyhole porosity.")
        self._add_concept("melt_pool_oscillation", ConceptType.PHENOMENON,
            synonyms={"pool fluctuation", "free surface instability"},
            definition="Temporal oscillation of melt pool geometry driven by coupled Marangoni-recoil-gravity forces.")
        self._add_concept("denudation_zone", ConceptType.PHENOMENON,
            synonyms={"powder denudation", "spatter-entrained zone"},
            definition="Region around the melt pool cleared of powder by spatter ejection and vapor shear, leading to lack-of-fusion defects.")

        # --- Defect Formation (expanded) ---
        self._add_concept("lack_of_fusion_porosity", ConceptType.PHENOMENON,
            synonyms={"lof pores", "unmelt powder pores", "irregular porosity"},
            definition="Irregularly-shaped pores from incomplete melting between adjacent tracks or layers.")
        self._add_concept("gas_porosity", ConceptType.PHENOMENON,
            synonyms={"gas pores", "entrapped gas", "atmospheric porosity"},
            definition="Spherical pores from entrapped shielding gas or dissolved hydrogen/nitrogen in the melt pool.")
        self._add_concept("keyhole_porosity", ConceptType.PHENOMENON,
            synonyms={"keyhole voids", "deep porosity"},
            definition="Pores formed when an unstable keyhole collapses, trapping vapor bubbles in the solidifying metal.")
        self._add_concept("balling_instability", ConceptType.PHENOMENON,
            synonyms={"balling effect", "plateau-rayleigh instability"},
            definition="Breakup of the melt track into discrete spheres due to surface-tension-driven Rayleigh-Plateau instability.")
        self._add_concept("hot_cracking", ConceptType.PHENOMENON,
            synonyms={"solidification cracking", "liquation cracking", "thermal cracking"},
            definition="Intergranular cracking during final solidification stages driven by tensile residual stress and low-melting eutectics.")
        self._add_concept("cold_cracking", ConceptType.PHENOMENON,
            synonyms={"hydrogen cracking", "delayed cracking"},
            definition="Cracking occurring below the martensite start temperature, often hydrogen-assisted.")
        self._add_concept("delamination", ConceptType.PHENOMENON,
            synonyms={"interlayer separation", "layer detachment"},
            definition="Separation between deposited layers driven by accumulated residual stress exceeding interlayer adhesion.")
        self._add_concept("surface_roughness", ConceptType.PROPERTY,
            synonyms={"as-built roughness", "staircase effect", "sa5"},
            definition="Arithmetic average roughness of as-built AM surfaces, directly linked to spatter and partially-melted powder.")

        # --- Residual Stress & Distortion (expanded) ---
        self._add_concept("thermal_strain", ConceptType.PROPERTY,
            synonyms={"thermal expansion strain", "heating-cooling strain"},
            definition="Strain induced by spatial and temporal temperature gradients during rapid laser heating/cooling cycles.")
        self._add_concept("plastic_strain", ConceptType.PROPERTY,
            synonyms={"accumulated plastic strain", "von_mises_plastic_strain"},
            definition="Irreversible strain accumulated when local thermal stress exceeds the temperature-dependent yield strength.")
        self._add_concept("distortion", ConceptType.PHENOMENON,
            synonyms={"warpage", "part deformation", "geometric deviation"},
            definition="Macroscopic shape change of the built part from unbalanced residual stress release during build or post-processing.")
        self._add_concept("stress_relaxation", ConceptType.PROCESS,
            synonyms={"creep relaxation", "thermal stress relief"},
            definition="Reduction of residual stress during inter-layer dwell time or post-build heat treatment via creep mechanisms.")
        self._add_concept("substrate_preheating", ConceptType.PROCESS,
            synonyms={"heated substrate", "base plate heating"},
            definition="Raising substrate temperature to reduce thermal gradients, residual stress, and cracking susceptibility.")
        self._add_concept("interlayer_reheating", ConceptType.PROCESS,
            synonyms={"in-situ heat treatment", "thermal cycling"},
            definition="Repeated heating of previously deposited layers by subsequent passes, modifying their microstructure and stress state.")

        # --- Wire causal edges from new concepts into existing chains ---
        # (These integrate with the existing causal_chains list below)
        new_causal_edges = [
            ("process_parameter_uncertainty", "INFLUENCES", "melt_pool_geometry", 0.85),
            ("process_parameter_uncertainty", "INFLUENCES", "spatter_formation", 0.80),
            ("process_parameter_uncertainty", "INFLUENCES", "porosity_formation", 0.80),
            ("process_parameter_uncertainty", "INFLUENCES", "residual_stress", 0.75),
            ("recoil_pressure", "CAUSES", "melt_pool_depression", 0.90),
            ("recoil_pressure", "CAUSES", "spatter_formation", 0.85),
            ("melt_pool_depression", "RESULTS_IN", "keyhole_porosity", 0.85),
            ("keyhole_mode", "RESULTS_IN", "keyhole_porosity", 0.90),
            ("conduction_mode", "RESULTS_IN", "lack_of_fusion_porosity", 0.75),
            ("mode_transition", "INFLUENCES", "spatter_formation", 0.80),
            ("thermal_strain", "CAUSES", "residual_stress", 0.95),
            ("plastic_strain", "CAUSES", "residual_stress", 0.90),
            ("residual_stress", "CAUSES", "distortion", 0.90),
            ("residual_stress", "CAUSES", "hot_cracking", 0.85),
            ("residual_stress", "CAUSES", "delamination", 0.80),
            ("stress_relaxation", "SUPPRESSES", "residual_stress", 0.85),
            ("substrate_preheating", "SUPPRESSES", "residual_stress", 0.80),
            ("substrate_preheating", "SUPPRESSES", "hot_cracking", 0.75),
            ("robust_parameter_design", "SUPPRESSES", "process_parameter_uncertainty", 0.85),
            ("sensitivity_analysis", "QUANTIFIES", "process_parameter_uncertainty", 0.90),
            ("bayesian_calibration", "SUPPRESSES", "epistemic_uncertainty", 0.85),
            ("surrogate_model", "ENABLES", "sensitivity_analysis", 0.80),
            ("polynomial_chaos_expansion", "QUANTIFIES", "process_parameter_uncertainty", 0.85),
            ("balling_instability", "RESULTS_IN", "surface_roughness", 0.85),
            ("spatter_formation", "RESULTS_IN", "surface_roughness", 0.80),
            ("spatter_formation", "RESULTS_IN", "lack_of_fusion_porosity", 0.75),
        ]
        for source, rel_type, target, confidence in new_causal_edges:
            self.relationships.append(
                Relationship(source, target, RelationshipType[rel_type], abs(confidence))
            )

        self._build_synonym_index()
        self._build_causal_chains()
    def _add_concept(
        self,
        canonical_name: str,
        concept_type: ConceptType,
        synonyms: Set[str] = None,
        hypernyms: Set[str] = None,
        hyponyms: Set[str] = None,
        definition: str = "",
        related_processes: Set[str] = None,
        related_properties: Set[str] = None,
    ) -> None:
        node = ConceptNode(
            canonical_name=canonical_name,
            concept_type=concept_type,
            synonyms=synonyms or set(),
            hypernyms=hypernyms or set(),
            hyponyms=hyponyms or set(),
            related_processes=related_processes or set(),
            related_properties=related_properties or set(),
            definition=definition,
        )
        self.concepts[canonical_name] = node

    def _build_synonym_index(self) -> None:
        self.synonym_to_canonical: Dict[str, str] = {}
        for canonical, node in self.concepts.items():
            self.synonym_to_canonical[canonical.lower()] = canonical
            for syn in node.synonyms:
                self.synonym_to_canonical[syn.lower()] = canonical

    def _build_causal_chains(self) -> None:
        causal_chains = [
            ("laser_beam_profile", "DETERMINES", "temperature_field", 0.95),
            ("temperature_field", "DRIVES", "phase_transformation", 0.90),
            ("marangoni_convection", "INFLUENCES", "melt_pool_geometry", 0.85),
            ("powder_packing_density", "CONSTRAINS", "heat_mass_transfer", 0.80),
            ("absorptivity", "MODIFIES", "temperature_field", 0.85),
            ("gibbs_free_energy", "DRIVES", "microstructure_evolution", 0.90),
            ("interfacial_energy", "MODIFIES", "microstructure_evolution", 0.75),
            ("phase_field_order_parameter", "REPRESENTS", "microstructure_evolution", 0.95),
            ("spatter_formation", "RESULTS_IN", "porosity_formation", 0.70),
            ("residual_stress", "CAUSES", "defect_suppression", 0.60),
            ("multiphysics_coupling", "ENABLES", "physics_informed_digital_twins", 0.90),
            ("phase_field_method", "SIMULATES", "microstructure_evolution", 0.95),
            ("finite_element_analysis", "COMPUTES", "residual_stress", 0.85),
        ]
        for source, rel_type, target, confidence in causal_chains:
            self.relationships.append(Relationship(source, target, RelationshipType[rel_type], abs(confidence)))
    def resolve_concept(self, text: str) -> Optional[str]:
        text_lower = text.lower().strip()
        if text_lower in self.synonym_to_canonical:
            return self.synonym_to_canonical[text_lower]
        normalized = self._normalize_text(text_lower)
        if normalized in self.synonym_to_canonical:
            return self.synonym_to_canonical[normalized]
        variants = [
            text_lower.replace("-", " "),
            text_lower.replace(" ", "-"),
            text_lower.replace(" of ", " "),
            text_lower.replace(" for ", " "),
            text_lower.replace(" in ", " "),
            re.sub(r'\bs\b', '', text_lower),
            re.sub(r'\bes\b', '', text_lower),
        ]
        for variant in variants:
            if variant in self.synonym_to_canonical:
                return self.synonym_to_canonical[variant]
        return None

    def _normalize_text(self, text: str) -> str:
        text = re.sub(
            r'\b(the|a|an|of|for|in|with|by|to|and|or|on|at)\b', ' ', text
        )
        text = ' '.join(text.split())
        return text.strip()

    def get_concept_type(self, canonical_name: str) -> ConceptType:
        if canonical_name in self.concepts:
            return self.concepts[canonical_name].concept_type
        return ConceptType.GENERAL

    def get_hypernyms(self, canonical_name: str) -> Set[str]:
        if canonical_name in self.concepts:
            return self.concepts[canonical_name].hypernyms
        return set()

    def get_hyponyms(self, canonical_name: str) -> Set[str]:
        if canonical_name in self.concepts:
            return self.concepts[canonical_name].hyponyms
        return set()

    def get_definition(self, canonical_name: str) -> str:
        if canonical_name in self.concepts:
            return self.concepts[canonical_name].definition
        return ""

    def infer_path(
        self, source: str, target: str, max_depth: int = 3
    ) -> List[List[str]]:
        paths: List[List[str]] = []
        visited: Set[str] = set()

        def dfs(current: str, target: str, path: List[str], depth: int) -> None:
            if depth > max_depth:
                return
            if current == target:
                paths.append(path.copy())
                return
            if current in visited:
                return
            visited.add(current)
            for rel in self.relationships:
                if rel.source == current and rel.confidence > 0.5:
                    path.append(rel.target)
                    dfs(rel.target, target, path, depth + 1)
                    path.pop()
            if current in self.concepts:
                for hyp in self.concepts[current].hypernyms:
                    path.append(hyp)
                    dfs(hyp, target, path, depth + 1)
                    path.pop()
            visited.remove(current)

        dfs(source, target, [source], 0)
        return paths

    def get_related_concepts(
        self, canonical_name: str, rel_type: RelationshipType = None
    ) -> List[Tuple[str, RelationshipType, float]]:
        related: List[Tuple[str, RelationshipType, float]] = []
        for rel in self.relationships:
            if rel.source == canonical_name:
                if rel_type is None or rel.rel_type == rel_type:
                    related.append((rel.target, rel.rel_type, rel.confidence))
            elif rel.target == canonical_name:
                if rel_type is None or rel.rel_type == rel_type:
                    related.append((rel.source, rel.rel_type, rel.confidence))
        return related


def ensure_ontology_populated() -> "DomainOntology":
    """
    Returns a fully populated DomainOntology instance, re-initialising it if necessary.
    """
    if "ontology" not in st.session_state or not st.session_state.ontology.concepts:
        st.session_state.ontology = DomainOntology()

    ontology = st.session_state.ontology
    has_property = any(node.concept_type == ConceptType.PROPERTY for node in ontology.concepts.values())
    if not has_property:
        st.session_state.ontology = DomainOntology()
    return st.session_state.ontology


# ============================================================================
# HIERARCHY LABEL BUILDER — enriches flat concept names with ancestor path
# ============================================================================

_HIERARCHY_PARENTS: Dict[str, Tuple[str, int]] = {
    # Root (tier 0)
    "microstructure_evolution": (None, 0),
    # Tier 1: Laser Beam Geometry
    "laser_beam_profile": ("Laser Beam Geometry", 1),
    "beam_profile_configuration": ("Laser Beam Geometry", 1),
    # Tier 1: Thermophysical Properties
    "thermal_conductivity": ("Thermophysical Properties", 1),
    "absorptivity": ("Thermophysical Properties", 1),
    "gibbs_free_energy": ("Thermophysical Properties", 1),
    "interfacial_energy": ("Thermophysical Properties", 1),
    "temperature_field": ("Thermophysical Properties", 1),
    "phase_field_order_parameter": ("Thermophysical Properties", 1),
    "phase_transformation": ("Thermophysical Properties", 1),
    "alloy_composition": ("Thermophysical Properties", 1),
    # Tier 1: Melt Pool Dynamics
    "multicomponent_alloy": ("Melt Pool Dynamics", 1),
    "high_entropy_alloy": ("Melt Pool Dynamics", 1),
    "melt_pool": ("Melt Pool Dynamics", 1),
    "solid_substrate": ("Melt Pool Dynamics", 1),
    "melt_pool_geometry": ("Melt Pool Dynamics", 1),
    "marangoni_convection": ("Melt Pool Dynamics", 1),
    "heat_mass_transfer": ("Melt Pool Dynamics", 1),
    # Tier 1: Defect Formation
    "powder_bed": ("Defect Formation", 1),
    "powder_packing_density": ("Defect Formation", 1),
    "spatter_formation": ("Defect Formation", 1),
    "porosity_formation": ("Defect Formation", 1),
    "defect_suppression": ("Defect Formation", 1),
    "residual_stress": ("Defect Formation", 1),
    # Tier 1: Computational Models
    "phase_field_method": ("Configurations", 1),
    "multiphysics_coupling": ("Configurations", 1),
    "finite_element_analysis": ("Configurations", 1),
    "physics_informed_digital_twins": ("Configurations", 1),
    "config_a": ("Configurations", 1),
    "config_b": ("Configurations", 1),
    "config_c": ("Configurations", 1),
    "config_d": ("Configurations", 1),
    "config_e": ("Configurations", 1),
    "config_f": ("Configurations", 1),
    # v6.4 — Tier 1: Materials Microstructure (NEW PILLAR)
    "grain_growth": ("Microstructure", 1),
    "precipitate_distribution": ("Microstructure", 1),
    "texture_development": ("Microstructure", 1),
    "recrystallization": ("Microstructure", 1),
    "dendritic_growth": ("Microstructure", 1),
    "solidification_structure": ("Microstructure", 1),
    # v6.4 — Tier 1: Multicomponent Alloy Systems (NEW PILLAR)
    "alloy_design": ("Alloy Systems", 1),
    "element_partitioning": ("Alloy Systems", 1),
    "intermetallic_compounds_multicomponent": ("Alloy Systems", 1),
    "solid_solution_strengthening": ("Alloy Systems", 1),
    "composition_optimization": ("Alloy Systems", 1),
    # v6.4 — Tier 1: Uncertainty Minimization (NEW PILLAR)
    "process_stability": ("Uncertainty", 1),
    "parameter_sensitivity": ("Uncertainty", 1),
    "error_propagation": ("Uncertainty", 1),
    "model_validation": ("Uncertainty", 1),
    "statistical_confidence": ("Uncertainty", 1),
    "robustness_optimization": ("Uncertainty", 1),
}

def get_hierarchy_label(concept_key: str,
                        style: str = "arrow") -> str:
    leaf = concept_key.replace("_", " ").title()
    entry = _HIERARCHY_PARENTS.get(concept_key)
    if entry is None or entry[0] is None or style == "leaf":
        return leaf
    parent_label = entry[0]
    sep = " → " if style == "arrow" else " [" if style == "bracket" else " · "
    if style == "bracket":
        return f"{parent_label}{sep}{leaf}]"
    return f"{parent_label}{sep}{leaf}"


# ============================================================================
# LASER-MICROSTRUCTURE KEYWORDS & PATTERNS
# ============================================================================
LASER_KEYWORDS = [
    "laser", "microstructure", "additive manufacturing", "3D printing",
    "selective laser melting", "laser powder bed fusion", "melt pool",
    "phase field", "order parameter", "Gaussian", "Flat-Top", "Ring", "Bessel",
    "thermal distribution", "phase transformation", "intermetallic compound",
    "IMC", "spatter", "porosity", "defect evolution", "multicomponent alloy",
    "high entropy alloy", "HEA", "Al-based", "Sn-based", "thermal conductivity",
    "absorptivity", "reflectivity", "Gibbs free energy", "digital twin",
    "machine learning", "physics-informed", "Marangoni convection",
    # v6.5.1 NEW — keywords for the expanded ontology pillars
    # (uncertainty, melt pool regimes, defect subtypes, residual stress)
    "uncertainty", "sensitivity analysis", "robustness", "reproducibility",
    "keyhole", "conduction mode", "recoil pressure", "melt pool depression",
    "lack of fusion", "gas porosity", "keyhole porosity", "balling",
    "hot cracking", "cold cracking", "delamination", "surface roughness",
    "thermal strain", "plastic strain", "distortion", "warpage",
    "stress relaxation", "substrate preheating", "interlayer reheating",
    "bayesian calibration", "surrogate model", "polynomial chaos",
]

# v6.4 FIX: Previous version mapped material keywords to 'material_composition'
# and computational keywords to 'computational_methods' — NEITHER string was
# in FOUR_CATEGORIES, so `compute_query_category_weights()` silently dropped
# them via `if cat in raw:`. Now both map to valid pillar keys.
# v6.4 ADD: Three new regex patterns for the extended pillars.
LASER_DESCRIPTOR_MAPPING = {
    r'laser|beam|profile|Gaussian|Flat-Top|Ring|Bessel': 'laser_beam_geometry',
    r'melt[\s-]?pool|marangoni|convection|thermal[\s-]?distribution|heat[\s-]?transfer': 'melt_pool_dynamics',
    r'phase[\s-]?field|order[\s-]?parameter|gibbs[\s-]?free[\s-]?energy|interfacial[\s-]?energy|phase[\s-]?transformation': 'phase_properties',
    # v6.4 FIX: was 'material_composition' (not in FOUR_CATEGORIES)
    r'multicomponent|high[\s-]?entropy|HEA|Al[\s-]?based|Sn[\s-]?based|intermetallic|IMC|Cu6Sn5|Ti3Au': 'melt_pool_dynamics',
    r'spatter|porosity|defect|crack|void|evolution': 'defect_formation',
    # v6.4 FIX: was 'computational_methods' (not in FOUR_CATEGORIES)
    r'digital[\s-]?twin|machine[\s-]?learning|physics[\s-]?informed|neural[\s-]?network': 'computational_models',
    # --- v6.4 NEW PATTERNS FOR EXTENDED PILLARS ---
    r'grain\s+growth|recrystalliz|dendrit|texture|solidification\s+structure|precipitat': 'materials_microstructure',
    r'alloy\s+design|partition|solid\s+solution|composition\s+optimiz': 'multicomponent_alloy_systems',
    r'stability|sensitivity|uncertainty|validation|confidence|robustness|error\s+propag': 'uncertainty_minimization',
    # --- v6.5.1 NEW PATTERNS (expanded ontology pillars) ---
    r'uncertainty|sensitivity|robustness|reproducibility|bayesian|surrogate|polynomial[\s-]?chaos': 'uncertainty_minimization',
    r'keyhole|conduction[\s-]?mode|recoil|depression|denudation|oscillation': 'melt_pool_dynamics',
    r'lack[\s-]?of[\s-]?fusion|gas\s+porosity|keyhole\s+porosity|balling|hot[\s-]?crack|cold[\s-]?crack|delamination|surface[\s-]?roughness': 'defect_formation',
    r'thermal\s+strain|plastic\s+strain|distortion|warpage|stress[\s-]?relax|preheat|interlayer[\s-]?reheat': 'defect_formation',
}

LASER_QUANTITATIVE_PATTERNS = [
    r'\bmelt[\s-]?pool[\s-]?(?:depth|area|geometry)\b',
    r'\b(?:Gaussian|Flat-Top|Ring|Bessel)\s+beam\b',
    r'\bthermal[\s-]?conductivity\b', r'\babsorptivity\b', r'\breflectivity\b',
    r'\bgibbs[\s-]?free[\s-]?energy\b', r'\binterfacial[\s-]?energy\b',
    r'\bmarangoni[\s-]?convection\b', r'\bphase[\s-]?field\b',
    r'\bintermetallic[\s-]?compound\b', r'\bIMC\b', r'\bspatter\b', r'\bporosity\b',
    r'\bhigh[\s-]?entropy[\s-]?alloy\b', r'\bHEA\b', r'\bdigital[\s-]?twin\b',
    # v6.5.1 NEW — patterns for the expanded ontology concepts
    r'\bkeyhole\s+(?:mode|porosity|depth|instability)\b',
    r'\bconduction[\s-]?mode\b',
    r'\brecoil\s+pressure\b',
    r'\black[\s-]?of[\s-]?fusion\b',
    r'\bgas\s+porosity\b',
    r'\bhot\s+cracking\b',
    r'\bcold\s+cracking\b',
    r'\bsurface\s+roughness\b',
    r'\bsensitivity\s+analysis\b',
    r'\bbayesian\s+calibration\b',
    r'\bsubstrate\s+preheat',
    r'\bthermal\s+strain\b',
    r'\bplastic\s+strain\b',
    r'\bdistortion\b',
    r'\bstress\s+relaxation\b',
    r'\bpolynomial\s+chaos\b',
]

ALL_LASER_KEYWORDS = LASER_KEYWORDS


def extract_laser_concepts_from_text(text: str) -> List[str]:
    concepts = set()
    text_lower = text.lower()
    for pattern in LASER_QUANTITATIVE_PATTERNS:
        matches = re.findall(pattern, text, re.I)
        for m in matches:
            concept = m.lower().strip().rstrip('.').rstrip(',')
            if len(concept.split()) >= 1 and len(concept) > 3:
                concepts.add(concept)
    for keyword in LASER_KEYWORDS:
        if keyword in text_lower:
            concepts.add(keyword)
    return list(concepts)

def is_valid_microstructure_concept(concept: str) -> bool:
    concept_lower = concept.lower()
    has_domain = any(kw in concept_lower for kw in LASER_KEYWORDS)
    has_pattern = any(re.search(p, concept, re.I) for p in LASER_QUANTITATIVE_PATTERNS)
    generic = {'study', 'analysis', 'effect', 'role', 'investigation', 'research',
               'method', 'approach', 'paper', 'work', 'using', 'based', 'novel',
               'new', 'recent', 'various', 'different', 'significant', 'important'}
    has_generic = any(term in concept_lower.split() for term in generic)
    words = concept.split()
    if len(words) < 2 or len(words) > 10:
        return False
    return (has_domain or has_pattern) and not has_generic

def normalize_microstructure_concept(concept: str) -> str:
    concept = concept.lower().strip()
    concept = re.sub(r'\bgaussian\s+beam\b', 'laser_beam_profile', concept)
    concept = re.sub(r'\bflat[\s-]?top\s+beam\b', 'laser_beam_profile', concept)
    concept = re.sub(r'\bring\s+beam\b', 'laser_beam_profile', concept)
    concept = re.sub(r'\bbessel\s+beam\b', 'laser_beam_profile', concept)
    concept = re.sub(r'\bbeam\s+profile\b', 'laser_beam_profile', concept)
    concept = re.sub(r'\birradiance\b', 'laser_beam_profile', concept)
    concept = re.sub(r'\bmelt[\s-]?pool\s+(?:depth|area|width|geometry)\b', 'melt_pool_geometry', concept)
    concept = re.sub(r'\bmelt[\s-]?pool\b', 'melt_pool', concept)
    concept = re.sub(r'\bmarangoni\s+convection\b', 'marangoni_convection', concept)
    concept = re.sub(r'\bthermal\s+(?:distribution|field|profile)\b', 'temperature_field', concept)
    concept = re.sub(r'\bthermal\s+conductivity\b', 'thermal_conductivity', concept)
    concept = re.sub(r'\babsorptivity\b', 'absorptivity', concept)
    concept = re.sub(r'\breflectivity\b', 'absorptivity', concept)
    concept = re.sub(r'\bgibbs[\s-]?free[\s-]?energy\b', 'gibbs_free_energy', concept)
    concept = re.sub(r'\binterfacial\s+energy\b', 'interfacial_energy', concept)
    concept = re.sub(r'\bphase[\s-]?field\b', 'phase_field_method', concept)
    concept = re.sub(r'\border\s+parameter\b', 'phase_field_order_parameter', concept)
    concept = re.sub(r'\bphase\s+transformation\b', 'phase_transformation', concept)
    concept = re.sub(r'\bmicrostructure\s+evolution\b', 'microstructure_evolution', concept)
    concept = re.sub(r'\bheat\s+(?:and\s+)?mass\s+transfer\b', 'heat_mass_transfer', concept)
    concept = re.sub(r'\bspatter(?:\s+formation)?\b', 'spatter_formation', concept)
    concept = re.sub(r'\bporosity(?:\s+formation)?\b', 'porosity_formation', concept)
    concept = re.sub(r'\bresidual\s+stress\b', 'residual_stress', concept)
    concept = re.sub(r'\bhigh[\s-]?entropy\s+alloy\b', 'high_entropy_alloy', concept)
    concept = re.sub(r'\bHEA\b', 'high_entropy_alloy', concept)
    concept = re.sub(r'\bmulticomponent\s+alloy\b', 'multicomponent_alloy', concept)
    concept = re.sub(r'\bpowder\s+(?:bed|packing)\b', 'powder_bed', concept)
    concept = re.sub(r'\bparticle\s+size\s+distribution\b', 'powder_packing_density', concept)
    concept = re.sub(r'\bdigital\s+twin\b', 'physics_informed_digital_twins', concept)
    concept = re.sub(r'\bmultiphysics\s+coupling\b', 'multiphysics_coupling', concept)
    concept = re.sub(r'\bfinite\s+element\s+analysis\b', 'finite_element_analysis', concept)
    return concept


def categorize_laser_concept(concept: str) -> str:
    concept_lower = concept.lower()
    for pattern, category in LASER_DESCRIPTOR_MAPPING.items():
        if re.search(pattern, concept_lower):
            return category
    return "general"

def get_laser_category_color(concept: str, cmap_colors=None) -> str:
    if cmap_colors:
        return cmap_colors[hash(concept) % len(cmap_colors)]
    cat = categorize_laser_concept(concept)
    color_map = {
        'laser_beam_geometry': '#1f77b4',
        'phase_properties': '#ff7f0e',
        'melt_pool_dynamics': '#2ca02c',
        'defect_formation': '#d62728',
        'computational_models': '#9467bd',
        'general': '#c5b0d5',
        # --- v6.4 NEW COLORS for extended pillars ---
        'materials_microstructure': '#ec4899',                 # Pink
        'multicomponent_alloy_systems': '#06b6d4',             # Cyan
        'uncertainty_minimization': '#84cc16',                 # Lime
    }
    return color_map.get(cat, '#7f7f7f')


# ============================================================================
# ADVANCED CONCEPT RESOLVER
# ============================================================================
class AdvancedConceptResolver:
    def __init__(
        self,
        ontology: DomainOntology,
        embed_model,
        cache_max: int = 2000,
    ) -> None:
        self.ontology = ontology
        self.embed_model = embed_model
        self.resolution_cache: Dict[str, str] = {}
        self.embedding_cache: Dict[str, np.ndarray] = {}
        self._cache_max = max(100, int(cache_max))
        self.similarity_threshold = 0.85
        self.ontology_concepts_list: Optional[List[str]] = None
        self.ontology_embedding_matrix: Optional[np.ndarray] = None
        # Lock protecting both caches under ThreadPoolExecutor (max_workers=4)
        # in _process_single_row. Without it, the check-then-write pattern in
        # resolve()/resolve_batch()/_embedding_match() races: two threads can
        # compute the same embedding twice, or one thread's `del cache[k]`
        # can run between another thread's `list(keys)` and `del cache[k]`,
        # raising KeyError.
        self._cache_lock = threading.Lock()
        self._precompute_ontology_embeddings()

    def _trim_embedding_cache(self) -> None:
        if len(self.embedding_cache) > self._cache_max:
            with self._cache_lock:
                keys = list(self.embedding_cache.keys())
                for k in keys[:int(len(keys) * 0.3)]:
                    # pop(k, None) silently no-ops if another thread already
                    # evicted k while we were holding the snapshot.
                    self.embedding_cache.pop(k, None)
            gc.collect()

    def _trim_resolution_cache(self) -> None:
        if len(self.resolution_cache) > self._cache_max * 4:
            with self._cache_lock:
                keys = list(self.resolution_cache.keys())
                for k in keys[:int(len(keys) * 0.3)]:
                    self.resolution_cache.pop(k, None)

    def _precompute_ontology_embeddings(self) -> None:
        concepts: List[str] = []
        all_texts: List[str] = []
        text_counts: List[int] = []

        for canonical, node in self.ontology.concepts.items():
            concepts.append(canonical)
            texts = [canonical] + list(node.synonyms)
            all_texts.extend(texts)
            text_counts.append(len(texts))

        if not all_texts:
            self.ontology_concepts_list = []
            self.ontology_embedding_matrix = np.empty((0, 0))
            return

        with torch.no_grad():
            all_embeddings = self.embed_model.encode(
                all_texts,
                show_progress_bar=False,
                batch_size=64,
                convert_to_numpy=True,
            )

        embeddings: List[np.ndarray] = []
        idx = 0
        for count in text_counts:
            concept_embs = all_embeddings[idx:idx + count]
            embeddings.append(np.mean(concept_embs, axis=0))
            idx += count

        del all_embeddings
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.ontology_concepts_list = concepts
        self.ontology_embedding_matrix = (
            np.array(embeddings) if embeddings else np.empty((0, 0))
        )

    @timed
    def resolve(
        self, text: str, context: str = "", use_embedding: bool = True
    ) -> Optional[str]:
        self._trim_resolution_cache()
        text_lower = text.lower().strip()

        # Read under the lock so the check-then-write window is atomic;
        # single dict reads are GIL-atomic in CPython, but the *pattern*
        # ("if not cached: compute; write") is not.
        with self._cache_lock:
            cached = self.resolution_cache.get(text_lower)
        if cached is not None:
            return cached

        canonical = self.ontology.resolve_concept(text)
        if canonical:
            with self._cache_lock:
                self.resolution_cache[text_lower] = canonical
            return canonical

        canonical = self._substring_match(text_lower)
        if canonical:
            with self._cache_lock:
                self.resolution_cache[text_lower] = canonical
            return canonical

        if use_embedding and self.ontology_embedding_matrix.size > 0:
            canonical = self._embedding_match(text, context)
            if canonical:
                with self._cache_lock:
                    self.resolution_cache[text_lower] = canonical
                return canonical

        if context:
            canonical = self._context_disambiguation(text_lower, context)
            if canonical:
                with self._cache_lock:
                    self.resolution_cache[text_lower] = canonical
                return canonical

        return None

    @timed
    def resolve_batch(
        self, phrases: List[str], context: str = ""
    ) -> Dict[str, Optional[str]]:
        results: Dict[str, Optional[str]] = {}
        need_embedding: List[str] = []

        for phrase in phrases:
            phrase_lower = phrase.lower().strip()
            with self._cache_lock:
                cached = self.resolution_cache.get(phrase_lower)
            if cached is not None:
                results[phrase] = cached
                continue
            canonical = self.ontology.resolve_concept(phrase)
            if canonical:
                with self._cache_lock:
                    self.resolution_cache[phrase_lower] = canonical
                results[phrase] = canonical
                continue
            sub_match = self._substring_match(phrase_lower)
            if sub_match:
                with self._cache_lock:
                    self.resolution_cache[phrase_lower] = sub_match
                results[phrase] = sub_match
                continue
            need_embedding.append(phrase)

        if need_embedding and self.ontology_embedding_matrix.size > 0:
            query_texts = [
                p if not context else f"{p} in context of {context}"
                for p in need_embedding
            ]
            with torch.no_grad():
                query_embs = self.embed_model.encode(
                    query_texts,
                    show_progress_bar=False,
                    batch_size=64,
                    convert_to_numpy=True,
                )
            sims = cosine_similarity(query_embs, self.ontology_embedding_matrix)
            best_indices = np.argmax(sims, axis=1)
            best_scores = np.max(sims, axis=1)
            for idx, phrase in enumerate(need_embedding):
                if best_scores[idx] > self.similarity_threshold:
                    canonical = self.ontology_concepts_list[best_indices[idx]]
                    with self._cache_lock:
                        self.resolution_cache[phrase.lower().strip()] = canonical
                    results[phrase] = canonical
                else:
                    results[phrase] = None
            del query_embs, sims, best_indices, best_scores
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            for phrase in need_embedding:
                results[phrase] = None

        self._trim_resolution_cache()
        return results

    def _substring_match(self, text: str) -> Optional[str]:
        for canonical, node in self.ontology.concepts.items():
            all_forms = {canonical.lower()} | node.synonyms
            for form in all_forms:
                if form in text or text in form:
                    if len(form) > 4 and len(text) > 4:
                        return canonical
        return None

    def _embedding_match(self, text: str, context: str = "") -> Optional[str]:
        try:
            query_text = (
                text if not context else f"{text} in context of {context}"
            )

            # Cache lookup under the lock (microseconds). The expensive
            # embed_model.encode() runs OUTSIDE the lock so throughput is
            # unchanged; setdefault() then keeps the first writer's result
            # and discards any duplicate computed by a racing thread.
            with self._cache_lock:
                cached = self.embedding_cache.get(query_text)

            if cached is None:
                with torch.no_grad():
                    emb = self.embed_model.encode(
                        query_text,
                        show_progress_bar=False,
                        convert_to_numpy=True,
                    )
                with self._cache_lock:
                    # Another thread may have populated this key while we
                    # were encoding; keep whichever entry won the race.
                    self.embedding_cache.setdefault(query_text, emb)
                    cached = self.embedding_cache[query_text]

            query_emb = cached
            sims = cosine_similarity(
                [query_emb], self.ontology_embedding_matrix
            )[0]
            best_idx = int(np.argmax(sims))
            if sims[best_idx] > self.similarity_threshold:
                return self.ontology_concepts_list[best_idx]
            return None
        except Exception:
            return None
        finally:
            self._trim_embedding_cache()

    def _context_disambiguation(
        self, text: str, context: str
    ) -> Optional[str]:
        context_lower = context.lower()
        # Laser beam profile disambiguation
        if 'gaussian' in text or 'flat-top' in text or 'flat top' in text:
            return 'laser_beam_profile'
        if 'ring' in text and 'beam' in context_lower:
            return 'laser_beam_profile'
        if 'bessel' in text and 'beam' in context_lower:
            return 'laser_beam_profile'
        # Melt pool disambiguation
        if 'melt' in text and 'pool' in text:
            return 'melt_pool'
        if 'marangoni' in text:
            return 'marangoni_convection'
        # Phase field disambiguation
        if 'order' in text and 'parameter' in text:
            return 'phase_field_order_parameter'
        if 'phase' in text and 'field' in text:
            return 'phase_field_method'
        # IMC disambiguation
        if 'imc' in text or 'intermetallic' in text:
            return 'intermetallic_compounds'
        if 'cu6sn5' in text or 'ti3au' in text:
            return 'intermetallic_compounds'
        # Defect disambiguation
        if 'spatter' in text:
            return 'spatter_formation'
        if 'porosity' in text or 'pore' in text:
            return 'porosity_formation'
        # Material disambiguation
        if 'hea' in text or 'high entropy' in text:
            return 'high_entropy_alloy'
        if 'al-si-mg' in text or 'al based' in text:
            return 'multicomponent_alloy'
        if 'sn-ag-cu' in text or 'sn based' in text:
            return 'multicomponent_alloy'
        # Thermal disambiguation
        if 'irradiance' in text or 'kw/cm2' in context_lower:
            return 'laser_irradiance'
        if 'scan' in text and 'speed' in text:
            return 'scan_speed'
        return None


# ============================================================================
# ENHANCED CONCEPT EXTRACTOR (Microstructure-growth domain)
# ============================================================================
class EnhancedConceptExtractor:
    def __init__(
        self,
        ontology: DomainOntology,
        resolver: AdvancedConceptResolver,
        store_contexts: bool = False,
        store_documents: bool = True,
    ) -> None:
        self.ontology = ontology
        self.resolver = resolver
        self.concept_frequencies: Dict[str, int] = defaultdict(int)
        self.store_contexts = store_contexts
        self.store_documents = store_documents
        self.concept_contexts: Dict[str, List[str]] = defaultdict(list)
        self.document_concepts: Dict[int, List[str]] = defaultdict(list)
        self._build_extraction_patterns()
        all_keywords = self._get_all_keywords()
        if all_keywords:
            sorted_keywords = sorted(all_keywords, key=len, reverse=True)[:500]
            pattern = r'\b(' + '|'.join(
                re.escape(k) for k in sorted_keywords
            ) + r')\b'
            self._keyword_regex = re.compile(pattern, re.IGNORECASE)
        else:
            self._keyword_regex = None

    def _build_extraction_patterns(self) -> None:
        self.microstructure_patterns = [
            # Laser beam & geometry
            r'\b(?:gaussian|flat[\s-]?top|ring|bessel)\s+beam\b',
            r'\blaser[\s-]?(?:beam\s+)?profile\b',
            r'\birradiance\b',
            r'\bscan[\s-]?speed\b',
            r'\blaser[\s-]?power\b',
            r'\bbeam[\s-]?radius\b',
            # Melt pool dynamics
            r'\bmelt[\s-]?pool\b',
            r'\bmarangoni[\s-]?convection\b',
            r'\bkeyhole\b',
            r'\bthermal[\s-]?(?:gradient|distribution|field)\b',
            r'\bheat[\s-]?(?:and\s+)?mass\s+transfer\b',
            # Phase field & microstructure
            r'\border[\s-]?parameter\b',
            r'\bphase[\s-]?field\b',
            r'\bmicrostructure[\s-]?evolution\b',
            r'\bgrain[\s-]?(?:growth|refinement|morphology)\b',
            r'\bphase[\s-]?transformation\b',
            r'\bsolidification\b',
            # Materials
            r'\bmulticomponent\s+alloy\b',
            r'\bhigh[\s-]?entropy\s+alloy\b',
            r'\bHEA\b',
            r'\bAl[\s-]?(?:Si\s+)?Mg\b',
            r'\bSn[\s-]?Ag[\s-]?Cu\b',
            r'\bintermetallic\s+compound\b',
            r'\bIMC\b',
            r'\bCu6Sn5\b',
            r'\bTi3Au\b',
            r'\bTi2AlC\b',
            # Thermophysical properties
            r'\bthermal[\s-]?conductivity\b',
            r'\babsorptivit(?:y|ance)\b',
            r'\breflectivit(?:y|ance)\b',
            r'\bgibbs[\s-]?free[\s-]?energy\b',
            r'\binterfacial[\s-]?energy\b',
            r'\bsurface[\s-]?tension\b',
            r'\bspecific[\s-]?heat\b',
            r'\blatent[\s-]?heat\b',
            # Defects
            r'\bspatter\b',
            r'\bporosity\b',
            r'\bpore\s+formation\b',
            r'\black[\s-]?of[\s-]?fusion\b',
            r'\bresidual[\s-]?stress\b',
            r'\bcrack(?:ing)?\b',
            r'\bdefect[\s-]?evolution\b',
            # AM processes
            r'\bselective\s+laser\s+melting\b',
            r'\bSLM\b',
            r'\blaser\s+powder\s+bed\s+fusion\b',
            r'\bLPBF\b',
            r'\blaser[\s-]?directed\s+energy\s+deposition\b',
            r'\bLDED\b',
            r'\blaser\s+cladding\b',
            r'\badditive\s+manufacturing\b',
            r'\b3D\s+printing\b',
            # Powder bed
            r'\bpowder[\s-]?bed\b',
            r'\bparticle[\s-]?size\s+distribution\b',
            r'\bpacking[\s-]?density\b',
            # Computational methods
            r'\b(?:phase[\s-]?field|finite\s+element|fea|multiphysics)\b',
            r'\bdigital[\s-]?twin\b',
            r'\bphysics[\s-]?informed\b',
            r'\bmachine\s+learning\b',
            r'\bmolecular\s+dynamics\b',
        ]
        self.compiled_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.microstructure_patterns
        ]
        self.cause_effect_patterns = [
            r'\b(increase|decrease|enhance|reduce|suppress|promote|mitigate)\w*\s+(?:in|of)?\s*([\w\s-]+?)\s+(?:lead[s]?|result[s]?|cause[s]?|drive[s]?|influence[s]?)\s+(?:to|in|on)?\s+([\w\s-]+?)\b',
        ]
        self.compiled_cause_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.cause_effect_patterns
        ]

    @timed
    def extract_from_text(self, text: str, doc_id: int = 0, allowed_concepts: Optional[Set[str]] = None) -> List[str]:
        concepts: Set[str] = set()
        text_lower = text.lower()

        for pattern in self.compiled_patterns:
            matches = pattern.findall(text)
            for match in matches:
                if isinstance(match, tuple):
                    match = (
                        match[0] if match[0]
                        else (match[1] if len(match) > 1 else match[0])
                    )
                concept = match.lower().strip()
                if len(concept) > 3:
                    canonical = self.resolver.resolve(concept, context=text[:200])
                    if canonical:
                        if allowed_concepts is not None and canonical not in allowed_concepts:
                            continue
                        concepts.add(canonical)
                    else:
                        if allowed_concepts is not None:
                            continue
                        concepts.add(concept)

        context_concepts = self._extract_from_context_windows(text)
        if allowed_concepts is not None:
            context_concepts = {c for c in context_concepts if c in allowed_concepts}
        concepts.update(context_concepts)

        raw_concepts = set()
        for c in concepts:
            if c not in self.ontology.concepts and not self.resolver.resolve(c):
                raw_concepts.add(c)
        if raw_concepts:
            raw_list = list(raw_concepts)[:50]
            resolved_map = self.resolver.resolve_batch(raw_list, context="")
            for raw, canonical in resolved_map.items():
                if canonical:
                    if allowed_concepts is not None and canonical not in allowed_concepts:
                        continue
                    concepts.add(canonical)
                else:
                    if allowed_concepts is not None:
                        continue
                    concepts.add(raw)

        for concept in concepts:
            self.concept_frequencies[concept] += 1
            if self.store_contexts:
                self.concept_contexts[concept].append(text[:200])
        if self.store_documents:
            self.document_concepts[doc_id] = list(concepts)
        return list(concepts)

    def _extract_from_context_windows(
        self, text: str, window_size: int = 100
    ) -> Set[str]:
        if not self._keyword_regex:
            return set()
        candidate_phrases: Set[str] = set()
        text_lower = text.lower()
        match_count = 0
        for match in self._keyword_regex.finditer(text_lower):
            if match_count > 20:
                break
            match_count += 1
            start = max(0, match.start() - window_size)
            end = min(len(text), match.end() + window_size)
            local_context = text_lower[start:end]
            phrases = re.findall(
                r'\b([a-z]+(?:[-\s][a-z]+){1,3})\b', local_context
            )
            for phrase in phrases:
                if 5 <= len(phrase) <= 40:
                    canonical = self.resolver.resolve(phrase, context=local_context)
                    if canonical:
                        candidate_phrases.add(canonical)
        return candidate_phrases

    def _get_all_keywords(self) -> Set[str]:
        keywords: Set[str] = set()
        for canonical, node in self.ontology.concepts.items():
            keywords.add(canonical)
            keywords.update(node.synonyms)
        return keywords

    def extract_relationships(self, text: str) -> List[Relationship]:
        relationships: List[Relationship] = []
        for pattern in self.compiled_cause_patterns:
            matches = pattern.findall(text)
            for match in matches:
                if len(match) >= 2:
                    source = (
                        match[0] if isinstance(match[0], str) else match[1]
                    )
                    target = (
                        match[-1] if isinstance(match[-1], str) else match[0]
                    )
                    source_canon = self.resolver.resolve(source, context=text[:200])
                    target_canon = self.resolver.resolve(target, context=text[:200])
                    if (
                        source_canon and target_canon
                        and source_canon != target_canon
                    ):
                        rel = Relationship(
                            source=source_canon,
                            target=target_canon,
                            rel_type=RelationshipType.CAUSES,
                            confidence=0.7,
                            evidence=text[:150],
                        )
                        relationships.append(rel)
        return relationships

    def get_concept_frequencies(self) -> Dict[str, int]:
        return dict(self.concept_frequencies)


# ============================================================================
# REASONING-ENHANCED GRAPH BUILDER
# ============================================================================
class ReasoningEnhancedGraphBuilder:
    def __init__(
        self, ontology: DomainOntology, extractor: EnhancedConceptExtractor
    ) -> None:
        self.ontology = ontology
        self.extractor = extractor
        self.reasoning_paths: List[List[str]] = []
        self.inferred_edges: Set[Tuple[str, str]] = set()

    @timed
    def build_graph(
        self,
        all_concepts: List[List[str]],
        valid_concepts: List[str],
        concept_to_id: Dict[str, int],
        embed_model=None,
        config: Dict = None,
    ) -> nx.Graph:
        if config is None:
            config = get_adaptive_config(3000)
        nx_graph = nx.Graph()

        for c in valid_concepts:
            concept_type = self.ontology.get_concept_type(c)
            freq = self.extractor.concept_frequencies.get(c, 0)
            definition = self.ontology.get_definition(c)
            nx_graph.add_node(
                c,
                frequency=freq,
                concept_type=concept_type.value,
                definition=definition,
                degree=0,
            )

        cooccurrence_map: Dict[Tuple[str, str], int] = defaultdict(int)
        for concepts in all_concepts:
            valid_in_doc = [c for c in concepts if c in concept_to_id]
            for i in range(len(valid_in_doc)):
                for j in range(i + 1, len(valid_in_doc)):
                    u, v = valid_in_doc[i], valid_in_doc[j]
                    if u != v:
                        key = tuple(sorted([u, v]))
                        cooccurrence_map[key] += 1

        for (u, v), count in cooccurrence_map.items():
            nx_graph.add_edge(
                u, v,
                weight=count,
                cooccurrence=count,
                semantic=0,
                edge_type='cooccurrence',
                inferred=False,
            )

        if embed_model and len(valid_concepts) >= 10:
            self._add_semantic_edges(nx_graph, valid_concepts, embed_model, config)

        if st.session_state.get('use_inference', True):
            self._add_inferred_edges(nx_graph, valid_concepts)
            self._add_cause_effect_edges(nx_graph)
            self._add_hierarchical_edges(nx_graph, valid_concepts)

        self._compute_final_weights(nx_graph, config)
        return nx_graph

    def _add_semantic_edges(
        self, nx_graph: nx.Graph, valid_concepts: List[str],
        embed_model, config: Dict,
    ) -> None:
        try:
            with torch.no_grad():
                embeddings = embed_model.encode(
                    valid_concepts,
                    show_progress_bar=False,
                    batch_size=64,
                    convert_to_numpy=True,
                )
            sim_matrix = cosine_similarity(embeddings)
            sim_thresh = config.get("SIMILARITY_THRESHOLD", 0.85)
            for i, c1 in enumerate(valid_concepts):
                for j, c2 in enumerate(valid_concepts[i + 1:], start=i + 1):
                    if c1 == c2 or nx_graph.has_edge(c1, c2):
                        continue
                    sim = sim_matrix[i][j]
                    if sim > sim_thresh:
                        if nx_graph.degree(c1) < 3 or nx_graph.degree(c2) < 3:
                            nx_graph.add_edge(
                                c1, c2,
                                weight=sim * 2,
                                cooccurrence=0,
                                semantic=sim,
                                edge_type='semantic',
                                inferred=False,
                            )
            del embeddings, sim_matrix
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            st.warning(f"Semantic edge addition skipped: {e}")

    def _add_inferred_edges(
        self, nx_graph: nx.Graph, valid_concepts: List[str]
    ) -> None:
        for rel in self.ontology.relationships:
            if rel.source in valid_concepts and rel.target in valid_concepts:
                if not nx_graph.has_edge(rel.source, rel.target):
                    nx_graph.add_edge(
                        rel.source, rel.target,
                        weight=rel.confidence * 2,
                        cooccurrence=0,
                        semantic=rel.confidence,
                        edge_type=rel.rel_type.value,
                        inferred=True,
                        confidence=rel.confidence,
                    )
                    self.inferred_edges.add((rel.source, rel.target))
        self._infer_cross_domain_bridges(nx_graph, valid_concepts)

    def _infer_cross_domain_bridges(
        self, nx_graph: nx.Graph, valid_concepts: List[str]
    ) -> None:
        method_nodes = [
            c for c in valid_concepts
            if self.ontology.get_concept_type(c) == ConceptType.METHOD
        ]
        property_nodes = [
            c for c in valid_concepts
            if self.ontology.get_concept_type(c) == ConceptType.PROPERTY
        ]
        for method in method_nodes:
            for prop in property_nodes:
                if not nx_graph.has_edge(method, prop):
                    paths = self.ontology.infer_path(method, prop, max_depth=2)
                    if paths:
                        avg_confidence = 0.6
                        nx_graph.add_edge(
                            method, prop,
                            weight=avg_confidence,
                            cooccurrence=0,
                            semantic=avg_confidence,
                            edge_type='bridge',
                            inferred=True,
                            path=" -> ".join(paths[0]),
                        )
                        self.inferred_edges.add((method, prop))
                        self.reasoning_paths.append(paths[0])

    def _add_cause_effect_edges(self, nx_graph: nx.Graph) -> None:
        pass

    def _add_hierarchical_edges(
        self, nx_graph: nx.Graph, valid_concepts: List[str]
    ) -> None:
        for concept in valid_concepts:
            if concept not in self.ontology.concepts:
                continue
            node = self.ontology.concepts[concept]
            for hypernym in node.hypernyms:
                if (
                    hypernym in valid_concepts
                    and not nx_graph.has_edge(concept, hypernym)
                ):
                    nx_graph.add_edge(
                        concept, hypernym,
                        weight=1.0, cooccurrence=0, semantic=0.95,
                        edge_type='hypernym', inferred=True,
                    )
            for hyponym in node.hyponyms:
                if (
                    hyponym in valid_concepts
                    and not nx_graph.has_edge(concept, hyponym)
                ):
                    nx_graph.add_edge(
                        concept, hyponym,
                        weight=1.0, cooccurrence=0, semantic=0.95,
                        edge_type='hyponym', inferred=True,
                    )

    def _compute_final_weights(
        self, nx_graph: nx.Graph, config: Dict
    ) -> None:
        cooc_weight = config.get("COOCCURRENCE_WEIGHT", 0.7)
        sem_weight = config.get("SEMANTIC_WEIGHT", 0.2)
        inf_weight = config.get("INFERENCE_WEIGHT", 0.1)
        for u, v, data in nx_graph.edges(data=True):
            cooc = data.get('cooccurrence', 0)
            sem = data.get('semantic', 0)
            inf = 1.0 if data.get('inferred', False) else 0
            conf = data.get('confidence', 0.5)
            data['weight'] = (
                cooc_weight * cooc
                + sem_weight * sem
                + inf_weight * inf * conf
            )


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================
def compute_text_hash(text: str) -> str:
    return hashlib.md5(text.encode('utf-8')).hexdigest()


def get_adaptive_config(num_abstracts: int) -> Dict[str, Any]:
    if num_abstracts <= 50:
        return {
            "MIN_CONCEPT_FREQ": 2, "MIN_CONCEPT_LENGTH_WORDS": 2,
            "MIN_DEGREE": 1, "USE_SEMANTIC_CLUSTERING": True,
            "SIMILARITY_THRESHOLD": 0.72, "COOCCURRENCE_WEIGHT": 0.5,
            "SEMANTIC_WEIGHT": 0.5, "CLUSTER_SIMILARITY": 0.75,
            "TOP_N_CONCEPTS": 200, "MAX_CONCEPT_LENGTH": 6,
            "INFERENCE_WEIGHT": 0.1,
        }
    elif num_abstracts <= 500:
        return {
            "MIN_CONCEPT_FREQ": 3, "MIN_CONCEPT_LENGTH_WORDS": 2,
            "MIN_DEGREE": 2, "USE_SEMANTIC_CLUSTERING": True,
            "SIMILARITY_THRESHOLD": 0.78, "COOCCURRENCE_WEIGHT": 0.6,
            "SEMANTIC_WEIGHT": 0.3, "CLUSTER_SIMILARITY": 0.72,
            "TOP_N_CONCEPTS": 500, "MAX_CONCEPT_LENGTH": 8,
            "INFERENCE_WEIGHT": 0.1,
        }
    else:
        return {
            "MIN_CONCEPT_FREQ": 5, "MIN_CONCEPT_LENGTH_WORDS": 2,
            "MIN_DEGREE": 3, "USE_SEMANTIC_CLUSTERING": False,
            "SIMILARITY_THRESHOLD": 0.85, "COOCCURRENCE_WEIGHT": 0.7,
            "SEMANTIC_WEIGHT": 0.2, "CLUSTER_SIMILARITY": 0.68,
            "TOP_N_CONCEPTS": 1000, "MAX_CONCEPT_LENGTH": 10,
            "INFERENCE_WEIGHT": 0.1,
        }


@st.cache_resource(show_spinner=False)
def load_embedding_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        return SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2", device=device
        )
    except Exception as e:
        st.error(f"Embedding model error: {e}")
        return SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2", device="cpu"
        )


# ============================================================================
# CONCEPT DISTILLATION (Memory-safe)
# ============================================================================
def compute_concept_distillation(
    valid_concepts: List[str],
    concept_abstract_map: Dict[str, List[int]],
    all_texts: Union[List[str], Dict[int, str]],
    max_docs_per_concept: int = 30,
) -> pd.DataFrame:
    distill_data: List[Dict[str, Any]] = []
    doc_corpus: List[str] = []

    texts_is_dict = isinstance(all_texts, dict)
    n_texts = len(all_texts)

    for c in valid_concepts:
        doc_indices = concept_abstract_map.get(c, [])
        if max_docs_per_concept and len(doc_indices) > max_docs_per_concept:
            doc_indices = doc_indices[:max_docs_per_concept]
        if texts_is_dict:
            doc_text = " ".join([
                all_texts[i] for i in doc_indices
                if i in all_texts
            ])
        else:
            doc_text = " ".join([
                all_texts[i] for i in doc_indices
                if isinstance(i, int) and 0 <= i < n_texts
            ])
        doc_corpus.append(doc_text)

    tfidf = TfidfVectorizer(
        analyzer='word', ngram_range=(1, 2),
        stop_words='english', max_features=2000,
    )
    try:
        if any(doc_corpus) and any(t.strip() for t in doc_corpus):
            tfidf_matrix = tfidf.fit_transform(doc_corpus)
            tfidf_scores = tfidf_matrix.max(axis=1).A1
            del tfidf_matrix
        else:
            tfidf_scores = np.ones(len(valid_concepts))
    except Exception:
        tfidf_scores = np.ones(len(valid_concepts))
    gc.collect()

    embed_model = load_embedding_model()

    for i, c in enumerate(valid_concepts):
        freq = len(concept_abstract_map.get(c, []))
        semantic_density = float(tfidf_scores[i])
        coherence = 0.0
        if freq > 1 and doc_corpus[i].strip():
            try:
                words = doc_corpus[i].split()[:20]
                with torch.no_grad():
                    concept_embeddings = embed_model.encode(
                        words, show_progress_bar=False,
                        batch_size=16, convert_to_numpy=True,
                    )
                if len(concept_embeddings) > 1:
                    sim_matrix = cosine_similarity(concept_embeddings)
                    coherence = float(np.mean(
                        sim_matrix[np.triu_indices_from(sim_matrix, k=1)]
                    ))
                    del sim_matrix
                del concept_embeddings, words
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                coherence = 0.0
        distill_data.append({
            "concept": c,
            "frequency": freq,
            "tfidf_weight": semantic_density,
            "semantic_density": semantic_density,
            "coherence_score": float(coherence),
            "distillation_efficiency": float(
                semantic_density * np.log1p(freq) * (0.5 + 0.5 * coherence)
            ),
        })

    del doc_corpus
    gc.collect()
    return pd.DataFrame(distill_data).sort_values(
        "distillation_efficiency", ascending=False
    )


# ============================================================================
# LEGACY GRAPH CONSTRUCTION (FALLBACK)
# ============================================================================
def build_hybrid_graph(
    all_concepts: List[List[str]],
    valid_concepts: List[str],
    concept_to_id: Dict[str, int],
    embed_model=None,
    config: Dict = None,
    ontology: DomainOntology = None,
) -> nx.Graph:
    if config is None:
        config = get_adaptive_config(3000)
    nx_graph = nx.Graph()
    for c in valid_concepts:
        concept_type = ontology.get_concept_type(c).value if ontology else 'general'
        definition = ontology.get_definition(c) if ontology else ''
        nx_graph.add_node(
            c, frequency=0, concept_type=concept_type, definition=definition,
        )
    for concepts in all_concepts:
        valid_in_doc = [c for c in concepts if c in concept_to_id]
        for i in range(len(valid_in_doc)):
            for j in range(i + 1, len(valid_in_doc)):
                u, v = valid_in_doc[i], valid_in_doc[j]
                if nx_graph.has_edge(u, v):
                    nx_graph[u][v]['weight'] += 1
                    nx_graph[u][v]['cooccurrence'] += 1
                else:
                    nx_graph.add_edge(
                        u, v, weight=1, cooccurrence=1, semantic=0,
                        edge_type='cooccurrence',
                    )
                nx_graph.nodes[u]['frequency'] = (
                    nx_graph.nodes[u].get('frequency', 0) + 1
                )
                nx_graph.nodes[v]['frequency'] = (
                    nx_graph.nodes[v].get('frequency', 0) + 1
                )
    if embed_model and len(valid_concepts) >= 10:
        try:
            with torch.no_grad():
                embeddings = embed_model.encode(
                    valid_concepts, show_progress_bar=False,
                    batch_size=64, convert_to_numpy=True,
                )
            sim_matrix = cosine_similarity(embeddings)
            sim_thresh = config.get("SIMILARITY_THRESHOLD", 0.85)
            for i, c1 in enumerate(valid_concepts):
                for j, c2 in enumerate(valid_concepts[i + 1:], start=i + 1):
                    if c1 == c2 or nx_graph.has_edge(c1, c2):
                        continue
                    sim = sim_matrix[i][j]
                    if sim > sim_thresh and (
                        nx_graph.degree(c1) < 3 or nx_graph.degree(c2) < 3
                    ):
                        nx_graph.add_edge(
                            c1, c2, weight=sim * 2, cooccurrence=0,
                            semantic=sim, edge_type='semantic',
                        )
            del embeddings, sim_matrix
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            st.warning(f"Semantic edge addition skipped: {e}")
    cooc_weight = config.get("COOCCURRENCE_WEIGHT", 0.9)
    sem_weight = config.get("SEMANTIC_WEIGHT", 0.1)
    for u, v, data in nx_graph.edges(data=True):
        cooc = data.get('cooccurrence', 0)
        sem = data.get('semantic', 0)
        data['weight'] = cooc_weight * cooc + sem_weight * sem
    return nx_graph


def sample_edges_for_training(
    nx_graph: nx.Graph,
    valid_concepts: List[str],
    concept_to_id: Dict[str, int],
    config: Dict = None,
    memory_safe: bool = False,
) -> Tuple[List[Tuple], List[Tuple]]:
    pos_pairs = [(concept_to_id[u], concept_to_id[v]) for u, v in nx_graph.edges()]
    neg_pairs: List[Tuple[int, int]] = []
    n_nodes = len(valid_concepts)
    if n_nodes < 3:
        return pos_pairs, neg_pairs
    if memory_safe:
        target_negs = min(len(pos_pairs) * 2 if pos_pairs else 30, 2000)
    else:
        target_negs = min(len(pos_pairs) * 3 if pos_pairs else 30, 5000)
    attempts = 0
    max_attempts = 50000
    if memory_safe:
        path_lengths = {}
    else:
        try:
            path_lengths = dict(nx.all_pairs_shortest_path_length(nx_graph, cutoff=3))
        except Exception:
            path_lengths = {}
    while len(neg_pairs) < target_negs and attempts < max_attempts:
        u_idx, v_idx = np.random.choice(n_nodes, 2, replace=False)
        u_c, v_c = valid_concepts[u_idx], valid_concepts[v_idx]
        if nx_graph.has_edge(u_c, v_c):
            attempts += 1
            continue
        dist = path_lengths.get(u_c, {}).get(v_c, 999)
        if dist == 2 or dist == 3:
            neg_pairs.append((int(u_idx), int(v_idx)))
        elif dist == 999 and np.random.rand() < 0.1:
            neg_pairs.append((int(u_idx), int(v_idx)))
        attempts += 1
    while len(neg_pairs) < target_negs:
        u_idx, v_idx = np.random.choice(n_nodes, 2, replace=False)
        if not nx_graph.has_edge(valid_concepts[u_idx], valid_concepts[v_idx]):
            neg_pairs.append((int(u_idx), int(v_idx)))
    return pos_pairs, neg_pairs


# ============================================================================
# GNN MODEL
# ============================================================================
class SparseGraphSAGE(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, hidden_dim)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, adj_indices, adj_values, num_nodes, h,
        pos_u, pos_v, neg_u, neg_v,
    ):
        A = sparse.FloatTensor(
            adj_indices, adj_values, torch.Size([num_nodes, num_nodes])
        ).to(h.device)
        deg = torch.sparse.sum(A, dim=1).to_dense().clamp(min=1)
        deg_inv = 1.0 / deg
        h1 = F.relu(
            self.lin1(torch.sparse.mm(A, h) * deg_inv.unsqueeze(1))
        )
        h2 = self.lin2(torch.sparse.mm(A, h1) * deg_inv.unsqueeze(1))
        pos_scores = self.decoder(
            torch.cat([h2[pos_u], h2[pos_v]], dim=1)
        ).squeeze(1)
        neg_scores = self.decoder(
            torch.cat([h2[neg_u], h2[neg_v]], dim=1)
        ).squeeze(1)
        return pos_scores, neg_scores, h2


# ============================================================================
# MICROTRANSFORMER #2: LatentMoE KG‑RAG EXTRACTOR
# ============================================================================
class LatentMoEKGExtractor(nn.Module):
    def __init__(self, num_nodes, num_edge_types, d_model=96, latent_dim=24,
                 n_experts=32, top_k=4, num_heads=4, num_layers=2):
        super().__init__()
        self.node_embedding = nn.Embedding(num_nodes, d_model)
        self.edge_embedding = nn.Embedding(num_edge_types, d_model)

        self.down_proj = nn.Linear(d_model, latent_dim, bias=False)
        self.up_proj = nn.Linear(latent_dim, d_model, bias=False)

        self.router = nn.Linear(latent_dim, n_experts)
        self.experts = nn.ModuleList([nn.Linear(latent_dim, latent_dim) for _ in range(n_experts)])
        self.top_k = top_k
        self.n_experts = n_experts

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, batch_first=True,
            dim_feedforward=d_model * 2, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(d_model, d_model)

    def forward(self, node_seq, edge_seq, router_prior=None):
        node_emb = self.node_embedding(node_seq)
        if edge_seq.size(1) > 0:
            edge_emb = self.edge_embedding(edge_seq)
            node_emb[:, 1:, :] = node_emb[:, 1:, :] + edge_emb

        batch_size, seq_len, d_model = node_emb.shape
        latent_repr = self.down_proj(node_emb)

        flat_latent = latent_repr.view(batch_size * seq_len, -1)
        router_logits = self.router(flat_latent)
        if router_prior is not None:
            router_logits = router_logits + router_prior.to(router_logits.device)
        routing_weights = F.softmax(router_logits, dim=-1)
        topk_weights, topk_indices = torch.topk(routing_weights, self.top_k, dim=-1)
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-6)

        expert_outputs = torch.stack([self.experts[i](flat_latent) for i in range(self.n_experts)], dim=0)
        token_indices = torch.arange(batch_size * seq_len, device=flat_latent.device).unsqueeze(1).expand(-1, self.top_k)
        selected = expert_outputs[topk_indices, token_indices, :]
        weighted = topk_weights.unsqueeze(-1) * selected
        moe_output_flat = weighted.sum(dim=1)

        moe_output = moe_output_flat.view(batch_size, seq_len, -1)
        node_emb = node_emb + self.up_proj(moe_output)
        out = self.transformer(node_emb)
        out = self.output_proj(out)
        return out, routing_weights.view(batch_size, seq_len, -1)


def train_gnn(
    node_features, nx_graph, concept_to_id, pos_pairs, neg_pairs,
    progress_callback=None, epochs: int = 50, lr: float = 1e-3,
):
    num_nodes = len(concept_to_id)
    in_dim = node_features.shape[1] if node_features.numel() > 0 else 384
    if not pos_pairs:
        nodes = list(concept_to_id.values())
        if len(nodes) >= 2:
            pos_pairs = [(nodes[0], nodes[1])]
        else:
            raise ValueError("Cannot train GNN with fewer than 2 concepts")
    unique_edges = {(min(u, v), max(u, v)) for u, v in pos_pairs}
    src_adj = torch.tensor([u for u, v in unique_edges], dtype=torch.long)
    dst_adj = torch.tensor([v for u, v in unique_edges], dtype=torch.long)
    adj_indices = torch.stack([src_adj, dst_adj], dim=0)
    adj_values = torch.ones(adj_indices.shape[1], dtype=torch.float32)
    target_device = (
        node_features.device if node_features.numel() > 0
        else torch.device('cpu')
    )
    pos_u = torch.tensor(
        [p[0] for p in pos_pairs], dtype=torch.long, device=target_device
    )
    pos_v = torch.tensor(
        [p[1] for p in pos_pairs], dtype=torch.long, device=target_device
    )
    neg_u = (
        torch.tensor(
            [n[0] for n in neg_pairs], dtype=torch.long, device=target_device
        )
        if neg_pairs
        else torch.tensor([], dtype=torch.long, device=target_device)
    )
    neg_v = (
        torch.tensor(
            [n[1] for n in neg_pairs], dtype=torch.long, device=target_device
        )
        if neg_pairs
        else torch.tensor([], dtype=torch.long, device=target_device)
    )
    model = SparseGraphSAGE(in_dim=in_dim, hidden_dim=128).to(target_device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        if len(neg_pairs) == 0:
            pos_out, _, _ = model(
                adj_indices, adj_values, num_nodes, node_features,
                pos_u, pos_v, pos_u[:1], pos_v[:1],
            )
            loss = criterion(pos_out, torch.ones_like(pos_out)) * 0.5
        else:
            pos_out, neg_out, _ = model(
                adj_indices, adj_values, num_nodes, node_features,
                pos_u, pos_v, neg_u, neg_v,
            )
            pos_loss = criterion(pos_out, torch.ones_like(pos_out))
            neg_loss = criterion(neg_out, torch.zeros_like(neg_out))
            loss = 0.5 * (pos_loss + neg_loss)
        loss.backward()
        optimizer.step()
        if progress_callback and epoch % 10 == 0:
            progress_callback(epoch, loss.item())
    model.eval()
    with torch.no_grad():
        _, _, final_embeddings = model(
            adj_indices, adj_values, num_nodes, node_features,
            pos_u[:1], pos_v[:1],
            neg_u[:1] if len(neg_pairs) > 0 else pos_u[:1],
            neg_v[:1] if len(neg_pairs) > 0 else pos_v[:1],
        )
    return model, final_embeddings.cpu(), adj_indices.cpu(), adj_values.cpu()


# ============================================================================
# RESEARCH DIRECTION SCORING
# ============================================================================
def compute_research_direction_scores(
    model, node_features, final_emb, nx_graph,
    valid_concepts, concept_properties, ridge,
    embed_model, n_samples: int = 5000,
) -> pd.DataFrame:
    n_concepts = len(valid_concepts)
    if n_concepts < 3:
        return pd.DataFrame()
    u_ids = np.random.randint(
        n_concepts, size=min(n_samples, n_concepts * 5)
    )
    v_ids = np.random.randint(
        n_concepts, size=min(n_samples, n_concepts * 5)
    )
    candidate_pairs: List[Tuple[int, int, str, str]] = []
    for u_idx, v_idx in zip(u_ids, v_ids):
        if u_idx == v_idx:
            continue
        u_c, v_c = valid_concepts[u_idx], valid_concepts[v_idx]
        if nx_graph.has_edge(u_c, v_c):
            continue
        candidate_pairs.append((int(u_idx), int(v_idx), u_c, v_c))
    if not candidate_pairs:
        return pd.DataFrame()
    u_tensor = torch.tensor([p[0] for p in candidate_pairs], dtype=torch.long)
    v_tensor = torch.tensor([p[1] for p in candidate_pairs], dtype=torch.long)
    model.eval()
    with torch.no_grad():
        pair_features = torch.cat(
            [final_emb[u_tensor], final_emb[v_tensor]], dim=1
        )
        gnn_logits = model.decoder(pair_features).squeeze(1)
        gnn_scores = torch.sigmoid(gnn_logits).numpy()
    with torch.no_grad():
        emb_np = embed_model.encode(
            valid_concepts, show_progress_bar=False,
            batch_size=64, convert_to_numpy=True,
        )
    cos_sims = np.sum(
        emb_np[u_tensor.numpy()] * emb_np[v_tensor.numpy()], axis=1
    )
    results: List[Dict[str, Any]] = []
    for i, (u_idx, v_idx, u_c, v_c) in enumerate(candidate_pairs):
        p_u = concept_properties.get(u_c, 0)
        p_v = concept_properties.get(v_c, 0)
        expected_improvement = 0
        if ridge is not None and (p_u > 0 or p_v > 0):
            try:
                expected_improvement = float(
                    ridge.predict([[p_u, p_v, 1.0]])[0]
                )
            except Exception:
                expected_improvement = max(p_u, p_v) * 1.05
        semantic_novelty = 1.0 - cos_sims[i]
        feasibility = (
            np.exp(-0.5 * semantic_novelty)
            * (1.0 if (p_u > 0 or p_v > 0) else 0.6)
        )
        alpha = {'gnn': 0.4, 'novelty': 0.3, 'gain': 0.2, 'feas': -0.1}
        norm_gain = (
            np.clip((expected_improvement - 50) / 200, 0, 1)
            if expected_improvement > 0 else 0
        )
        D_uv = (
            alpha['gnn'] * gnn_scores[i]
            + alpha['novelty'] * semantic_novelty
            + alpha['gain'] * norm_gain
            + alpha['feas'] * (1.0 - feasibility)
        )
        results.append({
            'concept_u': u_c, 'concept_v': v_c,
            'gnn_affinity': float(gnn_scores[i]),
            'semantic_novelty': float(semantic_novelty),
            'expected_property_gain': expected_improvement,
            'feasibility_score': float(feasibility),
            'composite_score': float(D_uv),
        })
    df = pd.DataFrame(results).sort_values('composite_score', ascending=False)
    del emb_np
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return df.head(min(100, len(df)))


# ============================================================================
# MATHEMATICAL VALIDATION
# ============================================================================
def validate_graph_metrics(
    nx_graph: nx.Graph, valid_concepts: List[str]
) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    if nx_graph.number_of_nodes() < 3:
        return metrics
    try:
        from networkx.algorithms import community
        partition = list(community.greedy_modularity_communities(nx_graph))
        metrics["modularity"] = community.modularity(nx_graph, partition)
        metrics["n_communities"] = len(partition)
    except Exception:
        metrics["modularity"] = 0.0
        metrics["n_communities"] = 0
    try:
        embed_model = load_embedding_model()
        with torch.no_grad():
            embeddings = embed_model.encode(
                valid_concepts, show_progress_bar=False,
                batch_size=64, convert_to_numpy=True,
            )
        if len(valid_concepts) >= 3:
            labels = np.zeros(len(valid_concepts))
            for i, c in enumerate(valid_concepts):
                for idx, comm in enumerate(
                    partition if 'partition' in locals() else [[]]
                ):
                    if c in comm:
                        labels[i] = idx
                        break
            metrics["silhouette_score"] = silhouette_score(embeddings, labels)
        else:
            metrics["silhouette_score"] = 0.0
        del embeddings
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        metrics["silhouette_score"] = 0.0
    weights = [d.get('weight', 1) for _, _, d in nx_graph.edges(data=True)]
    if len(weights) > 10:
        p_values = []
        for w in weights[:50]:
            permuted = np.random.permutation(weights)
            p_values.append(np.sum(permuted >= w) / len(weights))
        metrics["edge_significance_p_mean"] = float(np.mean(p_values))
        metrics["edge_significant_count"] = int(
            sum(1 for p in p_values if p < 0.05)
        )
    else:
        metrics["edge_significance_p_mean"] = 1.0
        metrics["edge_significant_count"] = 0
    try:
        metrics["avg_betweenness"] = np.mean(
            list(nx.betweenness_centrality(nx_graph).values())
        )
        metrics["avg_closeness"] = np.mean(
            list(nx.closeness_centrality(nx_graph).values())
        )
    except Exception:
        pass
    return metrics


@st.cache_data(ttl=3600)
def compute_bootstrap_ci(
    scores: np.ndarray, n_bootstrap: int = 500, alpha: float = 0.05
) -> Tuple[float, float, float]:
    if len(scores) < 2:
        return float(np.mean(scores)), 0.0, 0.0
    boot_means: List[float] = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(scores, size=len(scores), replace=True)
        boot_means.append(float(np.mean(sample)))
    ci_low = float(np.percentile(boot_means, 100 * alpha / 2))
    ci_high = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return float(np.mean(scores)), ci_low, ci_high


# ============================================================================
# ADVANCED ANALYTICS (CACHED)
# ============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def detect_keyword_bursts(
    df_filtered: pd.DataFrame,
    valid_concepts: List[str],
    concept_abstract_map: Dict[str, List[int]],
    text_columns: List[str],
    burst_threshold: float = 2.0,
) -> pd.DataFrame:
    if "Year" not in df_filtered.columns or df_filtered["Year"].isna().all():
        return pd.DataFrame()
    years = df_filtered["Year"].dropna().astype(int)
    if len(years.unique()) < 3:
        return pd.DataFrame()
    year_range = sorted(years.unique())
    burst_data: List[Dict[str, Any]] = []
    for concept in valid_concepts:
        doc_indices = concept_abstract_map.get(concept, [])
        if len(doc_indices) < 5:
            continue
        concept_years: List[int] = []
        for idx in doc_indices:
            if (
                idx < len(df_filtered)
                and pd.notna(df_filtered.iloc[idx].get("Year"))
            ):
                concept_years.append(int(df_filtered.iloc[idx]["Year"]))
        if len(concept_years) < 3:
            continue
        year_counts = Counter(concept_years)
        counts = [year_counts.get(y, 0) for y in year_range]
        if len(counts) < 3:
            continue
        window = max(2, len(counts) // 5)
        moving_avg = pd.Series(counts).rolling(
            window=window, min_periods=1
        ).mean()
        burst_scores: List[float] = []
        for i in range(window, len(counts)):
            if moving_avg.iloc[i - 1] > 0:
                ratio = counts[i] / max(moving_avg.iloc[i - 1], 0.1)
                burst_scores.append(float(ratio))
        if burst_scores:
            max_burst = max(burst_scores)
            burst_year = year_range[window + burst_scores.index(max_burst)]
            if max_burst >= burst_threshold:
                burst_data.append({
                    "concept": concept,
                    "burst_score": round(max_burst, 2),
                    "burst_year": burst_year,
                    "total_mentions": len(concept_years),
                    "year_range": f"{min(concept_years)}-{max(concept_years)}",
                })
    return pd.DataFrame(burst_data).sort_values(
        "burst_score", ascending=False
    )


@st.cache_data(ttl=3600, show_spinner=False)
def detect_semantic_drift(
    df_filtered: pd.DataFrame,
    valid_concepts: List[str],
    concept_abstract_map: Dict[str, List[int]],
    text_columns: List[str],
    early_fraction: float = 0.3,
    late_fraction: float = 0.3,
) -> pd.DataFrame:
    if "Year" not in df_filtered.columns or df_filtered["Year"].isna().all():
        return pd.DataFrame()
    years = df_filtered["Year"].dropna().astype(int)
    if len(years.unique()) < 4:
        return pd.DataFrame()
    embed_model = load_embedding_model()
    sorted_years = sorted(years.unique())
    n_years = len(sorted_years)
    early_cutoff = sorted_years[int(n_years * early_fraction)]
    late_cutoff = sorted_years[int(n_years * (1 - late_fraction))]
    drift_data: List[Dict[str, Any]] = []
    for concept in valid_concepts:
        doc_indices = concept_abstract_map.get(concept, [])
        if len(doc_indices) < 10:
            continue
        early_texts: List[str] = []
        late_texts: List[str] = []
        for idx in doc_indices:
            if idx >= len(df_filtered):
                continue
            row = df_filtered.iloc[idx]
            year = row.get("Year")
            if pd.isna(year):
                continue
            year = int(year)
            text = " ".join([
                str(row.get(col, ""))
                for col in text_columns if pd.notna(row.get(col))
            ])
            if year <= early_cutoff:
                early_texts.append(text)
            elif year >= late_cutoff:
                late_texts.append(text)
        if len(early_texts) < 3 or len(late_texts) < 3:
            continue
        try:
            with torch.no_grad():
                early_emb = embed_model.encode(
                    early_texts, show_progress_bar=False,
                    batch_size=32, convert_to_numpy=True,
                )
                late_emb = embed_model.encode(
                    late_texts, show_progress_bar=False,
                    batch_size=32, convert_to_numpy=True,
                )
            early_centroid = np.mean(early_emb, axis=0)
            late_centroid = np.mean(late_emb, axis=0)
            drift = 1.0 - cosine_similarity(
                [early_centroid], [late_centroid]
            )[0][0]
            drift_data.append({
                "concept": concept,
                "semantic_drift": round(float(drift), 4),
                "early_papers": len(early_texts),
                "late_papers": len(late_texts),
                "early_period": f"{sorted_years[0]}-{early_cutoff}",
                "late_period": f"{late_cutoff}-{sorted_years[-1]}",
            })
            del early_emb, late_emb
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            continue
    return pd.DataFrame(drift_data).sort_values(
        "semantic_drift", ascending=False
    )


@st.cache_data(ttl=3600, show_spinner=False)
def build_concept_genealogy(
    _nx_graph: nx.Graph,
    valid_concepts: List[str],
    concept_abstract_map: Dict[str, List[int]],
) -> pd.DataFrame:
    if _nx_graph.number_of_nodes() < 5:
        return pd.DataFrame()
    try:
        pagerank = nx.pagerank(_nx_graph, weight='weight')
    except Exception:
        pagerank = {n: 1.0 for n in _nx_graph.nodes()}
    try:
        betweenness = nx.betweenness_centrality(_nx_graph, weight='weight')
    except Exception:
        betweenness = {n: 0.0 for n in _nx_graph.nodes()}
    genealogy_data: List[Dict[str, Any]] = []
    for concept in valid_concepts:
        if concept not in _nx_graph:
            continue
        pr = pagerank.get(concept, 0)
        bc = betweenness.get(concept, 0)
        freq = len(concept_abstract_map.get(concept, []))
        degree = _nx_graph.degree(concept)
        if (
            pr > np.percentile(list(pagerank.values()), 75)
            and degree > np.percentile(
                [_nx_graph.degree(n) for n in _nx_graph.nodes()], 75
            )
        ):
            generation = "Foundational (Parent)"
        elif (
            pr < np.percentile(list(pagerank.values()), 25)
            and degree < np.percentile(
                [_nx_graph.degree(n) for n in _nx_graph.nodes()], 25
            )
        ):
            generation = "Emerging (Child)"
        else:
            generation = "Intermediate"
        genealogy_data.append({
            "concept": concept,
            "pagerank": round(pr, 5),
            "betweenness": round(bc, 5),
            "frequency": freq,
            "degree": degree,
            "generation": generation,
        })
    return pd.DataFrame(genealogy_data).sort_values(
        "pagerank", ascending=False
    )


@st.cache_data(ttl=3600, show_spinner=False)
def detect_cross_domain_bridges(
    _nx_graph: nx.Graph,
    valid_concepts: List[str],
    concept_abstract_map: Dict[str, List[int]],
) -> pd.DataFrame:
    _BRIDGE_COLUMNS = [
        "concept", "bridge_score", "betweenness",
        "connected_categories", "categories",
        "degree", "own_category",
    ]
    if _nx_graph.number_of_nodes() < 5:
        return pd.DataFrame(columns=_BRIDGE_COLUMNS)
    category_map = {c: categorize_laser_concept(c) for c in valid_concepts}
    try:
        betweenness = nx.betweenness_centrality(_nx_graph, weight='weight')
    except Exception:
        betweenness = {n: 0.0 for n in _nx_graph.nodes()}
    bridge_data: List[Dict[str, Any]] = []
    for concept in valid_concepts:
        if concept not in _nx_graph:
            continue
        neighbors = list(_nx_graph.neighbors(concept))
        if len(neighbors) < 2:
            continue
        own_cat = category_map.get(concept, 'general')
        neighbor_cats = [category_map.get(n, 'general') for n in neighbors]
        unique_cats = set(neighbor_cats)
        if len(unique_cats) < 2:
            continue
        bridge_score = betweenness.get(concept, 0) * len(unique_cats)
        bridge_data.append({
            "concept": concept,
            "bridge_score": round(bridge_score, 4),
            "betweenness": round(betweenness.get(concept, 0), 4),
            "connected_categories": len(unique_cats),
            "categories": ", ".join(sorted(unique_cats)),
            "degree": len(neighbors),
            "own_category": own_cat,
        })
    if not bridge_data:
        return pd.DataFrame(columns=_BRIDGE_COLUMNS)
    df = pd.DataFrame(bridge_data)
    if "bridge_score" not in df.columns:
        df["bridge_score"] = 0.0
    return df.sort_values("bridge_score", ascending=False).reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner=False)
def analyze_network_motifs(_nx_graph: nx.Graph) -> Dict[str, Any]:
    if _nx_graph.number_of_nodes() < 3:
        return {}
    motifs: Dict[str, Any] = {}
    try:
        triangles = nx.triangles(_nx_graph)
        motifs["total_triangles"] = sum(triangles.values()) // 3
        motifs["avg_triangles_per_node"] = round(
            np.mean(list(triangles.values())), 2
        )
        motifs["nodes_in_triangles"] = sum(
            1 for v in triangles.values() if v > 0
        )
    except Exception:
        motifs["total_triangles"] = 0
    try:
        cliques = list(nx.find_cliques(_nx_graph))
        clique_sizes = [len(c) for c in cliques]
        motifs["total_cliques"] = len(cliques)
        motifs["max_clique_size"] = max(clique_sizes) if clique_sizes else 0
        motifs["avg_clique_size"] = (
            round(np.mean(clique_sizes), 2) if clique_sizes else 0
        )
        motifs["4cliques"] = sum(1 for c in clique_sizes if c >= 4)
    except Exception:
        motifs["total_cliques"] = 0
    try:
        clustering = nx.clustering(_nx_graph)
        stars: List[Tuple[str, int, float]] = []
        for node in _nx_graph.nodes():
            deg = _nx_graph.degree(node)
            clust = clustering.get(node, 0)
            if deg >= 5 and clust < 0.2:
                stars.append((node, deg, clust))
        stars.sort(key=lambda x: x[1], reverse=True)
        motifs["star_motifs"] = len(stars)
        motifs["top_stars"] = stars[:10]
    except Exception:
        motifs["star_motifs"] = 0
    return motifs


# ============================================================================
# CENTRALITY & DEGREE DISTRIBUTION
# ============================================================================
def compute_centrality_comparison(
    nx_graph: nx.Graph, valid_concepts: List[str]
) -> pd.DataFrame:
    if nx_graph.number_of_nodes() < 3:
        return pd.DataFrame()
    centrality_data: List[Dict[str, Any]] = []
    try:
        degree_c = dict(nx_graph.degree())
        betweenness_c = nx.betweenness_centrality(nx_graph, weight='weight')
        closeness_c = nx.closeness_centrality(nx_graph)
        eigenvector_c = nx.eigenvector_centrality(
            nx_graph, weight='weight', max_iter=1000
        )
        pagerank_c = nx.pagerank(nx_graph, weight='weight')
        for concept in valid_concepts:
            if concept not in nx_graph:
                continue
            centrality_data.append({
                "concept": concept,
                "degree": degree_c.get(concept, 0),
                "betweenness": round(betweenness_c.get(concept, 0), 5),
                "closeness": round(closeness_c.get(concept, 0), 5),
                "eigenvector": round(eigenvector_c.get(concept, 0), 5),
                "pagerank": round(pagerank_c.get(concept, 0), 5),
            })
    except Exception as e:
        st.warning(f"Centrality computation error: {e}")
    return pd.DataFrame(centrality_data)


def plot_degree_distribution(
    nx_graph: nx.Graph, theme: Dict = None
) -> go.Figure:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    degrees = [d for n, d in nx_graph.degree()]
    if len(degrees) < 3:
        return go.Figure()
    degree_counts = Counter(degrees)
    x = sorted(degree_counts.keys())
    y = [degree_counts[k] for k in x]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y, mode='markers', name='Degree Distribution',
        marker=dict(size=10, color=theme.get('highlight_bg', '#ff6b6b')),
    ))
    fig.update_layout(
        title="Degree Distribution (Log-Log)",
        xaxis_type="log", yaxis_type="log",
        xaxis_title="Degree (k)", yaxis_title="Frequency P(k)",
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
        plot_bgcolor=theme.get("plotly_bg", "#ffffff"),
        font_color=theme.get("font", "#000000"),
    )
    return fig


# ============================================================================
# PUBLICATION-READY EXPORTS
# ============================================================================
def export_publication_figure(
    nx_graph, valid_concepts, concept_abstract_map,
    cmap_name="viridis", dpi=300, figsize=(14, 12),
    filename="microstructure_graph_pub.png",
) -> bytes:
    try:
        pos = nx.spring_layout(nx_graph, seed=42, k=2.5, iterations=200)
        plt.figure(figsize=figsize, dpi=dpi)
        node_colors = [get_laser_category_color(n) for n in nx_graph.nodes()]
        node_sizes = [
            max(100, min(800, len(concept_abstract_map.get(n, [])) * 20 + 50))
            for n in nx_graph.nodes()
        ]
        nx.draw(
            nx_graph, pos,
            with_labels=True,
            node_color=node_colors,
            edge_color='lightgray',
            node_size=node_sizes,
            font_size=6,
            font_weight='bold',
            edgecolors='white',
            linewidths=1.5,
            width=0.5,
            alpha=0.9,
        )
        plt.title(
            "Laser-Microstructure Interaction in Multicomponent Alloys Concept Graph",
            fontsize=14, fontweight='bold', pad=20,
        )
        buf = io.BytesIO()
        plt.savefig(
            buf, format='png', dpi=dpi, bbox_inches='tight',
            facecolor='white', edgecolor='none',
        )
        buf.seek(0)
        plt.close()
        return buf.read()
    except Exception as e:
        st.error(f"Publication figure export failed: {e}")
        return b''


def generate_analysis_report(
    nx_graph, valid_concepts, concept_abstract_map,
    top_scores, distill_df, burst_df, drift_df,
    genealogy_df, bridge_df, motifs, val_metrics,
    df_filtered,
) -> str:
    report: List[str] = []
    report.append("# Laser-Microstructure Interaction in Multicomponent Alloys Concept Graph Analysis Report")
    report.append(
        f"\n*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}*\n"
    )
    report.append("## 1. Dataset Overview")
    report.append(f"- **Total Records**: {len(df_filtered)}")
    if 'Year' in df_filtered.columns:
        years = df_filtered['Year'].dropna()
        report.append(
            f"- **Year Range**: {int(years.min())} - {int(years.max())}"
        )
    report.append(f"- **Total Concepts**: {len(valid_concepts)}")
    report.append(f"- **Total Edges**: {nx_graph.number_of_edges()}")
    report.append(f"- **Graph Density**: {nx.density(nx_graph):.4f}")
    report.append("")
    report.append("## 2. Top Concepts by Frequency")
    top_concepts = sorted(
        valid_concepts,
        key=lambda c: len(concept_abstract_map.get(c, [])),
        reverse=True,
    )[:20]
    for i, c in enumerate(top_concepts, 1):
        freq = len(concept_abstract_map.get(c, []))
        deg = nx_graph.degree(c)
        report.append(f"{i}. **{c}** - Freq: {freq}, Degree: {deg}")
    report.append("")
    report.append("## 3. Concept Distillation Efficiency (Top 15)")
    if not distill_df.empty:
        for _, row in distill_df.head(15).iterrows():
            report.append(
                f"- **{row['concept']}**: Efficiency="
                f"{row['distillation_efficiency']:.3f}, "
                f"Freq={row['frequency']}, "
                f"Coherence={row['coherence_score']:.3f}"
            )
    report.append("")
    report.append("## 4. Research Direction Recommendations (Top 10)")
    if not top_scores.empty:
        for i, (_, row) in enumerate(top_scores.head(10).iterrows(), 1):
            report.append(
                f"{i}. **{row['concept_u']}** + **{row['concept_v']}** - "
                f"Composite Score: {row['composite_score']:.3f}"
            )
    report.append("")
    report.append("## 5. Keyword Burst Detection")
    if not burst_df.empty:
        for _, row in burst_df.head(10).iterrows():
            report.append(
                f"- **{row['concept']}**: Burst Score={row['burst_score']:.2f} "
                f"(Year {row['burst_year']})"
            )
    else:
        report.append("No significant keyword bursts detected.")
    report.append("")
    report.append("## 6. Semantic Drift Detection")
    if not drift_df.empty:
        for _, row in drift_df.head(10).iterrows():
            report.append(
                f"- **{row['concept']}**: Drift={row['semantic_drift']:.4f} "
                f"({row['early_period']} -> {row['late_period']})"
            )
    else:
        report.append("No significant semantic drift detected.")
    report.append("")
    report.append("## 7. Cross-Domain Bridge Concepts")
    if not bridge_df.empty:
        for _, row in bridge_df.head(10).iterrows():
            report.append(
                f"- **{row['concept']}**: Bridge Score={row['bridge_score']:.4f}, "
                f"Connects {row['connected_categories']} categories"
            )
    else:
        report.append("No cross-domain bridges detected.")
    report.append("")
    report.append("## 8. Network Motif Analysis")
    report.append(f"- Total Triangles: {motifs.get('total_triangles', 0)}")
    report.append(f"- Total Cliques: {motifs.get('total_cliques', 0)}")
    report.append(f"- Max Clique Size: {motifs.get('max_clique_size', 0)}")
    report.append(f"- Star Motifs: {motifs.get('star_motifs', 0)}")
    report.append("")
    report.append("## 9. Graph Validation Metrics")
    report.append(f"- Modularity: {val_metrics.get('modularity', 0):.3f}")
    report.append(
        f"- Silhouette Score: {val_metrics.get('silhouette_score', 0):.3f}"
    )
    report.append(f"- Number of Communities: {val_metrics.get('n_communities', 0)}")
    report.append(f"- Avg Betweenness: {val_metrics.get('avg_betweenness', 0):.3f}")
    report.append("")
    report.append("---")
    report.append("*Report generated by Laser-Microstructure Interaction Concept Graph v6.2*")
    return "\n".join(report)


# ============================================================================
# GRAPH EDIT HISTORY
# ============================================================================
class GraphEditHistory:
    def __init__(self, max_history: int = 20) -> None:
        self.history: deque = deque(maxlen=max_history)
        self.redo_stack: deque = deque(maxlen=max_history)
        self._snapshot_counter = 0

    def save_snapshot(
        self, nx_graph, valid_concepts, concept_to_id,
        id_to_concept, concept_abstract_map,
    ) -> int:
        snapshot = {
            'id': self._snapshot_counter,
            'nx_graph': copy.copy(nx_graph),
            'valid_concepts': list(valid_concepts),
            'concept_to_id': dict(concept_to_id),
            'id_to_concept': dict(id_to_concept),
            'concept_abstract_map': {
                k: list(v) for k, v in concept_abstract_map.items()
            },
            'timestamp': datetime.now().isoformat(),
        }
        self.history.append(snapshot)
        self._snapshot_counter += 1
        self.redo_stack.clear()
        return snapshot['id']

    def undo(self) -> Optional[Dict]:
        if len(self.history) < 2:
            return None
        current = self.history.pop()
        self.redo_stack.append(current)
        previous = self.history[-1]
        return previous

    def redo(self) -> Optional[Dict]:
        if not self.redo_stack:
            return None
        snapshot = self.redo_stack.pop()
        self.history.append(snapshot)
        return snapshot

    def can_undo(self) -> bool:
        return len(self.history) >= 2

    def can_redo(self) -> bool:
        return len(self.redo_stack) > 0

    def get_history_summary(self) -> List[str]:
        return [
            f"Snapshot {s['id']} @ {s['timestamp']}" for s in self.history
        ]


# ============================================================================
# CENTRALITY & METRICS DASHBOARD
# ============================================================================
def compute_graph_metrics(G: nx.Graph) -> Dict[str, Any]:
    if G.number_of_nodes() == 0:
        return {}
    metrics: Dict[str, Any] = {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "density": nx.density(G),
        "avg_degree": np.mean([d for _, d in G.degree()]),
        "clustering": (
            nx.average_clustering(G) if G.number_of_nodes() > 2 else 0
        ),
        "connected_components": nx.number_connected_components(G),
        "avg_clustering": (
            nx.average_clustering(G) if G.number_of_nodes() > 2 else 0
        ),
    }
    try:
        bc = nx.betweenness_centrality(
            G, normalized=True, k=min(100, G.number_of_nodes())
        )
        top_bridges = sorted(
            bc.items(), key=lambda x: x[1], reverse=True
        )[:10]
        metrics["top_bridges"] = top_bridges
        metrics["avg_betweenness"] = np.mean(list(bc.values()))
    except Exception:
        metrics["top_bridges"] = []
    return metrics

def display_metric_dashboard(metrics: Dict, theme=None) -> None:
    if not metrics:
        st.warning("No graph metrics available.")
        return
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Nodes", metrics["nodes"])
    col2.metric("Edges", metrics["edges"])
    col3.metric("Density", f"{metrics['density']:.3f}")
    col4.metric("Avg Degree", f"{metrics['avg_degree']:.2f}")
    col5, col6, col7 = st.columns(3)
    col5.metric("Clustering", f"{metrics['clustering']:.3f}")
    col6.metric("Components", metrics["connected_components"])
    col7.metric(
        "Avg Betweenness", f"{metrics.get('avg_betweenness', 0):.3f}"
    )
    if metrics.get("top_bridges"):
        st.markdown("**Top Bridge Concepts (High Betweenness)**")
        bridge_df = pd.DataFrame(
            metrics["top_bridges"], columns=["Concept", "Bridge Score"]
        )
        st.dataframe(bridge_df, width="stretch")

# ============================================================================
# THEME CONFIGURATION
# ============================================================================
THEME_PRESETS = {
    "Bright (Default)": {
        "bg": "#ffffff", "font": "#1e293b",
        "tooltip_bg": "rgba(255,255,255,0.95)",
        "tooltip_border": "#cbd5e1", "tooltip_text": "#1e293b",
        "edge_cooccurrence": "rgba(56, 189, 248, 0.45)",
        "edge_semantic": "rgba(251, 146, 60, 0.40)",
        "edge_bridge": "rgba(250, 204, 21, 0.55)",
        "edge_inferred": "rgba(139, 92, 246, 0.50)",
        "edge_cause": "rgba(239, 68, 68, 0.55)",
        "edge_hypernym": "rgba(34, 197, 94, 0.45)",
        "edge_unknown": "rgba(148, 163, 184, 0.30)",
        "node_border": "#f8fafc", "highlight_bg": "#ff6b6b",
        "hover_bg": "#ffd93d",
        "shadow_color": "rgba(0,0,0,0.15)",
        "plotly_bg": "#ffffff", "plotly_paper": "#ffffff",
        "grid_color": "#e2e8f0", "axis_color": "#64748b",
    },
    "Dark": {
        "bg": "#0f172a", "font": "#e2e8f0",
        "tooltip_bg": "rgba(15, 23, 42, 0.95)",
        "tooltip_border": "#334155", "tooltip_text": "#e2e8f0",
        "edge_cooccurrence": "rgba(56, 189, 248, 0.55)",
        "edge_semantic": "rgba(251, 146, 60, 0.50)",
        "edge_bridge": "rgba(250, 204, 21, 0.65)",
        "edge_inferred": "rgba(139, 92, 246, 0.60)",
        "edge_cause": "rgba(239, 68, 68, 0.65)",
        "edge_hypernym": "rgba(34, 197, 94, 0.55)",
        "edge_unknown": "rgba(148, 163, 184, 0.40)",
        "node_border": "#f8fafc", "highlight_bg": "#ff6b6b",
        "hover_bg": "#ffd93d",
        "shadow_color": "rgba(0,0,0,0.6)",
        "plotly_bg": "#0f172a", "plotly_paper": "#0f172a",
        "grid_color": "#1e293b", "axis_color": "#94a3b8",
    },
    "Midnight": {
        "bg": "#020617", "font": "#f1f5f9",
        "tooltip_bg": "rgba(2, 6, 23, 0.97)",
        "tooltip_border": "#1e293b", "tooltip_text": "#f1f5f9",
        "edge_cooccurrence": "rgba(99, 102, 241, 0.55)",
        "edge_semantic": "rgba(236, 72, 153, 0.50)",
        "edge_bridge": "rgba(34, 211, 238, 0.65)",
        "edge_inferred": "rgba(168, 85, 247, 0.60)",
        "edge_cause": "rgba(244, 63, 94, 0.65)",
        "edge_hypernym": "rgba(52, 211, 153, 0.55)",
        "edge_unknown": "rgba(71, 85, 105, 0.40)",
        "node_border": "#e2e8f0", "highlight_bg": "#f43f5e",
        "hover_bg": "#22d3ee",
        "shadow_color": "rgba(0,0,0,0.7)",
        "plotly_bg": "#020617", "plotly_paper": "#020617",
        "grid_color": "#0f172a", "axis_color": "#64748b",
    },
    "Warm": {
        "bg": "#fff7ed", "font": "#431407",
        "tooltip_bg": "rgba(255, 247, 237, 0.97)",
        "tooltip_border": "#fdba74", "tooltip_text": "#431407",
        "edge_cooccurrence": "rgba(234, 88, 12, 0.45)",
        "edge_semantic": "rgba(180, 83, 9, 0.40)",
        "edge_bridge": "rgba(202, 138, 4, 0.55)",
        "edge_inferred": "rgba(147, 51, 234, 0.50)",
        "edge_cause": "rgba(220, 38, 38, 0.55)",
        "edge_hypernym": "rgba(22, 163, 74, 0.45)",
        "edge_unknown": "rgba(120, 53, 15, 0.25)",
        "node_border": "#fff7ed", "highlight_bg": "#dc2626",
        "hover_bg": "#f59e0b",
        "shadow_color": "rgba(124, 45, 18, 0.15)",
        "plotly_bg": "#fff7ed", "plotly_paper": "#fff7ed",
        "grid_color": "#fed7aa", "axis_color": "#9a3412",
    },
    "Forest": {
        "bg": "#f0fdf4", "font": "#052e16",
        "tooltip_bg": "rgba(240, 253, 244, 0.97)",
        "tooltip_border": "#86efac", "tooltip_text": "#052e16",
        "edge_cooccurrence": "rgba(22, 163, 74, 0.45)",
        "edge_semantic": "rgba(5, 150, 105, 0.40)",
        "edge_bridge": "rgba(234, 179, 8, 0.55)",
        "edge_inferred": "rgba(139, 92, 246, 0.50)",
        "edge_cause": "rgba(239, 68, 68, 0.55)",
        "edge_hypernym": "rgba(21, 128, 61, 0.45)",
        "edge_unknown": "rgba(20, 83, 45, 0.25)",
        "node_border": "#f0fdf4", "highlight_bg": "#15803d",
        "hover_bg": "#84cc16",
        "shadow_color": "rgba(20, 83, 45, 0.15)",
        "plotly_bg": "#f0fdf4", "plotly_paper": "#f0fdf4",
        "grid_color": "#bbf7d0", "axis_color": "#166534",
    },
    "Ocean": {
        "bg": "#ecfeff", "font": "#083344",
        "tooltip_bg": "rgba(236, 254, 255, 0.97)",
        "tooltip_border": "#67e8f9", "tooltip_text": "#083344",
        "edge_cooccurrence": "rgba(6, 182, 212, 0.45)",
        "edge_semantic": "rgba(14, 165, 233, 0.40)",
        "edge_bridge": "rgba(99, 102, 241, 0.55)",
        "edge_inferred": "rgba(168, 85, 247, 0.50)",
        "edge_cause": "rgba(244, 63, 94, 0.55)",
        "edge_hypernym": "rgba(13, 148, 136, 0.45)",
        "edge_unknown": "rgba(21, 94, 117, 0.25)",
        "node_border": "#ecfeff", "highlight_bg": "#0ea5e9",
        "hover_bg": "#22d3ee",
        "shadow_color": "rgba(8, 51, 68, 0.15)",
        "plotly_bg": "#ecfeff", "plotly_paper": "#ecfeff",
        "grid_color": "#a5f3fc", "axis_color": "#0e7490",
    },
}

PHYSICS_PRESETS = {
    "Stable (Default)": {
        "damping": 0.55, "gravity": -2500, "spring_length": 140,
        "spring_strength": 0.05, "central_gravity": 0.25,
        "stabilization": 2500,
    },
    "Fluid": {
        "damping": 0.25, "gravity": -1800, "spring_length": 120,
        "spring_strength": 0.05, "central_gravity": 0.30,
        "stabilization": 1500,
    },
    "Tight": {
        "damping": 0.70, "gravity": -4000, "spring_length": 80,
        "spring_strength": 0.08, "central_gravity": 0.20,
        "stabilization": 3000,
    },
    "Off": {
        "damping": 0.99, "gravity": 0, "spring_length": 200,
        "spring_strength": 0.0, "central_gravity": 0.0,
        "stabilization": 0,
    },
}


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================
def render_graph_pyvis(
    nx_graph, concept_abstract_map, physics_enabled=True,
    min_node_size=8, max_node_size=40, cmap_name="viridis",
    custom_labels=None, node_label_size=12, node_label_position="center",
    top_n_nodes=0, theme=None, physics_preset=None,
    show_edge_weights=False, edge_label_mode="hover",
    use_abbreviated_labels=False,
    max_label_length=15,
    node_font_face="Inter, Segoe UI, Roboto, sans-serif",
    edge_label_size=10, edge_label_color=None,
    edge_label_position="middle", enable_node_highlight=True,
    show_definitions=True,
    edge_lightness=0.6,
    edge_color_mode="theme",
    custom_edge_color="#AAAAAA",
    tooltip_font_size=13,
    node_legend_font_size=13,
) -> None:
    if top_n_nodes > 0 and len(nx_graph.nodes()) > top_n_nodes:
        degrees = dict(nx_graph.degree(weight='weight'))
        top_nodes = sorted(
            degrees.keys(), key=lambda x: degrees[x], reverse=True
        )[:top_n_nodes]
        nx_graph = nx_graph.subgraph(top_nodes).copy()

    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if physics_preset is None:
        physics_preset = PHYSICS_PRESETS["Stable (Default)"]

    cmap_colors = get_colormap_colors(
        cmap_name, max(1, len(nx_graph.nodes()))
    )
    net = Network(
        height="780px", width="100%",
        bgcolor=theme['bg'], font_color=theme['font'],
        select_menu=True, notebook=False, cdn_resources='remote',
    )

    if physics_enabled and physics_preset.get("gravity", 0) != 0:
        net.set_options(f"""
var options = {{
    "physics": {{
        "enabled": true,
        "solver": "barnesHut",
        "barnesHut": {{
            "gravitationalConstant": {physics_preset['gravity']},
            "centralGravity": {physics_preset['central_gravity']},
            "springLength": {physics_preset['spring_length']},
            "springConstant": {physics_preset['spring_strength']},
            "damping": {physics_preset['damping']},
            "overlap": 0.15
        }},
        "stabilization": {{
            "enabled": true,
            "iterations": 500,
            "updateInterval": 50,
            "onlyDynamicEdges": true,
            "fit": true
        }}
    }},
    "interaction": {{
        "hover": true,
        "tooltipDelay": 180,
        "hideEdgesOnDrag": false,
        "zoomView": true,
        "dragView": true
    }}
}}
""")
    else:
        net.set_options("""
var options = {
    "physics": { "enabled": false },
    "interaction": {
        "hover": true, "dragNodes": true,
        "dragView": true, "zoomView": true
    }
}
""")

    label_map = {}
    n_counter = 1
    used_rel_types = {}

    for i, node in enumerate(nx_graph.nodes()):
        freq = len(concept_abstract_map.get(node, []))
        size = int(np.clip(
            min_node_size + freq * 1.2, min_node_size, max_node_size
        ))
        color = get_laser_category_color(node, cmap_colors)
        degree = int(nx_graph.degree(node))
        original_label = (
            custom_labels.get(node, node) if custom_labels else node
        )
        label = display_hierarchy_label(node, style="arrow")

        if (
            use_abbreviated_labels
            and len(original_label) > max_label_length
        ):
            short_label = f"N{n_counter}"
            label_map[short_label] = original_label
            n_counter += 1
            label = short_label
            node_shape = 'circle'
            max_allowed_by_node = int(size * 0.55)
            inside_font_size = max(6, min(int(node_label_size), max_allowed_by_node))
            font_dict = {
                'color': '#ffffff',
                'size': inside_font_size,
                'face': node_font_face,
                'bold': True,
            }
        else:
            label = label
            node_shape = 'dot'
            v_adjust = 0
            if node_label_position == "top":
                v_adjust = -int(node_label_size) - 4
            elif node_label_position == "bottom":
                v_adjust = int(node_label_size) + 4
            font_dict = {
                'color': theme['font'],
                'size': int(node_label_size),
                'face': node_font_face,
                'strokeWidth': 0,
                'vadjust': v_adjust,
            }

        concept_type = nx_graph.nodes[node].get('concept_type', 'general')
        definition = display_config_text(nx_graph.nodes[node].get('definition', ''))
        tooltip_content = (
            f"<div style='font-family:{node_font_face};'>"
            f"<b style='font-size:14px;color:{theme['highlight_bg']};'>"
            f"{node}</b><br>"
            f"<span style='color:{theme['tooltip_text']};opacity:0.7;'>"
            f"Type:</span> {concept_type}<br>"
            f"<span style='color:{theme['tooltip_text']};opacity:0.7;'>"
            f"Degree:</span> {degree}<br>"
            f"<span style='color:{theme['tooltip_text']};opacity:0.7;'>"
            f"Frequency:</span> {freq}"
        )
        if show_definitions and definition:
            tooltip_content += (
                f"<br><span style='color:{theme['tooltip_text']};opacity:0.7;'>"
                f"Definition:</span> <i>{definition}</i>"
            )
        if use_abbreviated_labels and label != original_label:
            tooltip_content += (
                f"<br><span style='color:{theme['tooltip_text']};opacity:0.7;'>"
                f"Full Label:</span> {original_label}"
            )
        tooltip_content += "</div>"

        net.add_node(
            node, label=label, size=size,
            color={
                'background': color,
                'border': theme['node_border'],
                'highlight': {
                    'background': theme['highlight_bg'], 'border': '#ffffff'
                },
                'hover': {
                    'background': theme['hover_bg'], 'border': '#ffffff'
                },
            },
            font=font_dict, title=tooltip_content,
            borderWidth=2, borderWidthSelected=3,
            shadow={
                'enabled': True,
                'color': theme['shadow_color'],
                'size': 12, 'x': 4, 'y': 4,
            },
            shape=node_shape,
        )

    all_weights = [
        nx_graph[u][v].get('weight', 1) for u, v in nx_graph.edges()
    ]
    weight_threshold = (
        float(np.percentile(all_weights, 80)) if all_weights else 0.0
    )

    for u, v in nx_graph.edges():
        w = float(nx_graph[u][v].get('weight', 1))
        edge_type = nx_graph[u][v].get('edge_type', 'unknown')
        is_inferred = nx_graph[u][v].get('inferred', False)

        rel_type = RelationshipType.SEMANTIC
        if edge_type != 'unknown':
            try:
                rel_type = RelationshipType(edge_type)
            except ValueError:
                pass

        if edge_color_mode == "theme":
            if edge_type == 'unknown':
                base_color = theme['edge_unknown']
            else:
                base_color = get_edge_color(rel_type)
            if edge_lightness > 0:
                base_color = lighten_hex_color(base_color, edge_lightness)
        elif edge_color_mode == "uniform_grey":
            base_color = lighten_hex_color("#808080", edge_lightness)
        else:
            base_color = lighten_hex_color(custom_edge_color, edge_lightness)

        if edge_type == 'unknown' and edge_color_mode == "theme":
            base_color = theme['edge_unknown']

        width = float(get_edge_width(rel_type) * (0.5 + 0.5 * w))
        style = get_edge_style(rel_type)
        dashes = True if style == "dashed" or is_inferred else False

        actual_edge_label_color = (
            edge_label_color if edge_label_color else theme['font']
        )
        edge_kwargs = dict(
            value=float(np.clip(w, 0.5, 5)),
            width=width,
            color={
                'color': base_color,
                'highlight': theme['highlight_bg'],
                'hover': theme['hover_bg'],
                'opacity': 0.85,
            },
            smooth={"type": "dynamic"},
            title=(
                f"<span style='font-family:{node_font_face};'>"
                f"Weight: <b>{w:.2f}</b><br>"
                f"Type: {edge_type}<br>"
                f"Inferred: {is_inferred}</span>"
            ),
            dashes=dashes,
        )

        if (
            edge_label_mode == "all"
            or (edge_label_mode == "threshold" and w >= weight_threshold)
        ):
            edge_kwargs['label'] = f"{w:.1f}"
            edge_kwargs['font'] = {
                'color': actual_edge_label_color,
                'size': int(edge_label_size),
                'background': theme['tooltip_bg'],
                'strokeWidth': 2,
                'strokeColor': theme['node_border'],
                'align': edge_label_position,
                'face': node_font_face,
            }
        net.add_edge(u, v, **edge_kwargs)

        if rel_type not in used_rel_types:
            used_rel_types[rel_type] = rel_type.value.replace("_", " ").title()

    if used_rel_types:
        legend_rows = []
        for rt, human in sorted(used_rel_types.items(), key=lambda x: x[1]):
            c = get_edge_color(rt)
            if edge_color_mode == "theme":
                c = lighten_hex_color(c, edge_lightness) if edge_lightness > 0 else c
            elif edge_color_mode == "uniform_grey":
                c = lighten_hex_color("#808080", edge_lightness)
            else:
                c = lighten_hex_color(custom_edge_color, edge_lightness)
            w = get_edge_width(rt)
            s = get_edge_style(rt)
            border = 'border: 1px dashed #888;' if s == "dashed" else 'border: 1px solid transparent;'
            legend_rows.append(
                f'<tr>'
                f'<td style="padding:2px 6px;">'
                f'<span style="display:inline-block;width:{int(20*w)}px;height:3px;'
                f'background:{c};vertical-align:middle;{border}"></span>'
                f'</td>'
                f'<td style="padding:2px 6px;color:#ccc;font-size:11px;">{human}</td>'
                f'</tr>'
            )
        legend_html = (
            '<div style="background:#0d0d1a;border-radius:8px;padding:12px 16px;'
            f'margin-top:8px;max-height:280px;overflow-y:auto;">'
            f'<div style="color:#fff;font-size:13px;font-weight:bold;margin-bottom:6px;">'
            f'Edge Colors ({len(used_rel_types)} relationship types)</div>'
            f'<table style="border-collapse:collapse;">{"".join(legend_rows)}</table>'
            f'</div>'
        )
        net.add_node(
            "__legend__",
            label="",
            shape="dot",
            size=0,
            color="rgba(0,0,0,0)",
            fixed=True,
            x=-500,
            y=-500,
            physics=False,
            title=legend_html,
        )

    try:
        tmp_html = tempfile.NamedTemporaryFile(
            mode='w', suffix='.html', delete=False, encoding='utf-8'
        )
        tmp_path = tmp_html.name
        net.write_html(tmp_path, notebook=False)
        tmp_html.close()
        with open(tmp_path, 'r', encoding='utf-8') as f:
            html_content = f.read()
        if use_abbreviated_labels and label_map:
            label_map_json = json.dumps(label_map)
            hidden_div = (
                f'<div id="microstructure-label-map-data" style="display:none;">'
                f'{label_map_json}</div>'
            )
            html_content = html_content.replace('</body>', hidden_div + '</body>')
        os.unlink(tmp_path)
    except Exception as e:
        st.error(f"PyVis HTML generation failed: {e}")
        html_content = net.generate_html()

    custom_css = f"""
<style>
body {{
    background: {theme['bg']};
    margin: 0;
    padding: 0;
    font-family: '{node_font_face}', sans-serif;
}}
#mynetwork {{
    border-radius: 16px;
    box-shadow: 0 12px 48px {theme['shadow_color']};
    outline: none;
}}
div.vis-tooltip {{
    background: {theme['tooltip_bg']} !important;
    color: {theme['tooltip_text']} !important;
    border: 1px solid {theme['tooltip_border']} !important;
    border-radius: 10px !important;
    padding: 14px 18px !important;
    font-family: '{node_font_face}', sans-serif !important;
    font-size: {tooltip_font_size}px !important;
    line-height: 1.5 !important;
    box-shadow: 0 8px 32px {theme['shadow_color']} !important;
    max-width: 320px !important;
    white-space: normal !important;
}}
div.vis-network div.vis-manipulation {{
    background: {theme['tooltip_bg']} !important;
    border-top: 1px solid {theme['tooltip_border']} !important;
    color: {theme['font']} !important;
}}
.microstructure-legend {{
    font-size: {node_legend_font_size}px !important;
}}
</style>
"""
    html_content = html_content.replace('</head>', custom_css + '</head>')

    if enable_node_highlight:
        highlight_js = r"""
<script>
(function() {
    var checkExist = setInterval(function() {
        if (typeof network !== 'undefined' && network !== null && network.body && network.body.data) {
            clearInterval(checkExist);
            var nodesDS = network.body.data.nodes;
            var edgesDS = network.body.data.edges;
            var savedNodeColors = {};
            var activeNodeId = null;
            var labelMode = 'short';
            var labelMap = {};
            (function initLabelMap() {
                var hidden = document.getElementById('microstructure-label-map-data');
                if (hidden && hidden.textContent) {
                    try { labelMap = JSON.parse(hidden.textContent); } catch(e) {}
                }
            })();
            function resetAll() {
                var nodeRestores = [];
                for (var nid in savedNodeColors) {
                    nodeRestores.push({id: nid, color: savedNodeColors[nid]});
                }
                if (nodeRestores.length > 0) nodesDS.update(nodeRestores);
                savedNodeColors = {};
                activeNodeId = null;
                var panel = document.getElementById('edge-info-panel');
                if (panel) panel.style.display = 'none';
            }
            function resolveFullName(shortOrId) {
                if (labelMap && labelMap[shortOrId]) return labelMap[shortOrId];
                var n = nodesDS.get(shortOrId);
                if (n && n.title) {
                    var htmlStr = n.title.replace(/<br\s*\/?>/gi, '\n');
                    var tmp = document.createElement('div');
                    tmp.innerHTML = htmlStr;
                    var txt = (tmp.textContent || tmp.innerText || '').trim();
                    var firstLine = txt.split('\n')[0];
                    if (firstLine) return firstLine.replace(/<[^>]*>/g,'').trim();
                }
                return shortOrId;
            }
            function formatEdgeRow(e, idx, mode) {
                var typeColor = e.inferred ? '#8b5cf6' : '#0ea5e9';
                var badge = e.inferred ? ' <span style="background:#8b5cf6;color:white;padding:1px 4px;border-radius:3px;font-size:9px;">INFERRED</span>' : '';
                var typeBadge = '<span style="background:rgba(14,165,233,0.1);color:#0ea5e9;padding:1px 6px;border-radius:4px;font-size:9px;font-weight:600;">' + e.type + '</span>';
                var fromName = (mode === 'short') ? e.from : resolveFullName(e.from);
                var toName = (mode === 'short') ? e.to : resolveFullName(e.to);
                return '<div style="padding:8px 10px;margin:4px 0;background:rgba(248,250,252,0.9);border-left:4px solid ' + typeColor + ';border-radius:6px;font-size:12px;">' +
                    '<div style="display:flex;align-items:center;gap:6px;margin-bottom:4px;">' +
                    '<span style="font-family:monospace;font-size:11px;color:#1e293b;font-weight:600;">' + fromName + '</span>' +
                    '<span style="color:#94a3b8;font-size:13px;">↔</span>' +
                    '<span style="font-family:monospace;font-size:11px;color:#1e293b;font-weight:600;">' + toName + '</span>' +
                    '</div>' +
                    '<div style="display:flex;align-items:center;gap:8px;padding-left:10px;">' +
                    '<span style="background:#0ea5e9;color:white;font-size:10px;padding:2px 6px;border-radius:4px;font-weight:700;">W: ' + e.weight + '</span>' +
                    typeBadge + badge +
                    '</div></div>';
            }
            function showEdgeInfoPanel(nodeId, connectedEdges) {
                var panel = document.getElementById('edge-info-panel');
                if (!panel) {
                    panel = document.createElement('div');
                    panel.id = 'edge-info-panel';
                    document.body.appendChild(panel);
                }
                panel.style.cssText = 'position:fixed;top:90px;right:20px;width:400px;max-height:calc(100vh - 110px);overflow-y:auto;z-index:9999;' +
                    'background:rgba(255,255,255,0.95);border:1px solid rgba(255,215,0,0.6);border-radius:16px;padding:0;' +
                    'font-family:Inter,Segoe UI,Roboto,sans-serif;box-shadow:0 20px 60px rgba(0,0,0,0.15);backdrop-filter:blur(20px);';
                var nodeData = nodesDS.get(nodeId);
                var nodeName = nodeId;
                var nodeDefinition = ""; var nodeType = ""; var nodeFreq = ""; var nodeDegree = "";
                if (nodeData && nodeData.title) {
                    var htmlStr = nodeData.title.replace(/<br\s*\/?>/gi, '\n');
                    var tmpDiv = document.createElement("div");
                    tmpDiv.innerHTML = htmlStr;
                    var tooltipText = (tmpDiv.textContent || tmpDiv.innerText || "").trim();
                    var defMatch = tooltipText.match(/Definition:\s*([^\n]+)/i);
                    if (defMatch && defMatch[1]) { nodeDefinition = defMatch[1].trim(); }
                    var typeMatch = tooltipText.match(/Type:\s*([^\n]+)/i);
                    if (typeMatch && typeMatch[1]) { nodeType = typeMatch[1].trim(); }
                    var freqMatch = tooltipText.match(/Frequency:\s*([^\n]+)/i);
                    if (freqMatch && freqMatch[1]) { nodeFreq = freqMatch[1].trim(); }
                    var degMatch = tooltipText.match(/Degree:\s*([^\n]+)/i);
                    if (degMatch && degMatch[1]) { nodeDegree = degMatch[1].trim(); }
                    var nameMatch = tooltipText.match(/^([^\n]+)/);
                    if (nameMatch) nodeName = nameMatch[1].replace(/<[^>]*>/g,'').trim();
                    if (!nodeName) nodeName = nodeId;
                }
                var html = '<div style="padding:16px 20px;background:linear-gradient(135deg,rgba(255,215,0,0.15),rgba(255,183,77,0.1));border-radius:16px 16px 0 0;border-bottom:2px solid rgba(255,215,0,0.4);">';
                html += '<div style="font-size:18px;font-weight:800;color:#1e293b;margin-bottom:8px;">🧪 ' + nodeName + '</div>';
                html += '<div style="display:flex;flex-wrap:wrap;gap:6px;">';
                if (nodeType) html += '<span style="background:rgba(14,165,233,0.1);color:#0ea5e9;font-size:10px;padding:3px 8px;border-radius:10px;font-weight:600;">' + nodeType + '</span>';
                if (nodeDegree) html += '<span style="background:rgba(168,85,247,0.1);color:#a855f7;font-size:10px;padding:3px 8px;border-radius:10px;font-weight:600;">Deg: ' + nodeDegree + '</span>';
                if (nodeFreq) html += '<span style="background:rgba(34,197,94,0.1);color:#22c55e;font-size:10px;padding:3px 8px;border-radius:10px;font-weight:600;">Freq: ' + nodeFreq + '</span>';
                html += '</div></div>';
                if (nodeDefinition) {
                    html += '<div style="padding:12px 20px;background:rgba(251,191,36,0.06);border-bottom:1px solid rgba(0,0,0,0.04);">';
                    html += '<div style="font-size:10px;color:#94a3b8;font-weight:600;text-transform:uppercase;margin-bottom:4px;">📖 Definition</div>';
                    html += '<div style="font-size:12px;color:#475569;font-style:italic;line-height:1.4;">' + nodeDefinition + '</div></div>';
                }
                html += '<div style="padding:10px 20px;background:rgba(248,250,252,0.8);border-bottom:1px solid rgba(0,0,0,0.04);display:flex;align-items:center;gap:10px;">';
                html += '<span style="font-size:10px;color:#94a3b8;font-weight:600;">Label Mode</span>';
                html += '<button id="btn-short" onclick="window._microstructureSetLabelMode(\'short\')" style="padding:4px 10px;border:none;border-radius:6px;font-size:10px;font-weight:700;cursor:pointer;background:#D32F2F;color:white;">Short</button>';
                html += '<button id="btn-full" onclick="window._microstructureSetLabelMode(\'full\')" style="padding:4px 10px;border:none;border-radius:6px;font-size:10px;font-weight:700;cursor:pointer;background:transparent;color:#64748b;">Full</button>';
                html += '</div>';
                html += '<div id="edges-container" style="padding:12px 16px 16px;">';
                var edgeList = [];
                connectedEdges.forEach(function(eId) {
                    var e = edgesDS.get(eId);
                    if (!e) return;
                    var fromNode = nodesDS.get(e.from); var toNode = nodesDS.get(e.to);
                    var fromLabel = fromNode ? (fromNode.label || e.from) : e.from;
                    var toLabel = toNode ? (toNode.label || e.to) : e.to;
                    var w = (typeof e.value === 'number') ? e.value : (e.width || 1);
                    var edgeType = 'unknown', isInferred = false;
                    if (e.title) {
                        var edgeHtml = e.title.replace(/<br\s*\/?>/gi, '\n');
                        var tmpDiv = document.createElement('div');
                        tmpDiv.innerHTML = edgeHtml;
                        var _txt = (tmpDiv.textContent || tmpDiv.innerText || '').trim();
                        var m = _txt.match(/Type:\s*([^\n]+)/);
                        if (m) edgeType = m[1].trim();
                        if (_txt.indexOf('Inferred: true') !== -1) isInferred = true;
                    }
                    edgeList.push({from: fromLabel, to: toLabel, weight: (typeof w === 'number') ? w.toFixed(2) : String(w), type: edgeType, inferred: isInferred});
                });
                edgeList.sort(function(a,b){ return parseFloat(b.weight)-parseFloat(a.weight); });
                edgeList.forEach(function(e, idx){ html += formatEdgeRow(e, idx, labelMode); });
                html += '</div>';
                panel.innerHTML = html;
                panel.style.display = 'block';
                panel._edgeList = edgeList;
                window._microstructureSetLabelMode = function(mode) {
                    labelMode = mode;
                    var p = document.getElementById('edge-info-panel');
                    if (!p || !p._edgeList) return;
                    var btnShort = document.getElementById('btn-short');
                    var btnFull = document.getElementById('btn-full');
                    if (mode === 'short') {
                        btnShort.style.background = '#D32F2F'; btnShort.style.color = 'white';
                        btnFull.style.background = 'transparent'; btnFull.style.color = '#64748b';
                    } else {
                        btnFull.style.background = '#D32F2F'; btnFull.style.color = 'white';
                        btnShort.style.background = 'transparent'; btnShort.style.color = '#64748b';
                    }
                    var container = document.getElementById('edges-container');
                    if (container) {
                        var newHtml = '';
                        p._edgeList.forEach(function(e, idx){ newHtml += formatEdgeRow(e, idx, mode); });
                        container.innerHTML = newHtml;
                    }
                };
            }
            network.on("selectNode", function(params) {
                var nodeId = params.nodes[0];
                if (nodeId === "__legend__") {
                    network.unselectAll();
                    return;
                }
                if (activeNodeId !== null && activeNodeId !== nodeId) resetAll();
                activeNodeId = nodeId;
                var connectedEdges = network.getConnectedEdges(nodeId);
                var connectedNodes = network.getConnectedNodes(nodeId);
                var nodeUpdates = [];
                connectedNodes.forEach(function(nId) {
                    var n = nodesDS.get(nId);
                    if (n && !savedNodeColors[nId]) {
                        savedNodeColors[nId] = JSON.parse(JSON.stringify(n.color));
                        var newColor = JSON.parse(JSON.stringify(n.color));
                        if (typeof newColor === 'string') newColor = {background: newColor, border: '#FFD700'};
                        else newColor.border = '#FFD700';
                        nodeUpdates.push({id: nId, color: newColor, shadow: {enabled: true, color: 'rgba(255,215,0,0.5)', size: 15, x: 0, y: 0}});
                    }
                });
                if (nodeUpdates.length > 0) nodesDS.update(nodeUpdates);
                showEdgeInfoPanel(nodeId, connectedEdges);
            });
            network.on("deselectNode", function(){ resetAll(); });
            network.on("click", function(params){
                if (params.nodes.length === 0 && activeNodeId !== null) resetAll();
            });
        }
    }, 250);
})();
</script>
"""
        html_content = html_content.replace('</body>', highlight_js + '</body>')

    st.components.v1.html(html_content, height=790, scrolling=True)

    if use_abbreviated_labels and label_map:
        st.markdown("---")
        st.markdown("### 🗺️ Node Label Legend")
        st.caption("Hover over nodes in the interactive graph to see their full names and definitions.")
        sorted_legend = sorted(label_map.items(), key=lambda x: int(x[0][1:]))
        cols = st.columns(4)
        for i, (short, full) in enumerate(sorted_legend):
            with cols[i % 4]:
                st.markdown(
                    f"""<div class='microstructure-legend' style='padding:8px; border-radius:6px; background-color:{theme.get('tooltip_bg', '#f8fafc')};
border-left:4px solid {theme.get('highlight_bg', '#ff6b6b')}; margin-bottom:6px; font-size:{node_legend_font_size}px;'>
<b style='color:{theme.get('highlight_bg', '#ff6b6b')}; font-size:{node_legend_font_size+1}px;'>{short}</b>:
<span style='font-size:{node_legend_font_size}px; color:{theme.get('font', '#1e293b')};'>{full}</span>
</div>""",
                    unsafe_allow_html=True,
                )

    try:
        html_bytes = html_content.encode('utf-8')
        st.download_button(
            "Download Interactive Graph (HTML)",
            data=html_bytes,
            file_name="microstructure_concept_graph.html",
            mime="text/html",
        )
        del html_content, html_bytes
        gc.collect()
    except Exception as e:
        st.error(f"Download preparation failed: {e}")


def build_category_hierarchy(
    concepts: List[str],
    concept_abstract_map: Dict[str, List[int]],
    top_n_per_category: int = 0,
) -> Tuple[List[str], List[str], List[float]]:
    labels: List[str] = []
    parents: List[str] = []
    values: List[float] = []

    category_map = {c: categorize_laser_concept(c) for c in concepts}
    all_cat_displays = set(cat.replace('_', ' ').title() for cat in category_map.values())

    category_children: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    for concept in concepts:
        cat = category_map.get(concept, 'general')
        freq = len(concept_abstract_map.get(concept, []))
        concept_display = concept.replace('_', ' ').title()
        if concept_display in all_cat_displays:
            continue
        category_children[cat].append((concept, float(freq)))

    total_value = sum(freq for children in category_children.values() for _, freq in children)
    root_label = "Laser-Microstructure Interaction"
    labels.append(root_label)
    parents.append("")
    values.append(float(total_value))

    for cat, children in sorted(category_children.items()):
        cat_display = cat.replace('_', ' ').title()
        labels.append(cat_display)
        parents.append(root_label)
        cat_total = sum(w for _, w in children)
        values.append(float(cat_total))

        children.sort(key=lambda x: x[1], reverse=True)
        if top_n_per_category > 0:
            children = children[:top_n_per_category]

        for concept, freq in children:
            concept_display = concept.replace('_', ' ').title()
            labels.append(concept_display)
            parents.append(cat_display)
            values.append(float(freq))

    return labels, parents, values


def render_sunburst_chart(
    labels, parents, values, cmap_name="viridis",
    label_size=20, width=900, height=700,
    theme=None, branchvalues="total",
    show_labels=True, show_values=False,
    hover_info="all", color_continuous_scale=None,
    font_family="Arial, sans-serif",
    legend_font_size=12,
) -> None:
    if not labels or len(labels) < 2:
        st.info("Not enough categories for sunburst chart.")
        return
    if len(labels) != len(parents) or len(labels) != len(values):
        st.error(f"Sunburst data mismatch: labels={len(labels)}, parents={len(parents)}, values={len(values)}")
        return

    if theme is None:
        theme = THEME_PRESETS.get("Bright (Default)", THEME_PRESETS["Bright (Default)"])

    parent_map = {labels[i]: parents[i] for i in range(len(labels))}

    def get_depth(label, visited=None):
        if visited is None:
            visited = set()
        if label in visited:
            return 0
        visited.add(label)
        p = parent_map.get(label, "")
        if p == "":
            return 0
        return 1 + get_depth(p, visited)

    try:
        depths = [get_depth(l) for l in labels]
    except RecursionError:
        st.error("Circular hierarchy detected in sunburst data.")
        return

    SYMBOL_LIBRARY = ['✦', '★', '●', '■', '▲', '◆', '⬟', '⬢', '◉', '◈',
                      '◇', '○', '□', '△', '◊']

    node_symbols: Dict[str, str] = {}
    for i, lab in enumerate(labels):
        d = depths[i]
        p = parents[i]
        if d == 0:
            node_symbols[lab] = SYMBOL_LIBRARY[0]
        else:
            ancestors: List[str] = []
            current = lab
            visited: Set[str] = set()
            while current != "" and current not in visited:
                visited.add(current)
                parent = parent_map.get(current, "")
                if parent != "" and parent in node_symbols:
                    ancestors.insert(0, node_symbols[parent])
                current = parent
            siblings = [
                labels[j] for j in range(len(labels))
                if parents[j] == p and depths[j] == d
            ]
            sym_idx = siblings.index(lab) if lab in siblings else 0
            own_symbol = SYMBOL_LIBRARY[(d + sym_idx) % len(SYMBOL_LIBRARY)]
            node_symbols[lab] = own_symbol

    display_labels: List[str] = []
    for i, lab in enumerate(labels):
        d = depths[i]
        if show_labels:
            if d == 0:
                display_labels.append(node_symbols[lab])
            else:
                chain: List[str] = []
                current = lab
                visited = set()
                while current != "" and current not in visited:
                    visited.add(current)
                    if current in node_symbols:
                        chain.insert(0, node_symbols[current])
                    current = parent_map.get(current, "")
                combo = "".join(chain[-3:]) if len(chain) > 3 else "".join(chain)
                display_labels.append(combo)
        else:
            display_labels.append(lab)

    unique_ids: List[str] = []
    seen: Dict[str, int] = {}
    for i, lab in enumerate(labels):
        base = f"{lab}_d{depths[i]}"
        if base in seen:
            unique_ids.append(f"{base}_{seen[base]}")
            seen[base] += 1
        else:
            unique_ids.append(base)
            seen[base] = 1

    parent_ids: List[str] = []
    for p in parents:
        if p == "":
            parent_ids.append("")
        else:
            found = False
            for i, lab in enumerate(labels):
                if lab == p:
                    parent_ids.append(unique_ids[i])
                    found = True
                    break
            if not found:
                parent_ids.append("")

    n_nodes = len(labels)
    cmap_to_use = color_continuous_scale or cmap_name or "Spectral"
    plot_colors: List[str] = []

    color_success = False
    try:
        cmap_obj = plt.cm.get_cmap(cmap_to_use)
        t_vals = np.linspace(0.05, 0.95, n_nodes)
        rgbas = [cmap_obj(t) for t in t_vals]
        plot_colors = [matplotlib.colors.to_hex(rgba) for rgba in rgbas]
        color_success = True
    except Exception:
        pass

    if not color_success:
        try:
            if hasattr(px.colors.sequential, cmap_to_use):
                px_scale = getattr(px.colors.sequential, cmap_to_use)
                plot_colors = [
                    px_scale[int(i * len(px_scale) / n_nodes) % len(px_scale)]
                    for i in range(n_nodes)
                ]
                color_success = True
        except Exception:
            pass

    if not color_success:
        try:
            from plotly.express import colors as px_colors
            qual_palettes = [
                px_colors.qualitative.Bold,
                px_colors.qualitative.Vivid,
                px_colors.qualitative.Safe,
                px_colors.qualitative.Pastel,
                px_colors.qualitative.Dark24,
                px_colors.qualitative.Light24,
            ]
            long_palette: List[str] = []
            for pal in qual_palettes:
                long_palette.extend(pal)
            plot_colors = [
                long_palette[i % len(long_palette)] for i in range(n_nodes)
            ]
            color_success = True
        except Exception:
            pass

    if not color_success:
        cmap_obj = plt.cm.get_cmap("tab20")
        plot_colors = [
            matplotlib.colors.to_hex(cmap_obj(i % 20 / 20))
            for i in range(n_nodes)
        ]

    legend_entries: List[Dict[str, Any]] = []
    for i, lab in enumerate(labels):
        d = depths[i]
        sym = display_labels[i]
        color = plot_colors[i]
        legend_entries.append({
            'symbol': sym,
            'label': lab,
            'depth': d,
            'color': color,
            'value': values[i],
        })
    legend_entries.sort(key=lambda x: (x['depth'], -x['value']))

    bv = branchvalues if branchvalues in ["total", "remainder"] else "total"
    if show_labels and show_values:
        textinfo = 'label+value'
    elif show_labels:
        textinfo = 'label'
    elif show_values:
        textinfo = 'value'
    else:
        textinfo = 'none'

    sunburst_colors = plot_colors.copy()
    for i in range(len(labels)):
        if depths[i] == 0:
            sunburst_colors[i] = theme.get("plotly_paper", "#f8f9fa")

    try:
        fig = go.Figure(go.Sunburst(
            ids=unique_ids,
            labels=display_labels,
            parents=parent_ids,
            values=values,
            customdata=labels,
            branchvalues=bv,
            marker=dict(
                colors=sunburst_colors,
                line=dict(width=0.5, color="rgba(255,255,255,0.25)"),
            ),
            textinfo=textinfo,
            hovertemplate=(
                '<b>%{customdata}</b><br>Value: %{value}<br>'
                'Symbol: %{label}<extra></extra>'
                if hover_info == "all"
                else '<b>%{customdata}</b><extra></extra>'
                if hover_info == "minimal"
                else '<extra></extra>'
            ),
            insidetextorientation="radial",
            textfont=dict(
                size=int(label_size), family=font_family, color="white"
            ),
        ))
    except Exception as e:
        st.error(f"Failed to create sunburst chart: {e}")
        return

    try:
        fig.update_layout(
            margin=dict(l=0, r=0, t=80, b=0),
            paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
            font=dict(color=theme.get("font", "#000000"), family=font_family),
            width=int(width),
            height=int(height),
            title=dict(
                text=(
                    "<b>Hierarchical Concept Map</b><br>"
                    "<sup>★ Parent | ★□ Child | ★□◆ Grandchild — Hover for names</sup>"
                ),
                font=dict(size=16, family=font_family),
            ),
            modebar=dict(
                orientation='h',
                bgcolor='rgba(255,255,255,0.7)',
                color='#333333',
                activecolor='#D32F2F',
            ),
        )
    except Exception as e:
        st.warning(f"Layout configuration issue: {e}")

    st.plotly_chart(fig, width="stretch")
    st.caption(
        "💡 **Export:** Click the 📷 Camera icon (top-right of chart) "
        "to download high-res PNG/SVG/PDF."
    )

    if st.session_state.get('sunburst_show_legend', True):
        st.markdown("### 📊 Symbol-to-Label Legend")
        depth_names = {
            0: "Root", 1: "Category (Parent)", 2: "Concept (Child)",
            3: "Sub-Concept", 4: "Detail",
        }
        for d in sorted(set([e['depth'] for e in legend_entries])):
            depth_label = depth_names.get(d, f"Level {d}")
            st.markdown(f"**{depth_label}**")
            entries_at_depth = [
                e for e in legend_entries if e['depth'] == d
            ]
            n_cols = min(4, max(1, len(entries_at_depth)))
            cols = st.columns(n_cols)
            for i, entry in enumerate(entries_at_depth):
                with cols[i % n_cols]:
                    text_color = theme.get("font", "#333333")
                    st.markdown(
                        f"""<div style='padding:8px; border-radius:6px; background-color:{entry['color']}22;
border-left:4px solid {entry['color']}; margin-bottom:6px; font-size:{legend_font_size}px;'>
<span style='font-size:{legend_font_size+4}px; color:{entry['color']}; margin-right:6px;'>{entry['symbol']}</span>
<span style='font-size:{legend_font_size}px; color:{text_color}; font-weight:500;'>{entry['label']}</span>
<span style='font-size:{legend_font_size-1}px; color:#666; float:right;'>({entry['value']:.0f})</span>
</div>""",
                        unsafe_allow_html=True,
                    )


def render_graph_plotly_2d(
    nx_graph, concept_abstract_map,
    cmap_name="viridis", top_n_nodes=0, theme=None,
    show_edge_weights=False, node_label_size=10,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if top_n_nodes > 0 and len(nx_graph.nodes()) > top_n_nodes:
        degrees = dict(nx_graph.degree(weight='weight'))
        top_nodes = sorted(degrees.keys(), key=lambda x: degrees[x], reverse=True)[:top_n_nodes]
        nx_graph = nx_graph.subgraph(top_nodes).copy()

    if nx_graph.number_of_nodes() == 0:
        st.info("No nodes to display in 2D plot.")
        return

    try:
        pos = nx.spring_layout(nx_graph, seed=42, k=2.5, iterations=100)
    except Exception:
        pos = {n: (0, 0) for n in nx_graph.nodes()}

    edge_x, edge_y = [], []
    for u, v in nx_graph.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    node_x, node_y, node_text, node_color, node_size = [], [], [], [], []
    cmap_colors = get_colormap_colors(cmap_name, max(1, len(nx_graph.nodes())))
    for i, node in enumerate(nx_graph.nodes()):
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        freq = len(concept_abstract_map.get(node, []))
        node_text.append(f"{node}<br>Freq: {freq}")
        node_color.append(get_laser_category_color(node, cmap_colors))
        node_size.append(max(15, min(50, freq + 10)))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=edge_x, y=edge_y, mode='lines',
        line=dict(color='rgba(150,150,150,0.4)', width=1),
        hoverinfo='none'
    ))
    fig.add_trace(go.Scatter(
        x=node_x, y=node_y, mode='markers+text',
        marker=dict(size=node_size, color=node_color, line=dict(width=1, color='white')),
        text=[n.replace('_', ' ').title() for n in nx_graph.nodes()],
        textposition='top center',
        textfont=dict(size=node_label_size, color=theme.get('font', '#000')),
        hovertext=node_text,
        hoverinfo='text'
    ))
    fig.update_layout(
        showlegend=False,
        paper_bgcolor=theme.get('plotly_paper', '#ffffff'),
        plot_bgcolor=theme.get('plotly_bg', '#ffffff'),
        font_color=theme.get('font', '#000000'),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        title="2D Concept Graph (Plotly)",
    )
    st.plotly_chart(fig, width="stretch")


def render_graph_plotly_3d(
    nx_graph, concept_abstract_map,
    cmap_name="viridis", top_n_nodes=0, theme=None,
    show_edge_weights=False,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if top_n_nodes > 0 and len(nx_graph.nodes()) > top_n_nodes:
        degrees = dict(nx_graph.degree(weight='weight'))
        top_nodes = sorted(degrees.keys(), key=lambda x: degrees[x], reverse=True)[:top_n_nodes]
        nx_graph = nx_graph.subgraph(top_nodes).copy()

    if nx_graph.number_of_nodes() == 0:
        st.info("No nodes to display in 3D plot.")
        return

    try:
        pos = nx.spring_layout(nx_graph, seed=42, dim=3, k=2.5, iterations=100)
    except Exception:
        pos = {n: (0, 0, 0) for n in nx_graph.nodes()}

    edge_x, edge_y, edge_z = [], [], []
    for u, v in nx_graph.edges():
        x0, y0, z0 = pos[u]
        x1, y1, z1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        edge_z.extend([z0, z1, None])

    node_x, node_y, node_z, node_text, node_color, node_size = [], [], [], [], [], []
    cmap_colors = get_colormap_colors(cmap_name, max(1, len(nx_graph.nodes())))
    for node in nx_graph.nodes():
        x, y, z = pos[node]
        node_x.append(x)
        node_y.append(y)
        node_z.append(z)
        freq = len(concept_abstract_map.get(node, []))
        node_text.append(f"{node}<br>Freq: {freq}")
        node_color.append(get_laser_category_color(node, cmap_colors))
        node_size.append(max(8, min(25, freq // 2 + 5)))

    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=edge_x, y=edge_y, z=edge_z, mode='lines',
        line=dict(color='rgba(150,150,150,0.3)', width=1),
        hoverinfo='none'
    ))
    fig.add_trace(go.Scatter3d(
        x=node_x, y=node_y, z=node_z, mode='markers+text',
        marker=dict(size=node_size, color=node_color, line=dict(width=1, color='white')),
        text=[n.replace('_', ' ').title() for n in nx_graph.nodes()],
        textposition='top center',
        textfont=dict(size=8, color=theme.get('font', '#000')),
        hovertext=node_text,
        hoverinfo='text'
    ))
    fig.update_layout(
        showlegend=False,
        paper_bgcolor=theme.get('plotly_paper', '#ffffff'),
        scene=dict(
            xaxis=dict(showgrid=False, showticklabels=False, title=''),
            yaxis=dict(showgrid=False, showticklabels=False, title=''),
            zaxis=dict(showgrid=False, showticklabels=False, title=''),
        ),
        title="3D Concept Graph (Plotly)",
        margin=dict(l=0, r=0, b=0, t=40),
    )
    st.plotly_chart(fig, width="stretch")


def render_graph_fallback(
    nx_graph, concept_abstract_map,
    theme=None, show_edge_weights=False,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    st.info("Text-based graph summary (fallback mode)")

    st.markdown(f"**Nodes:** {nx_graph.number_of_nodes()}")
    st.markdown(f"**Edges:** {nx_graph.number_of_edges()}")

    top_nodes = sorted(
        nx_graph.nodes(),
        key=lambda n: len(concept_abstract_map.get(n, [])),
        reverse=True,
    )[:20]

    node_data = []
    for node in top_nodes:
        freq = len(concept_abstract_map.get(node, []))
        degree = nx_graph.degree(node)
        node_data.append({
            'Concept': node.replace('_', ' ').title(),
            'Frequency': freq,
            'Degree': degree,
            'Category': categorize_laser_concept(node),
        })

    st.dataframe(pd.DataFrame(node_data), width="stretch")


def render_radar_chart(
    distill_df, top_k=15, cmap_name="viridis", theme=None,
    label_size=12, font_size=11
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if distill_df.empty:
        st.info("No distillation data for radar chart.")
        return

    df = distill_df.head(top_k).copy()
    if len(df) < 3:
        st.info("Need at least 3 concepts for radar chart.")
        return

    categories = df['concept'].tolist()
    categories = [c.replace('_', ' ').title() for c in categories]
    cmap_colors = get_colormap_colors(cmap_name, 3)

    fig = go.Figure()
    metrics_to_plot = [
        ('frequency', 'Frequency'),
        ('semantic_density', 'Semantic Density'),
        ('coherence_score', 'Coherence')
    ]

    for i, (metric, name) in enumerate(metrics_to_plot):
        if metric in df.columns:
            values = df[metric].tolist()
            values += values[:1]
            cat_loop = categories + categories[:1]
            fig.add_trace(go.Scatterpolar(
                r=values, theta=cat_loop,
                fill='toself', name=name,
                line=dict(color=cmap_colors[i], width=2),
            ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True, range=[0, 1.1],
                tickfont=dict(size=int(font_size), color=theme.get('axis_color', '#000'))
            ),
            angularaxis=dict(
                tickfont=dict(size=int(label_size), color=theme.get('font', '#000'))
            )
        ),
        showlegend=True,
        title=f"Concept Distillation Radar (Top {min(top_k, 10)})",
        paper_bgcolor=theme.get('plotly_paper', '#ffffff'),
        font=dict(color=theme.get('font', '#000000'), size=int(font_size)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=int(font_size))),
    )
    st.plotly_chart(fig, width="stretch")


def render_tsne_projection(
    valid_concepts, concept_abstract_map,
    embed_model, theme=None,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if len(valid_concepts) < 5:
        st.info("Need at least 5 concepts for t-SNE projection.")
        return

    try:
        with torch.no_grad():
            embeddings = embed_model.encode(
                valid_concepts, show_progress_bar=False,
                batch_size=64, convert_to_numpy=True,
            )
        from sklearn.manifold import TSNE
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(valid_concepts)-1))
        coords = tsne.fit_transform(embeddings)

        freqs = [len(concept_abstract_map.get(c, [])) for c in valid_concepts]
        categories = [categorize_laser_concept(c) for c in valid_concepts]

        fig = px.scatter(
            x=coords[:, 0], y=coords[:, 1],
            color=categories,
            size=freqs,
            hover_name=[c.replace('_', ' ').title() for c in valid_concepts],
            title="t-SNE Projection of Concept Embeddings",
            template="plotly_white" if theme == THEME_PRESETS["Bright (Default)"] else "plotly_dark",
        )
        fig.update_layout(
            paper_bgcolor=theme.get('plotly_paper', '#ffffff'),
            plot_bgcolor=theme.get('plotly_bg', '#ffffff'),
            font_color=theme.get('font', '#000000'),
        )
        st.plotly_chart(fig, width="stretch")

        del embeddings, coords
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:
        st.warning(f"t-SNE projection failed: {e}")


def render_community_detection(
    nx_graph, valid_concepts,
    concept_abstract_map, theme=None,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if nx_graph.number_of_nodes() < 5:
        st.info("Need at least 5 nodes for community detection.")
        return

    try:
        from networkx.algorithms import community
        communities = list(community.greedy_modularity_communities(nx_graph))

        node_community = {}
        for i, comm in enumerate(communities):
            for node in comm:
                node_community[node] = f"Community {i+1}"

        comm_data = []
        for node in valid_concepts:
            if node in node_community:
                comm_data.append({
                    'Concept': node.replace('_', ' ').title(),
                    'Community': node_community[node],
                    'Frequency': len(concept_abstract_map.get(node, [])),
                    'Degree': nx_graph.degree(node),
                })

        if comm_data:
            comm_df = pd.DataFrame(comm_data)
            st.dataframe(comm_df, width="stretch")

            fig = px.scatter(
                comm_df, x='Degree', y='Frequency',
                color='Community', hover_data=['Concept'],
                title="Communities by Degree vs Frequency",
                template="plotly_white" if theme == THEME_PRESETS["Bright (Default)"] else "plotly_dark",
            )
            fig.update_layout(
                paper_bgcolor=theme.get('plotly_paper', '#ffffff'),
                plot_bgcolor=theme.get('plotly_bg', '#ffffff'),
                font_color=theme.get('font', '#000000'),
            )
            st.plotly_chart(fig, width="stretch")
    except Exception as e:
        st.warning(f"Community detection failed: {e}")


def render_concept_growth(
    df_filtered, valid_concepts,
    concept_abstract_map, theme=None,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if "Year" not in df_filtered.columns or df_filtered["Year"].isna().all():
        st.info("No year data available for growth analysis.")
        return

    years = df_filtered["Year"].dropna().astype(int)
    if len(years.unique()) < 2:
        st.info("Need at least 2 years for growth analysis.")
        return

    year_range = sorted(years.unique())
    top_concepts = sorted(
        valid_concepts,
        key=lambda c: len(concept_abstract_map.get(c, [])),
        reverse=True,
    )[:10]

    growth_data = []
    for year in year_range:
        year_mask = df_filtered["Year"] == year
        year_df = df_filtered[year_mask]
        year_text_parts = []
        for _idx, row in year_df.iterrows():
            for v in row.values:
                # v6.4 FIX: Guard against arrays/lists/dicts BEFORE calling
                # pd.notna(). When a column contains list/ndarray/dict values
                # (common in JSON metadata), pd.notna(v) returns an array of
                # bools, and `if <array>:` raises
                # `ValueError: The truth value of an array...`.
                if isinstance(v, (list, dict, np.ndarray)):
                    continue
                try:
                    if pd.notna(v):
                        year_text_parts.append(str(v))
                except (ValueError, TypeError):
                    # Belt-and-suspenders for Period, Timestamp, or other
                    # exotic non-scalar types.
                    pass
        year_text = " ".join(year_text_parts)
        for concept in top_concepts:
            count = len(re.findall(r'\b' + re.escape(concept) + r'\b', year_text, re.I))
            growth_data.append({"Year": year, "Concept": concept, "Count": count})

    if growth_data:
        growth_df = pd.DataFrame(growth_data)
        fig = px.line(
            growth_df, x="Year", y="Count", color="Concept",
            title="Concept Growth Over Time",
            template="plotly_white" if theme == THEME_PRESETS["Bright (Default)"] else "plotly_dark",
        )
        fig.update_layout(
            paper_bgcolor=theme.get('plotly_paper', '#ffffff'),
            plot_bgcolor=theme.get('plotly_bg', '#ffffff'),
            font_color=theme.get('font', '#000000'),
        )
        st.plotly_chart(fig, width="stretch")


def render_bubble_chart(
    nx_graph, valid_concepts,
    concept_abstract_map, distill_df, theme=None,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if nx_graph.number_of_nodes() == 0:
        st.info("No graph data for bubble chart.")
        return

    bubble_data = []
    for concept in valid_concepts:
        freq = len(concept_abstract_map.get(concept, []))
        degree = nx_graph.degree(concept)
        category = categorize_laser_concept(concept)

        efficiency = 0.0
        if not distill_df.empty and 'concept' in distill_df.columns:
            match = distill_df[distill_df['concept'] == concept]
            if not match.empty and 'distillation_efficiency' in match.columns:
                efficiency = match['distillation_efficiency'].values[0]

        bubble_data.append({
            'Concept': concept.replace('_', ' ').title(),
            'Frequency': freq,
            'Degree': degree,
            'Category': category,
            'Efficiency': efficiency,
        })

    if bubble_data:
        bubble_df = pd.DataFrame(bubble_data)
        fig = px.scatter(
            bubble_df, x='Degree', y='Frequency',
            size='Efficiency', color='Category',
            hover_name='Concept',
            title="Concept Importance Bubble Chart",
            size_max=50,
            template="plotly_white" if theme == THEME_PRESETS["Bright (Default)"] else "plotly_dark",
        )
        fig.update_layout(
            paper_bgcolor=theme.get('plotly_paper', '#ffffff'),
            plot_bgcolor=theme.get('plotly_bg', '#ffffff'),
            font_color=theme.get('font', '#000000'),
        )
        st.plotly_chart(fig, width="stretch")


def apply_graph_edits(
    nx_graph, valid_concepts, concept_to_id, id_to_concept,
    concept_abstract_map,
    nodes_to_remove=None, nodes_to_merge=None, merge_name=None,
    new_edge=None, new_edge_weight=1.0,
    min_degree=0, min_freq=0,
) -> Tuple[nx.Graph, List[str], Dict[str, int], Dict[int, str], Dict[str, List[int]], bool]:
    edited = False

    if nodes_to_remove:
        for node in nodes_to_remove:
            if node in nx_graph:
                nx_graph.remove_node(node)
                edited = True
        valid_concepts = [c for c in valid_concepts if c not in nodes_to_remove]

    if nodes_to_merge and merge_name and len(nodes_to_merge) >= 2:
        merged_freq = sum(len(concept_abstract_map.get(c, [])) for c in nodes_to_merge)
        nx_graph.add_node(merge_name, frequency=merged_freq, concept_type='general')

        for node in nodes_to_merge:
            if node in nx_graph:
                for neighbor in list(nx_graph.neighbors(node)):
                    if neighbor not in nodes_to_merge and neighbor != merge_name:
                        if not nx_graph.has_edge(merge_name, neighbor):
                            nx_graph.add_edge(merge_name, neighbor, weight=1.0)
                nx_graph.remove_node(node)

        valid_concepts = [c for c in valid_concepts if c not in nodes_to_merge]
        if merge_name not in valid_concepts:
            valid_concepts.append(merge_name)
        edited = True

    if new_edge and len(new_edge) == 2:
        u, v = new_edge
        if u in nx_graph and v in nx_graph and u != v:
            nx_graph.add_edge(u, v, weight=float(new_edge_weight), cooccurrence=0, semantic=0, edge_type='manual')
            edited = True

    if min_degree > 0:
        low_degree = [n for n in nx_graph.nodes() if nx_graph.degree(n) < min_degree]
        for node in low_degree:
            nx_graph.remove_node(node)
        valid_concepts = [c for c in valid_concepts if c in nx_graph]
        if low_degree:
            edited = True

    if min_freq > 0:
        low_freq = [n for n in nx_graph.nodes() if len(concept_abstract_map.get(n, [])) < min_freq]
        for node in low_freq:
            nx_graph.remove_node(node)
        valid_concepts = [c for c in valid_concepts if c in nx_graph]
        if low_freq:
            edited = True

    concept_to_id = {c: i for i, c in enumerate(valid_concepts)}
    id_to_concept = {i: c for i, c in enumerate(valid_concepts)}

    return nx_graph, valid_concepts, concept_to_id, id_to_concept, concept_abstract_map, edited


def render_concept_timeline(
    df_filtered, valid_concepts, concept_abstract_map, theme=None,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    if "Year" not in df_filtered.columns or df_filtered["Year"].isna().all():
        st.info("No 'Year' data available for timeline visualization.")
        return
    years = df_filtered["Year"].dropna().astype(int)
    if len(years) == 0:
        st.info("No valid year data found.")
        return
    year_range = sorted(years.unique())
    if len(year_range) < 2:
        st.info("Need at least 2 different years for timeline.")
        return
    top_concepts = sorted(
        valid_concepts,
        key=lambda c: len(concept_abstract_map.get(c, [])),
        reverse=True,
    )[:10]
    timeline_data: List[Dict[str, Any]] = []
    for year in year_range:
        year_mask = df_filtered["Year"] == year
        year_df = df_filtered[year_mask]
        year_text_parts = []
        for _idx, row in year_df.iterrows():
            for v in row.values:
                # v6.4 FIX: Guard against arrays/lists/dicts BEFORE calling
                # pd.notna(). When a column contains list/ndarray/dict values
                # (common in JSON metadata), pd.notna(v) returns an array of
                # bools, and `if <array>:` raises
                # `ValueError: The truth value of an array...`.
                if isinstance(v, (list, dict, np.ndarray)):
                    continue
                try:
                    if pd.notna(v):
                        year_text_parts.append(str(v))
                except (ValueError, TypeError):
                    # Belt-and-suspenders for Period, Timestamp, or other
                    # exotic non-scalar types.
                    pass
        year_text = " ".join(year_text_parts)
        for concept in top_concepts:
            count = len(re.findall(
                r'\b' + re.escape(concept) + r'\b', year_text, re.I
            ))
            timeline_data.append({
                "Year": year, "Concept": concept, "Count": count,
            })
    if not timeline_data:
        st.info("No timeline data to display.")
        return
    timeline_df = pd.DataFrame(timeline_data)
    fig = px.line(
        timeline_df, x="Year", y="Count", color="Concept",
        title="Concept Frequency Over Time",
        labels={"Count": "Mentions", "Year": "Publication Year"},
        template=(
            "plotly_white" if theme == THEME_PRESETS["Bright (Default)"]
            else "plotly_dark"
        ),
    )
    fig.update_layout(
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
        plot_bgcolor=theme.get("plotly_bg", "#ffffff"),
        font_color=theme.get("font", "#000000"),
    )
    st.plotly_chart(fig, width="stretch")


def render_cooccurrence_heatmap(
    nx_graph, valid_concepts, concept_abstract_map,
    top_n=30, theme=None,
) -> None:
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    top_concepts = sorted(
        valid_concepts,
        key=lambda c: len(concept_abstract_map.get(c, [])),
        reverse=True,
    )[:top_n]
    if len(top_concepts) < 3:
        st.info("Need at least 3 concepts for heatmap.")
        return
    n = len(top_concepts)
    matrix = np.zeros((n, n))
    for i, c1 in enumerate(top_concepts):
        for j, c2 in enumerate(top_concepts):
            if i == j:
                matrix[i][j] = len(concept_abstract_map.get(c1, []))
            elif nx_graph.has_edge(c1, c2):
                matrix[i][j] = nx_graph[c1][c2].get('cooccurrence', 0)
    fig = px.imshow(
        matrix, x=top_concepts, y=top_concepts,
        labels=dict(x="Concept", y="Concept", color="Co-occurrence"),
        title=f"Co-occurrence Heatmap (Top {n} Concepts)",
        color_continuous_scale="Viridis",
    )
    fig.update_layout(
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
        font_color=theme.get("font", "#000000"),
    )
    st.plotly_chart(fig, width="stretch")


# ============================================================================
# EXPORT FUNCTIONS
# ============================================================================
def export_graph(
    nx_graph, concept_abstract_map, export_format: str,
    include_metadata: bool = True,
) -> Tuple[Optional[bytes], Optional[str], Optional[str]]:
    if export_format == "GraphML":
        try:
            if include_metadata:
                nx_graph.graph['created'] = datetime.now().isoformat()
                nx_graph.graph['version'] = '6.1'
                nx_graph.graph['tool'] = 'DECLARMIMA-ConceptGraph'
            try:
                nx.write_graphml_lxml(nx_graph, "microstructure_graph.graphml")
            except Exception:
                nx.write_graphml(nx_graph, "microstructure_graph.graphml")
            with open("microstructure_graph.graphml", "rb") as f:
                return f.read(), "application/graphml+xml", "microstructure_graph.graphml"
        except Exception as e:
            st.error(f"GraphML export failed: {e}")
            return None, None, None
    elif export_format == "JSON (Full Metadata)":
        data = nx.node_link_data(nx_graph)
        if include_metadata:
            data['metadata'] = {
                'created': datetime.now().isoformat(),
                'version': '6.1',
                'tool': 'DECLARMIMA-ConceptGraph',
                'node_count': len(nx_graph.nodes()),
                'edge_count': len(nx_graph.edges()),
                'inferred_edges': sum(
                    1 for u, v, d in nx_graph.edges(data=True)
                    if d.get('inferred', False)
                ),
                'categories': list(set(
                    categorize_laser_concept(c) for c in nx_graph.nodes()
                )),
            }
        json_str = json.dumps(data, indent=2, default=str)
        return json_str.encode('utf-8'), "application/json", "microstructure_graph_full.json"
    elif export_format == "JSON (Compact)":
        data = nx.node_link_data(nx_graph)
        json_str = json.dumps(data, indent=2, default=str)
        return json_str.encode('utf-8'), "application/json", "microstructure_graph.json"
    elif export_format == "CSV (Edges + Metadata)":
        edge_data: List[Dict[str, Any]] = []
        for u, v, data in nx_graph.edges(data=True):
            row = {
                "source": u, "target": v,
                "weight": data.get('weight', 1),
                "cooccurrence": data.get('cooccurrence', 0),
                "semantic_similarity": data.get('semantic', 0),
                "edge_type": data.get('edge_type', 'unknown'),
                "inferred": data.get('inferred', False),
                "confidence": data.get('confidence', 1.0),
                "path": data.get('path', ''),
            }
            edge_data.append(row)
        csv_df = pd.DataFrame(edge_data)
        return csv_df.to_csv(index=False).encode('utf-8'), "text/csv", "microstructure_edges_enhanced.csv"
    elif export_format == "CSV (Nodes + Metadata)":
        node_data: List[Dict[str, Any]] = []
        for node in nx_graph.nodes():
            row = {
                "concept": node,
                "frequency": len(concept_abstract_map.get(node, [])),
                "degree": nx_graph.degree(node),
                "concept_type": nx_graph.nodes[node].get('concept_type', 'general'),
                "definition": nx_graph.nodes[node].get('definition', ''),
                "category": categorize_laser_concept(node),
            }
            row.update({
                k: v for k, v in nx_graph.nodes[node].items()
                if isinstance(v, (str, int, float, bool))
            })
            node_data.append(row)
        csv_df = pd.DataFrame(node_data)
        return csv_df.to_csv(index=False).encode('utf-8'), "text/csv", "microstructure_nodes_enhanced.csv"
    elif export_format == "PNG":
        try:
            pos = nx.spring_layout(nx_graph, seed=42)
            plt.figure(figsize=(14, 12), dpi=300)
            node_colors = [
                get_laser_category_color(n) for n in nx_graph.nodes()
            ]
            nx.draw(
                nx_graph, pos, with_labels=True,
                node_color=node_colors, edge_color='gray',
                node_size=400, font_size=7, font_weight='bold',
                edgecolors='white', linewidths=1,
            )
            buf = io.BytesIO()
            plt.savefig(
                buf, format='png', dpi=300,
                bbox_inches='tight', facecolor='white',
            )
            buf.seek(0)
            plt.close()
            return buf.read(), "image/png", "microstructure_graph.png"
        except Exception as e:
            st.error(f"PNG export failed: {e}")
            return None, None, None
    elif export_format == "SVG":
        try:
            pos = nx.spring_layout(nx_graph, seed=42)
            plt.figure(figsize=(14, 12), dpi=150)
            node_colors = [
                get_laser_category_color(n) for n in nx_graph.nodes()
            ]
            nx.draw(
                nx_graph, pos, with_labels=True,
                node_color=node_colors, edge_color='gray',
                node_size=400, font_size=7, font_weight='bold',
                edgecolors='white', linewidths=1,
            )
            buf = io.BytesIO()
            plt.savefig(
                buf, format='svg', bbox_inches='tight', facecolor='white',
            )
            buf.seek(0)
            plt.close()
            return buf.read(), "image/svg+xml", "microstructure_graph.svg"
        except Exception as e:
            st.error(f"SVG export failed: {e}")
            return None, None, None
    elif export_format == "GEXF":
        try:
            if include_metadata:
                nx_graph.graph['created'] = datetime.now().isoformat()
                nx_graph.graph['version'] = '6.1'
            nx.write_gexf(nx_graph, "microstructure_graph.gexf")
            with open("microstructure_graph.gexf", "rb") as f:
                return f.read(), "application/xml", "microstructure_graph.gexf"
        except Exception as e:
            st.error(f"GEXF export failed: {e}")
            return None, None, None
    return None, None, None


# ============================================================================
# REASONING DASHBOARD
# ============================================================================
def render_reasoning_dashboard(
    nx_graph, valid_concepts, ontology, extractor,
) -> None:
    st.subheader("🔍 Ontology-Based Reasoning Insights")
    type_counts: Dict[str, int] = defaultdict(int)
    for c in valid_concepts:
        if c in ontology.concepts:
            type_counts[ontology.concepts[c].concept_type.value] += 1
        else:
            type_counts["unknown"] += 1
    fig = px.pie(
        values=list(type_counts.values()),
        names=list(type_counts.keys()),
        title="Concept Type Distribution",
    )
    st.plotly_chart(fig, width="stretch")
    inferred_edges = [
        (u, v) for u, v, d in nx_graph.edges(data=True)
        if d.get('inferred', False)
    ]
    observed_edges = [
        (u, v) for u, v, d in nx_graph.edges(data=True)
        if not d.get('inferred', False)
    ]
    col1, col2, col3 = st.columns(3)
    col1.metric("Observed Edges", len(observed_edges))
    col2.metric("Inferred Edges", len(inferred_edges))
    col3.metric(
        "Inference Ratio",
        f"{len(inferred_edges) / max(len(observed_edges), 1):.2f}",
    )
    rel_types: Dict[str, int] = defaultdict(int)
    for u, v, d in nx_graph.edges(data=True):
        rel_types[d.get('edge_type', 'unknown')] += 1
    if rel_types:
        rel_df = pd.DataFrame(
            [(k, v) for k, v in rel_types.items()],
            columns=['Relationship Type', 'Count'],
        )
        rel_df = rel_df.sort_values('Count', ascending=False)
        st.dataframe(rel_df, width="stretch")
        fig = px.bar(
            rel_df, x='Relationship Type', y='Count',
            title="Edge Type Distribution",
            color='Relationship Type',
        )
        st.plotly_chart(fig, width="stretch")
    st.subheader("🔗 Inferred Method-Property Chains")
    method_nodes = [
        c for c in valid_concepts
        if c in ontology.concepts
        and ontology.concepts[c].concept_type == ConceptType.METHOD
    ]
    property_nodes = [
        c for c in valid_concepts
        if c in ontology.concepts
        and ontology.concepts[c].concept_type == ConceptType.PROPERTY
    ]
    chains_found: List[Dict[str, Any]] = []
    for method in method_nodes[:5]:
        for prop in property_nodes[:5]:
            paths = ontology.infer_path(method, prop, max_depth=3)
            if paths:
                chains_found.append({
                    "Method": method,
                    "Property": prop,
                    "Path Length": len(paths[0]),
                    "Path": " → ".join(paths[0]),
                })
    if chains_found:
        st.dataframe(pd.DataFrame(chains_found), width="stretch")
    else:
        st.info("No direct inference chains found. Build graph with more concepts.")
    st.subheader("📚 Synonym Resolution Examples")
    synonym_examples = [
        ("gaussian beam", "laser_beam_profile"),
        ("melt pool", "melt_pool"),
        ("marangoni", "marangoni_convection"),
        ("imc", "intermetallic_compounds"),
        ("hea", "high_entropy_alloy"),
    ]
    syn_data: List[Dict[str, Any]] = []
    for original, expected in synonym_examples:
        resolved = ontology.resolve_concept(original)
        syn_data.append({
            "Original": original,
            "Expected": expected,
            "Resolved": resolved,
            "Match": (
                "✅" if resolved == expected
                else ("⚠️" if resolved else "❌")
            ),
        })
    st.dataframe(pd.DataFrame(syn_data), width="stretch")
    st.subheader("🏛️ Concept Hierarchy")
    hierarchy_data: List[Dict[str, str]] = []
    for concept in valid_concepts[:20]:
        if concept in ontology.concepts:
            node = ontology.concepts[concept]
            if node.hypernyms:
                for hyp in node.hypernyms:
                    hierarchy_data.append({
                        "Child": concept, "Parent": hyp,
                        "Relation": "is-a",
                    })
            if node.hyponyms:
                for hyp in node.hyponyms:
                    if hyp in valid_concepts:
                        hierarchy_data.append({
                            "Parent": concept, "Child": hyp,
                            "Relation": "has-subtype",
                        })
    if hierarchy_data:
        st.dataframe(
            pd.DataFrame(hierarchy_data), width="stretch",
        )
    else:
        st.info("No hierarchical relationships found in current concept set.")


# ============================================================================
# MICROTRANSFORMER #2: UI RENDERING (with Laser expert labels)
# ----------------------------------------------------------------------------
# v6.2 FIX: The postprocessing panel no longer writes to widget-backed keys.
# All widget keys are seeded by `init_widget_defaults()` at the top of main().
# Resets happen inside `on_click` callbacks, which run *before* widgets render.
# ============================================================================
def render_microtransformer_postprocessing_panel() -> Dict[str, Any]:
    """Postprocessing customization panel for Microtransformer visualizations.

    Returns a dict the caller consumes directly. The panel never writes to
    a widget-backed session-state key outside of callbacks.
    """

    def _reset_mt_post_defaults() -> None:
        for k in (
            "mt_post_cmap",
            "mt_post_cmap_reverse",
            "mt_post_font_size",
            "mt_post_title_size",
            "mt_post_sankey_pad",
            "mt_post_sankey_opacity",
            "mt_post_bar_text_pos",
            "mt_post_bar_text_size",
        ):
            st.session_state[k] = _MT_WIDGET_DEFAULTS[k]

    with st.expander("🎨 Microtransformer Visualization Customization", expanded=False):
        st.markdown("**Colormap & Theme**")
        col1, col2 = st.columns(2)
        with col1:
            # NOTE: no manual write to st.session_state["mt_post_cmap"].
            # The widget with key="mt_post_cmap" owns that key.
            st.selectbox(
                "Colormap (Postprocessing)",
                options=list(SUPPORTED_COLORMAPS.keys()),
                key="mt_post_cmap",
            )
        with col2:
            st.checkbox("Reverse Colormap", key="mt_post_cmap_reverse")

        st.markdown("**Typography**")
        col3, col4 = st.columns(2)
        with col3:
            st.slider("Font Size", 8, 24, key="mt_post_font_size")
        with col4:
            st.slider("Title Size", 12, 32, key="mt_post_title_size")

        st.markdown("**Sankey & Bar Settings**")
        col5, col6, col7, col8 = st.columns(4)
        with col5:
            st.slider("Sankey Node Padding", 5, 50, key="mt_post_sankey_pad")
        with col6:
            st.slider("Sankey Link Opacity", 0.1, 1.0, 0.4,
                      step=0.05, key="mt_post_sankey_opacity")
        with col7:
            st.selectbox(
                "Bar Text Position",
                ["outside", "inside", "auto", "none"],
                key="mt_post_bar_text_pos",
            )
        with col8:
            st.slider("Bar Text Size", 6, 16, key="mt_post_bar_text_size")

        st.button(
            "🔄 Reset to Defaults",
            key="mt_post_reset",
            on_click=_reset_mt_post_defaults,
        )

    return {
        "cmap": st.session_state.get("mt_post_cmap", "viridis"),
        "font_size": st.session_state.get("mt_post_font_size", 11),
        "title_size": st.session_state.get("mt_post_title_size", 15),
        "font_family": st.session_state.get(
            "mt_font_family", "Inter, Segoe UI, Roboto, sans-serif"
        ),
        "sankey_pad": st.session_state.get("mt_post_sankey_pad", 15),
        "sankey_opacity": st.session_state.get("mt_post_sankey_opacity", 0.4),
        "bar_text_position": st.session_state.get("mt_post_bar_text_pos", "outside"),
        "bar_text_size": st.session_state.get("mt_post_bar_text_size", 12),
    }


def render_chord_diagram(token_labels: List[str], routing_np: np.ndarray,
                         scale: List[str], theme: Dict) -> go.Figure:
    """
    Render a chord diagram showing token → expert flow.
    Falls back to a matrix heatmap if the chord library is unavailable.
    """
    try:
        from chord import Chord
        # Build a matrix: rows = tokens (sources), cols = experts (targets)
        n_tokens, n_experts = routing_np.shape
        matrix = np.zeros((n_tokens + n_experts, n_tokens + n_experts))
        for i, token in enumerate(token_labels):
            top_indices = np.argsort(routing_np[i])[-3:][::-1]
            for j in top_indices:
                matrix[i, n_tokens + j] = routing_np[i][j]

        names = [f"T: {t}" for t in token_labels] + LASER_EXPERT_LABELS
        chord_fig = Chord(matrix, names=names, colors=scale)
        fig = chord_fig.plotly_chord()
        fig = apply_mt_chart_style(fig, theme, is_axial=False)
        fig.update_layout(
            title_text="Token → Expert Routing Chord Diagram",
            height=550,
            margin=dict(l=80, r=80, t=80, b=80),
        )
        return fig
    except ImportError:
        # Fallback: arc-style heatmap using Plotly
        n_tokens, n_experts = routing_np.shape
        matrix = np.zeros((n_tokens, n_experts))
        for i in range(n_tokens):
            top_indices = np.argsort(routing_np[i])[-3:][::-1]
            for j in top_indices:
                matrix[i, j] = routing_np[i][j]

        fig = px.imshow(
            matrix,
            x=LASER_EXPERT_LABELS,
            y=token_labels,
            labels=dict(x="Expert Domain", y="Path Token", color="Activation"),
            color_continuous_scale=scale,
            aspect="auto",
            height=450,
            title="Token → Expert Routing Matrix (Chord fallback)",
        )
        fig = apply_mt_chart_style(fig, theme, is_axial=True)
        return fig


def render_microtransformer_kg_rag_tab(analysis_data: Dict, ontology: DomainOntology):
    st.subheader("🧠 Microtransformer #2: LatentMoE KG‑RAG Extractor")
    st.markdown("""
    Encodes graph traversals (node‑edge‑node) using **Latent Mixture of Experts**.
    Pick a source and target concept – the shortest path is tokenised and fed through
    32 specialised latent domains for laser-microstructure interaction in multicomponent alloys.
    """)

    if not analysis_data or "nx_graph" not in analysis_data:
        st.info("Please build the concept graph first.")
        return

    # Use the safeguard to ensure ontology is never empty
    ontology = ensure_ontology_populated()
    nx_graph = analysis_data["nx_graph"]
    concept_to_id = analysis_data["concept_to_id"]
    num_nodes = len(concept_to_id)

    if num_nodes < 2:
        st.error("Graph has fewer than 2 nodes.")
        return

    # Added ConceptType.MODEL so models aren't hidden
    type_order = [
        ConceptType.MATERIAL, ConceptType.PARAMETER, ConceptType.PHENOMENON,
        ConceptType.PROPERTY, ConceptType.PROCESS, ConceptType.METHOD,
        ConceptType.MODEL, ConceptType.MICROSTRUCTURE, ConceptType.GENERAL,
    ]
    type_labels = {
        ConceptType.MATERIAL: "📦 Materials",
        ConceptType.PARAMETER: "🎛️ Parameters",
        ConceptType.PHENOMENON: "⚡ Phenomena",
        ConceptType.PROPERTY: "📊 Properties",
        ConceptType.PROCESS: "🔥 Processes",
        ConceptType.METHOD: "🔬 Methods",
        ConceptType.MODEL: "🧠 Configurations",
        ConceptType.MICROSTRUCTURE: "🏗️ Microstructure",
        ConceptType.GENERAL: "📋 General",
    }

    graph_concepts = set(concept_to_id.keys())
    ontology_concepts = set(ontology.concepts.keys())
    all_available = sorted(graph_concepts | ontology_concepts)
    in_graph = {c for c in all_available if c in concept_to_id}

    grouped_options = []
    for ctype in type_order:
        members = [c for c in all_available if ontology.get_concept_type(c) == ctype]
        if members:
            grouped_options.append(f"--- {type_labels.get(ctype, ctype.value)} ---")
            for m in members:
                tag = " ✅" if m in in_graph else " ⚠️ not in graph"
                grouped_options.append(f"{m}{tag}")

    separator_set = {s for s in grouped_options if s.startswith("--- ")}

    def strip_tag(option_str: Optional[str]) -> str:
        if not option_str:
            return option_str
        for marker in [" ✅", " ⚠️ not in graph"]:
            if option_str.endswith(marker):
                return option_str[:-len(marker)]
        return option_str

    QUERY_CONCEPT_MAP = [
        (r"\bmodulus\b.*\bstress\b", "youngs_modulus", "von_mises_stress"),
        (r"\bstress\b.*\bmodulus\b", "von_mises_stress", "youngs_modulus"),
        (r"\bratio\b.*\bmicrostructure\b", "solid_liquid_ratio", "microstructure_length"),
        (r"\bmicrostructure\b.*\bratio\b", "microstructure_length", "solid_liquid_ratio"),
        (r"\boverpotential\b.*\bgrowth\b", "overpotential", "microstructure_growth"),
        (r"\bgrowth\b.*\boverpotential\b", "microstructure_growth", "overpotential"),
        (r"\beigenstrain\b.*\benergy\b", "eigenstrain", "mechanical_free_energy"),
        (r"\benergy\b.*\beigenstrain\b", "mechanical_free_energy", "eigenstrain"),
        (r"\bphi\b.*\beta\b", "order_parameter_phi", "order_parameter_eta"),
        (r"\beta\b.*\bphi\b", "order_parameter_eta", "order_parameter_phi"),
    ]

    quick_query = st.text_input(
        "Or type a natural‑language question:",
        value=st.session_state.get('synced_query', "How does a Gaussian beam profile affect melt pool depth compared to a Flat-Top beam?"),
        key="mt_quick_query",
        placeholder="e.g., How does a Gaussian beam profile affect melt pool depth?",
    )

    nlp_src, nlp_tgt = None, None
    if quick_query.strip():
        q_lower = quick_query.lower()
        for pattern, src_concept, tgt_concept in QUERY_CONCEPT_MAP:
            if re.search(pattern, q_lower):
                if src_concept in all_available:
                    nlp_src = src_concept
                if tgt_concept in all_available:
                    nlp_tgt = tgt_concept
                break

    def find_option_index(concept_name: str) -> int:
        for i, opt in enumerate(grouped_options):
            if strip_tag(opt) == concept_name:
                return i
        return 0

    if nlp_src and nlp_tgt:
        default_src_idx = find_option_index(nlp_src)
        default_tgt_idx = find_option_index(nlp_tgt)
    else:
        default_src_idx = find_option_index("solid_liquid_ratio")
        default_tgt_idx = find_option_index("microstructure_length")

    col1, col2 = st.columns(2)
    with col1:
        src_option = st.selectbox(
            "Source Concept:",
            options=grouped_options,
            index=default_src_idx,
            key="mt_src_select",
        )
    with col2:
        tgt_option = st.selectbox(
            "Target Concept:",
            options=grouped_options,
            index=default_tgt_idx,
            key="mt_tgt_select",
        )

    selected_src = None if src_option in separator_set else strip_tag(src_option)
    selected_tgt = None if tgt_option in separator_set else strip_tag(tgt_option)

    if nlp_src and nlp_tgt:
        st.success(f"🧠 NLP parsed: **{nlp_src}** → **{nlp_tgt}** (dropdowns auto-set)")

    if selected_src and selected_tgt and selected_src == selected_tgt:
        st.error("Source and target must be different concepts.")
        selected_src = None

    torch.manual_seed(int(st.session_state.get("mt_seed", 42)))
    kg_model = LatentMoEKGExtractor(num_nodes, NUM_EDGE_TYPES)
    kg_model.eval()

    # --- QDWA Router Prior ---
    xi = st.sidebar.slider(
        "Router prior strength ξ (QDWA)",
        0.0, 2.0, 1.0, 0.25, key="mt_prior_xi"
    )
    router_prior = None
    la = st.session_state.get("last_query_analysis")
    if xi > 0 and la is not None and getattr(la, "category_weights", None):
        prior = np.array([
            math.log(max(la.category_weights.get(EXPERT_CATEGORY[i], 0.25), 1e-4))
            for i in range(32)
        ])
        router_prior = torch.tensor(xi * prior, dtype=torch.float32)

    # --- CHART CUSTOMIZATION UI ---
    st.markdown("---")
    st.markdown("#### 🔬 Expert Routing Activation Analysis")

    def _reset_mt_chart_defaults() -> None:
        for k in (
            "mt_cmap", "mt_font_family", "mt_font_size",
            "mt_title_size", "mt_cbar_len", "mt_cbar_thick",
            "mt_cbar_title", "mt_show_grid", "mt_seed",
        ):
            st.session_state[k] = _MT_WIDGET_DEFAULTS[k]

    with st.expander("🎨 Chart Customization (colormap, fonts, colorbar)", expanded=False):
        _cmaps = list(SUPPORTED_COLORMAPS.keys())
        # NOTE: no `index=...` and no manual write — the widget with
        # key="mt_cmap" owns this key. Its initial value was seeded by
        # init_widget_defaults() before any widget was created.
        st.selectbox(
            "Colormap:",
            options=_cmaps,
            key="mt_cmap",
            help=(
                "Sequential (viridis/inferno/turbo) best for heatmaps; "
                "jet/rainbow are popular but not colorblind-safe."
            ),
        )
        st.selectbox(
            "Font family (labels, ticks, colorbar):",
            [
                "Inter, Segoe UI, Roboto, sans-serif",
                "Arial, Helvetica, sans-serif",
                "Georgia, serif",
                "Courier New, monospace",
                "Times New Roman, serif",
            ],
            key="mt_font_family",
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.slider("Tick font size", 8, 20, key="mt_font_size")
        c2.slider("Title font size", 10, 26, key="mt_title_size")
        c3.slider("Colorbar length", 0.3, 1.0, step=0.05, key="mt_cbar_len")
        c4.slider("Colorbar thickness (px)", 6, 40, key="mt_cbar_thick")
        st.text_input("Colorbar title", key="mt_cbar_title")
        st.checkbox("Show gridlines", key="mt_show_grid")
        st.number_input("Torch seed (reproducible demo)", 0, 9999, key="mt_seed")
        st.button(
            "🔄 Reset Chart Defaults",
            key="mt_chart_reset",
            on_click=_reset_mt_chart_defaults,
        )

    if st.button("⚡ Run LatentMoE Inference on Path", type="primary"):
        if not selected_src or not selected_tgt:
            st.warning("Please select both source and target.")
        elif selected_src == selected_tgt:
            st.warning("Source and target must be different.")
        else:
            path = None
            if selected_src in concept_to_id and selected_tgt in concept_to_id:
                if selected_src in nx_graph and selected_tgt in nx_graph:
                    try:
                        path = nx.shortest_path(nx_graph, source=selected_src, target=selected_tgt)
                        st.success(f"✅ Path found in graph: {' → '.join(path)}")
                    except nx.NetworkXNoPath:
                        pass

            if path is None:
                ontology_paths = ontology.infer_path(selected_src, selected_tgt, max_depth=3)
                if ontology_paths:
                    path = ontology_paths[0]
                    st.info(f"🔍 Ontology inference path: {' → '.join(path)}")
                else:
                    st.error(f"No path found between `{selected_src}` and `{selected_tgt}`.")
                    path = None

            if path is None:
                st.session_state.pop("mt_last_run", None)
            else:
                st.success(f"🚀 Processing Path: {' → '.join(path)}")
                node_indices = []
                ontology_only_tokens = []
                for n in path:
                    if n in concept_to_id:
                        node_indices.append(concept_to_id[n])
                    else:
                        node_indices.append(0)
                        ontology_only_tokens.append(n)
                node_seq = torch.tensor([node_indices], dtype=torch.long)

                edge_indices = []
                for i in range(len(path) - 1):
                    edge_data = nx_graph.get_edge_data(path[i], path[i+1])
                    if edge_data:
                        rel_str = edge_data.get('edge_type', 'semantic').upper()
                        edge_indices.append(RELATIONSHIP_TO_IDX.get(rel_str, 0))
                    else:
                        rel = next((r for r in ontology.relationships if r.source == path[i] and r.target == path[i+1]), None)
                        if rel:
                            edge_indices.append(RELATIONSHIP_TO_IDX.get(rel.rel_type.name, 0))
                        else:
                            edge_indices.append(RELATIONSHIP_TO_IDX.get("INFLUENCES", 0))
                edge_seq = torch.tensor([edge_indices], dtype=torch.long)

                if ontology_only_tokens:
                    st.caption(f"⚠️ Tokens {ontology_only_tokens} are ontology-only (node ID 0).")

                with torch.no_grad():
                    out, routing_weights = kg_model(node_seq, edge_seq, router_prior=router_prior)

                avg_weights = routing_weights.mean(dim=1).squeeze(0).numpy()
                st.session_state["mt_last_run"] = {
                    "path": path,
                    "routing": routing_weights.squeeze(0).numpy(),
                    "avg": avg_weights,
                }

    # --- Postprocessing customization panel ---
    post_params = render_microtransformer_postprocessing_panel()

    run = st.session_state.get("mt_last_run")
    if run:
        path = run["path"]
        routing_np = run["routing"]
        avg_weights = run["avg"]
        token_labels = [display_config_text(n.replace("_", " ").title()) for n in path]
        theme = THEME_PRESETS.get(st.session_state.get("theme", "Bright (Default)"), THEME_PRESETS["Bright (Default)"])
        scale = plotly_continuous_scale(post_params.get("cmap", "viridis"))

        # --- Enhanced Heatmap with Custom Hovertext ---
        st.markdown("#### 📊 Per‑Token Expert Routing Heatmap")
        per_token_df = pd.DataFrame(routing_np, index=token_labels, columns=LASER_EXPERT_LABELS)

        hover_text = []
        for i, token in enumerate(token_labels):
            token_row = []
            for j, expert in enumerate(LASER_EXPERT_LABELS):
                token_row.append(
                    f"<b>Token:</b> {token}<br>"
                    f"<b>Expert:</b> {expert}<br>"
                    f"<b>Weight:</b> {routing_np[i][j]:.4f}<br>"
                    f"<b>Rank:</b> {np.argsort(np.argsort(-routing_np[i]))[j] + 1}/32"
                )
            hover_text.append(token_row)

        fig_heat = px.imshow(
            per_token_df.T,
            labels=dict(x="Path Token", y="Expert Domain", color="Activation"),
            color_continuous_scale=scale,
            aspect="auto",
            height=450
        )

        fig_heat.update_traces(hoverinfo="text", text=hover_text, customdata=hover_text)
        fig_heat.update_layout(hovermode="closest")
        fig_heat.update_layout(
            font=dict(family=post_params.get("font_family"), size=post_params.get("font_size", 11), color=theme["font"]),
            title=dict(font=dict(size=post_params.get("title_size", 15)))
        )

        st.plotly_chart(apply_mt_chart_style(fig_heat, theme), width="stretch")

        # --- Sankey / Chord ---
        st.markdown("#### 🌊 Token-to-Expert Routing Flow")
        chart_type = st.radio("Flow chart type:", ["Sankey", "Chord"], index=0, horizontal=True)

        if chart_type == "Sankey":
            sanky_tokens = [f"Token: {t}" for t in token_labels]
            sanky_experts = LASER_EXPERT_LABELS
            sankey_labels = sanky_tokens + sanky_experts

            sanky_sources = []
            sanky_targets = []
            sanky_values = []

            for i, token in enumerate(sanky_tokens):
                token_weights = routing_np[i]
                top_indices = np.argsort(token_weights)[-3:][::-1]
                for idx in top_indices:
                    val = float(token_weights[idx])
                    if val > 0:
                        sanky_sources.append(sankey_labels.index(token))
                        sanky_targets.append(sankey_labels.index(sanky_experts[idx]))
                        sanky_values.append(val)

            token_colors = px.colors.qualitative.Pastel[:len(sanky_tokens)]
            expert_colors = scale[:len(sanky_experts)]
            node_colors = token_colors + expert_colors

            link_colors = []
            for s in sanky_sources:
                hex_color = node_colors[s]
                if isinstance(hex_color, str) and hex_color.startswith('rgb('):
                    rgb_vals = hex_color[4:-1].split(',')
                    link_colors.append(f"rgba({rgb_vals[0].strip()},{rgb_vals[1].strip()},{rgb_vals[2].strip()},0.4)")
                elif isinstance(hex_color, str) and hex_color.startswith('#') and len(hex_color) == 7:
                    r = int(hex_color[1:3], 16)
                    g = int(hex_color[3:5], 16)
                    b = int(hex_color[5:7], 16)
                    link_colors.append(f"rgba({r},{g},{b},0.4)")
                else:
                    link_colors.append("rgba(100,100,100,0.4)")

            fig_sankey = go.Figure(data=[go.Sankey(
                node=dict(
                    pad=post_params.get("sankey_pad", 15),
                    thickness=20,
                    line=dict(color="black", width=0.5),
                    label=sankey_labels,
                    color=node_colors
                ),
                link=dict(
                    source=sanky_sources,
                    target=sanky_targets,
                    value=sanky_values,
                    color=link_colors
                )
            )])

            fig_sankey.update_layout(
                title_text="LatentMoE Routing Flow (Top 3 Experts per Token)",
                height=500,
                font=dict(
                    family=post_params.get("font_family", "Inter, Segoe UI, Roboto, sans-serif"),
                    size=max(11, post_params.get("font_size", 11) - 1),
                    color=theme.get("font", "#000000")
                )
            )
            st.plotly_chart(apply_mt_chart_style(fig_sankey, theme, is_axial=False), width="stretch")
        else:
            fig_chord = render_chord_diagram(token_labels, routing_np, scale, theme)
            st.plotly_chart(apply_mt_chart_style(fig_chord, theme, is_axial=False), width="stretch")

        # --- Enhanced Bar Chart ---
        st.markdown("#### 📊 Averaged Expert Activation")

        df_experts = pd.DataFrame({
            "Expert Domain": LASER_EXPERT_LABELS,
            "Activation Weight": avg_weights,
        }).sort_values("Activation Weight", ascending=False)

        df_active = df_experts[df_experts["Activation Weight"] > 0.05].copy()

        if df_active.empty:
            st.warning("No experts exceed the 0.05 activation threshold — showing all experts instead.")
            df_active = df_experts.copy()

        fig = px.bar(
            df_active,
            x="Expert Domain",
            y="Activation Weight",
            title=f"Top Activated Experts: {' → '.join(token_labels)}",
            color="Activation Weight",
            color_continuous_scale=scale,
            text=df_active["Activation Weight"].apply(lambda x: f"{x:.3f}")
        )

        fig.update_traces(
            textposition=post_params.get("bar_text_position", "outside"),
            textfont_size=post_params.get("bar_text_size", 12)
        )
        y_max = float(df_active["Activation Weight"].max()) if not df_active.empty else 1.0
        fig.update_layout(
            xaxis_tickangle=-45,
            height=450,
            yaxis=dict(range=[0, y_max * 1.15]),
            font=dict(family=post_params.get("font_family"), size=post_params.get("font_size", 11), color=theme["font"])
        )
        st.plotly_chart(apply_mt_chart_style(fig, theme), width="stretch")

        st.markdown("**Top Activated Experts:**")
        top_experts = df_experts.head(4)
        cols = st.columns(4)
        for i, (_, row) in enumerate(top_experts.iterrows()):
            with cols[i]:
                st.metric(row["Expert Domain"], f"{row['Activation Weight']:.3f}")

        st.markdown("#### 🔬 Scientific Interpretation")
        interpretation_map = {
            "Laser Beam Profiles": "Spatial distribution of laser energy dictating thermal gradients and melt pool shape.",
            "Gaussian Beam": "Peak energy at center; creates deep, narrow melt pools with high Marangoni flow.",
            "Flat-Top Beam": "Uniform energy distribution; yields wider, shallower melt pools with reduced spatter.",
            "Ring Beam": "Annular energy profile; controls keyhole stability and reduces porosity in deep penetration welding.",
            "Bessel Beam": "Non-diffracting beam; maintains focal intensity over extended depths for thick-section processing.",
            "Melt Pool Dynamics": "Fluid flow, heat transfer, and mass transport within the molten zone driven by laser input.",
            "Marangoni Convection": "Surface-tension-driven fluid flow dominating heat and solute redistribution in the melt pool.",
            "Thermal Distribution": "Spatial-temporal temperature field dictating phase stability and thermal gradients.",
            "Phase Transformation": "Solid-state or melting/solidification transitions driven by local thermal history.",
            "Phase Field Method": "Diffuse-interface computational framework tracking microstructural evolution without explicit boundary tracking.",
            "Order Parameter Evolution": "Continuous field variables distinguishing solid, liquid, and distinct grain orientations.",
            "Gibbs Free Energy": "Thermodynamic driving force for phase transformations, highly dependent on local composition and temperature.",
            "Interfacial Energy": "Energy penalty at phase boundaries governing grain growth morphology and coarsening kinetics.",
            "Thermal Conductivity": "Rate of heat dissipation through the material, heavily temperature-dependent in multicomponent alloys.",
            "Absorptivity & Reflectivity": "Fraction of laser energy coupled into the material; varies dynamically with surface temperature and phase state.",
            "Multicomponent Alloys": "Alloys with 3+ principal elements exhibiting complex phase diagrams and sluggish diffusion.",
            "High Entropy Alloys": "Equiatomic or near-equiatomic alloys leveraging configurational entropy for enhanced mechanical/thermal properties.",
            "Al-based Alloys": "Lightweight alloys (e.g., Al-Si-Mg) prone to keyhole porosity and hot cracking during laser processing.",
            "Sn-based Alloys": "Low-melting alloys (e.g., Sn-Ag-Cu) used in laser soldering; highly sensitive to IMC growth kinetics.",
            "Intermetallic Compounds": "Brittle, ordered phases (e.g., Cu6Sn5, Ti3Au) forming at interfaces; thickness dictates joint reliability.",
            "Cu6Sn5 Growth": "IMC layer growth kinetics in Sn-based solders; parabolic growth driven by Sn/Cu interdiffusion.",
            "Ti3Au Formation": "Intermetallic phase in Ti-Au systems; exhibits superior corrosion resistance and antibacterial properties.",
            "Powder Bed Characteristics": "Particle size distribution, morphology, and packing density governing laser absorptance and melt pool stability.",
            "Particle Size Distribution": "Statistical spread of powder diameters; influences bed density and susceptibility to balling defects.",
            "Selective Laser Melting": "Powder-bed fusion process using a focused laser to fully melt and consolidate metal powder layer-by-layer.",
            "Laser Powder Bed Fusion": "Industrial AM process category encompassing SLM; characterized by rapid heating/cooling cycles.",
            "Spatter Formation": "Ejection of molten droplets due to recoil pressure or keyhole instability; causes surface roughness and porosity.",
            "Porosity Evolution": "Nucleation, growth, and entrapment of gas/keyhole pores during rapid solidification.",
            "Defect Evolution Rate": "Kinetics of pore formation, crack propagation, or balling under specific laser energy densities.",
            "Microstructure Evolution": "Temporal development of grain morphology, phase fractions, and precipitate distributions.",
            "Physics-Informed Digital Twins": "Hybrid models combining PDE-based physics with ML to predict AM outcomes in real-time.",
            "Process-Structure-Property": "The fundamental AM paradigm linking laser parameters to microstructure and final mechanical performance.",
        }
        top3_names = df_experts.head(3)["Expert Domain"].tolist()
        for expert_name in top3_names:
            interp = interpretation_map.get(expert_name, "Routing capacity allocated to decode this microstructure-evolution domain.")
            st.info(f"**{expert_name}**: {interp}")

        st.markdown("#### 🔗 Reasoning Chain Along Path")
        for i in range(len(path) - 1):
            src_name = display_config_text(path[i].replace("_", " ").title())
            tgt_name = display_config_text(path[i + 1].replace("_", " ").title())
            rel_desc = "unknown"
            for r in ontology.relationships:
                if r.source == path[i] and r.target == path[i + 1]:
                    rel_desc = f"{r.rel_type.value} (confidence: {r.confidence:.2f})"
                    break
            token_experts = pd.DataFrame({"Expert": LASER_EXPERT_LABELS, "Weight": routing_np[i]}).sort_values("Weight", ascending=False)
            top2 = ", ".join(f"{row['Expert']} ({row['Weight']:.3f})" for _, row in token_experts.head(2).iterrows())
            st.markdown(f"**Step {i+1}**: `{src_name}` --[{rel_desc}]--> `{tgt_name}`  *(top experts: {top2})*")


def split_into_batches(
    df: pd.DataFrame, batch_size: int
) -> Iterator[Tuple[int, pd.DataFrame]]:
    total_batches = math.ceil(len(df) / batch_size)
    for i in range(total_batches):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, len(df))
        yield start_idx, df.iloc[start_idx:end_idx]


def merge_graphs(existing_graph: nx.Graph, new_graph: nx.Graph) -> nx.Graph:
    merged = existing_graph
    for node, data in new_graph.nodes(data=True):
        if node in merged:
            merged.nodes[node]["frequency"] = (
                merged.nodes[node].get("frequency", 0)
                + data.get("frequency", 0)
            )
            for attr in ("concept_type", "definition"):
                if not merged.nodes[node].get(attr) and data.get(attr):
                    merged.nodes[node][attr] = data[attr]
        else:
            merged.add_node(node, **data)
    for u, v, data in new_graph.edges(data=True):
        if merged.has_edge(u, v):
            ed = merged[u][v]
            ed["cooccurrence"] = (
                ed.get("cooccurrence", 0) + data.get("cooccurrence", 0)
            )
            ed["semantic"] = max(
                ed.get("semantic", 0) or 0, data.get("semantic", 0) or 0
            )
            ed["inferred"] = bool(ed.get("inferred", False)) or bool(
                data.get("inferred", False)
            )
            if data.get("confidence") is not None:
                ed["confidence"] = max(
                    ed.get("confidence", 0), data["confidence"]
                )
            if data.get("path") and not ed.get("path"):
                ed["path"] = data["path"]
            if (
                ed.get("edge_type", "cooccurrence") == "cooccurrence"
                and data.get("edge_type") not in (None, "cooccurrence")
            ):
                ed["edge_type"] = data["edge_type"]
        else:
            merged.add_edge(u, v, **data)
    return merged


def recompute_edge_weights(nx_graph: nx.Graph, config: Dict) -> None:
    cooc_w = config.get("COOCCURRENCE_WEIGHT", 0.7)
    sem_w = config.get("SEMANTIC_WEIGHT", 0.2)
    inf_w = config.get("INFERENCE_WEIGHT", 0.1)
    for _, _, data in nx_graph.edges(data=True):
        cooc = data.get("cooccurrence", 0)
        sem = data.get("semantic", 0) or 0
        inf = 1.0 if data.get("inferred", False) else 0.0
        conf = data.get("confidence", 0.5)
        data["weight"] = cooc_w * cooc + sem_w * sem + inf_w * inf * conf


def extract_doc_metrics(text: str) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    gpa_matches = re.findall(r'(\d+(?:\.\d+)?)\s*gpa', text, re.I)
    if gpa_matches:
        metrics['youngs_modulus_gpa'] = [float(m) for m in gpa_matches]
    mv_matches = re.findall(r'(\d+(?:\.\d+)?)\s*mv\b', text, re.I)
    if mv_matches:
        metrics['overpotential_mv'] = [float(m) for m in mv_matches]
    um_matches = re.findall(r'(\d+(?:\.\d+)?)\s*(?:µm|um|micron)s?', text, re.I)
    if um_matches:
        metrics['microstructure_length_um'] = [float(m) for m in um_matches]
    ratio_matches = re.findall(r'(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)', text)
    if ratio_matches:
        metrics['ratios'] = [float(a) / float(b) if float(b) != 0 else 0.0 for a, b in ratio_matches]
    return metrics


class IncrementalGraphBuilder(ReasoningEnhancedGraphBuilder):
    @timed
    def build_batch_graph(
        self,
        batch_concepts: List[List[str]],
        valid_concepts: List[str],
        concept_to_id: Dict[str, int],
        batch_doc_freq: Dict[str, int],
        embed_model=None,
        config: Dict = None,
    ) -> nx.Graph:
        if config is None:
            config = get_adaptive_config(1000)
        nx_graph = nx.Graph()
        for c in valid_concepts:
            concept_type = self.ontology.get_concept_type(c)
            definition = self.ontology.get_definition(c)
            nx_graph.add_node(
                c,
                frequency=batch_doc_freq.get(c, 0),
                concept_type=concept_type.value,
                definition=definition,
                degree=0,
            )
        cooccurrence_map: Dict[Tuple[str, str], int] = defaultdict(int)
        for concepts in batch_concepts:
            valid_in_doc = [c for c in concepts if c in concept_to_id]
            for i in range(len(valid_in_doc)):
                for j in range(i + 1, len(valid_in_doc)):
                    u, v = valid_in_doc[i], valid_in_doc[j]
                    if u != v:
                        key = tuple(sorted([u, v]))
                        cooccurrence_map[key] += 1
        for (u, v), count in cooccurrence_map.items():
            nx_graph.add_edge(
                u, v,
                weight=float(count),
                cooccurrence=count,
                semantic=0.0,
                edge_type='cooccurrence',
                inferred=False,
            )
        if embed_model and len(valid_concepts) >= 10:
            self._add_semantic_edges(
                nx_graph, valid_concepts, embed_model, config
            )
        if st.session_state.get('use_inference', True):
            self._add_inferred_edges(nx_graph, valid_concepts)
        self._add_hierarchical_edges(nx_graph, valid_concepts)
        self._compute_final_weights(nx_graph, config)
        return nx_graph


def reset_batch_state(clear_analysis: bool = False) -> None:
    st.session_state.batch_state = None
    st.session_state.pop("batch_trigger", None)
    if clear_analysis:
        st.session_state.analysis_data = None
        st.session_state.burst_df = None
        st.session_state.drift_df = None
        st.session_state.genealogy_df = None
        st.session_state.bridge_df = None
        st.session_state.motifs = {}
        st.session_state.edit_history = GraphEditHistory()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def render_batch_processing_controls() -> None:
    st.markdown("---")
    st.subheader("📦 Batch Processing (≤1 GB RAM)")
    st.toggle(
        "Enable batch processing",
        key="batch_mode",
        help=(
            "Process documents in small batches with incremental graph "
            "merging and memory cleanup after each batch. Recommended for "
            "Streamlit Cloud free tier (1 GB RAM)."
        ),
    )
    if not st.session_state.get("batch_mode", False):
        return
    st.slider(
        "Batch size (documents)", 100, 2000, 1000, 100,
        key="batch_size",
        help="Smaller batches = lower peak memory but more merge steps.",
    )
    st.slider(
        "GNN epochs (final training)", 10, 50, 40, 5,
        key="batch_gnn_epochs",
        help="GNN is trained ONCE on the final merged graph.",
    )
    bs = st.session_state.get("batch_state")
    if bs:
        total = max(bs.get("total_batches", 1), 1)
        done = bs.get("next_batch", 0)
        st.progress(done / total)
        st.caption(
            f"Batch {done}/{total} • "
            f"{bs.get('docs_processed', len(bs.get('all_texts', {})))} "
            f"docs processed • "
            f"{len(bs.get('all_texts', {}))} texts cached"
        )
    col_next, col_all = st.columns(2)
    with col_next:
        if st.button(
            "▶️ Next batch", width="stretch",
            disabled=bool(bs and bs.get("done")),
        ):
            st.session_state["batch_trigger"] = "next"
    with col_all:
        if st.button(
            "⏩ All remaining", width="stretch",
            disabled=bool(bs and bs.get("done")),
        ):
            st.session_state["batch_trigger"] = "all"
    if bs:
        if st.button("🗑️ Reset batch state", width="stretch"):
            reset_batch_state(clear_analysis=True)
            st.success("Batch state cleared!")
            st.rerun()
    else:
        st.caption(
            "Click 🚀 Build Concept Graph (or ▶️ Next batch) to start."
        )


BATCH_TEXT_STORE_CAP = 4000


def build_query_whitelist(st_session, max_depth: int = 2):
    if not st_session.get('query_focused_build', False):
        return None
    analysis = st_session.get('last_query_analysis')
    if analysis is None:
        return None

    # --- Seed whitelist from the LLM analysis ---
    whitelist = set(analysis.explicitly_mentioned)
    whitelist.update(analysis.inferred_concepts)
    whitelist.update(st_session.get('last_query_dynamic_concepts', set()))
    whitelist.update(st_session.get('last_query_bridge_concepts', {}).keys())

    pdef = LASER_RESEARCH_PROBLEMS.get(analysis.primary_problem)
    if pdef is not None:
        whitelist.update(pdef.key_concepts)
        whitelist.update(pdef.relevant_descriptors)
        whitelist.update(pdef.relevant_properties)
        whitelist.update(pdef.relevant_phenomena)
        for src, _rel, tgt in pdef.key_relationships:
            whitelist.update([src, tgt])

    # --- v6.5.1 FIX: Also pull from ALL secondary problems ---
    # Your query spans 4 pillars; the primary_problem only covers one.
    for secondary in getattr(analysis, 'secondary_problems', []) or []:
        spdef = LASER_RESEARCH_PROBLEMS.get(secondary)
        if spdef is not None:
            whitelist.update(spdef.key_concepts)
            whitelist.update(spdef.relevant_descriptors)
            whitelist.update(spdef.relevant_properties)
            whitelist.update(spdef.relevant_phenomena)
            for src, _rel, tgt in spdef.key_relationships:
                whitelist.update([src, tgt])

    ontology = st_session.get('ontology')
    if ontology is None:
        return whitelist

    whitelist = {c for c in whitelist if c in ontology.concepts}

    # --- v6.5.1 FIX: Transitive expansion via ontology graph ---
    # Walk neighbors of every seed concept up to max_depth hops.
    # This pulls in concepts the LLM didn't name but that are
    # structurally connected (e.g., "residual_stress" → "distortion",
    # "hot_cracking", "stress_relaxation").
    frontier = set(whitelist)
    for _ in range(max_depth):
        next_frontier = set()
        for c in frontier:
            for rel in ontology.relationships:
                if rel.source == c and rel.confidence >= 0.5:
                    next_frontier.add(rel.target)
                if rel.target == c and rel.confidence >= 0.5:
                    next_frontier.add(rel.source)
            node = ontology.concepts.get(c)
            if node:
                next_frontier.update(node.hypernyms)
                next_frontier.update(node.hyponyms)
                next_frontier.update(node.related_processes)
                next_frontier.update(node.related_properties)
                next_frontier.update(node.synonyms)
        frontier = {c for c in next_frontier if c in ontology.concepts}
        whitelist.update(frontier)

    # --- v6.5.1 FIX: Pillar-level expansion when concentration is low ---
    # If the query is plural (c < 0.5), pull ALL seed concepts from every
    # pillar that got non-trivial weight (> 5%).
    W = getattr(analysis, "category_weights", {})
    if W and getattr(analysis, "concentration", 1.0) < 0.5:
        for cat_key, weight in W.items():
            if weight >= 0.05:
                whitelist.update(CATEGORY_SEEDS.get(cat_key, []))

    # --- Final floor: if still < 8 concepts, pull every ontology concept
    # in the same pillar as the top-weighted category ---
    if len(whitelist) < 8 and W:
        k_star = max(W, key=W.get)
        whitelist.update(
            c for c in ontology.concepts
            if categorize_laser_concept(c) == k_star
        )

    return whitelist


def run_batch_analysis(
    df_filtered: pd.DataFrame,
    selected_text_cols: List[str],
    ontology: DomainOntology,
    run_mode: str = "all",
) -> None:
    overall_start = time.perf_counter()
    metrics = get_metrics_logger()
    metrics.reset()
    batch_size = int(st.session_state.get("batch_size", 1000))
    total_docs = len(df_filtered)
    if total_docs == 0:
        st.error("No documents to process.")
        return
    total_batches = math.ceil(total_docs / batch_size)
    metrics.set("mode", "batch")
    metrics.set("total_docs", total_docs)
    live_panel = st.empty()
    try:
        torch.set_num_threads(2)
    except Exception:
        pass

    data_hash = hashlib.md5(
        (
            f"{total_docs}|{'|'.join(selected_text_cols)}|"
            f"{df_filtered.index.min()}|{df_filtered.index.max()}"
        ).encode("utf-8")
    ).hexdigest()

    bs = st.session_state.get("batch_state")
    if bs is not None and (
        bs.get("data_hash") != data_hash
        or bs.get("batch_size") != batch_size
    ):
        st.info("Dataset or batch size changed — resetting batch state.")
        reset_batch_state(clear_analysis=False)
        bs = None
    if bs is None:
        bs = {
            "data_hash": data_hash,
            "batch_size": batch_size,
            "total_batches": total_batches,
            "next_batch": 0,
            "all_concepts": [],
            "all_metrics": [],
            "all_texts": {},
            "valid_doc_indices": set(),
            "docs_processed": 0,
            "concept_freq": defaultdict(int),
            "concept_abstract_map": defaultdict(list),
            "merged_graph": None,
            "extractor": None,
            "resolver": None,
            "builder": None,
            "done": False,
        }
        st.session_state.batch_state = bs

    if bs["done"]:
        st.success("✅ All batches already processed — see results below.")
        return

    config = get_adaptive_config(total_docs)
    config["MIN_CONCEPT_FREQ"] = st.session_state.get('min_freq', 5)

    whitelist = build_query_whitelist(st.session_state)
    is_query_focused = st.session_state.get('query_focused_build', False) and whitelist is not None and len(whitelist) > 0
    if is_query_focused:
        st.info(f"🎯 Query-focused batch mode: {len(whitelist)} concepts whitelisted. MIN_CONCEPT_FREQ lowered.")
        config["MIN_CONCEPT_FREQ"] = 1 if len(whitelist) <= 15 else 2
    config["MIN_CONCEPT_LENGTH_WORDS"] = st.session_state.get('min_words', 2)
    config["SIMILARITY_THRESHOLD"] = st.session_state.get('sim_threshold', 0.85)
    config["COOCCURRENCE_WEIGHT"] = st.session_state.get('cooc_weight', 0.7)
    config["SEMANTIC_WEIGHT"] = st.session_state.get('sem_weight', 0.2)
    config["INFERENCE_WEIGHT"] = st.session_state.get('inf_weight', 0.1)

    use_ontology = st.session_state.get('use_ontology', True)
    embed_model = load_embedding_model()

    if use_ontology and bs["extractor"] is None:
        with st.spinner("Initializing ontology resolver (one-time)..."):
            resolver = AdvancedConceptResolver(
                ontology, embed_model, cache_max=2000,
            )
            extractor = EnhancedConceptExtractor(
                ontology, resolver,
                store_contexts=False, store_documents=False,
            )
            builder = IncrementalGraphBuilder(ontology, extractor)
            bs["resolver"] = resolver
            bs["extractor"] = extractor
            bs["builder"] = builder
            st.session_state.resolver = resolver
            st.session_state.extractor = extractor
        gc.collect()

    pending = list(range(bs["next_batch"], total_batches))
    if run_mode == "next":
        pending = pending[:1]
    if not pending:
        st.success("✅ Nothing left to process.")
        return

    progress_bar = st.progress(0.0)
    status = st.status("📦 Batch processing running...", expanded=True)

    def _process_one_batch(batch_num: int) -> None:
        start = batch_num * batch_size
        end = min(start + batch_size, total_docs)
        batch_df = df_filtered.iloc[start:end]
        n_this = len(batch_df)
        min_freq = config.get("MIN_CONCEPT_FREQ", 2)
        with status:
            st.write(
                f"📦 Batch {batch_num + 1}/{total_batches} — "
                f"docs {start}–{end - 1} ({n_this} docs)"
            )
        batch_concepts: List[List[str]] = []
        batch_metrics: List[Dict] = []
        batch_doc_freq: Dict[str, int] = defaultdict(int)
        extractor = bs["extractor"]

        for local_i, (_, row) in enumerate(batch_df.iterrows()):
            text = " ".join([
                str(row[col]) for col in selected_text_cols
                if col in row and pd.notna(row[col])
            ])
            if use_ontology and extractor is not None:
                concepts = extractor.extract_from_text(text, start + local_i, allowed_concepts=whitelist)
            else:
                concepts = extract_laser_concepts_from_text(text)
            batch_concepts.append(concepts)
            batch_metrics.append(extract_doc_metrics(text))
            unique_concepts = set(concepts)
            for c in unique_concepts:
                batch_doc_freq[c] += 1
                bs["concept_freq"][c] += 1
                bs["concept_abstract_map"][c].append(start + local_i)
            has_valid = any(
                bs["concept_freq"].get(c, 0) >= min_freq
                for c in unique_concepts
            )
            if has_valid:
                bs["all_texts"][start + local_i] = (
                    text[:BATCH_TEXT_STORE_CAP]
                )
                bs["valid_doc_indices"].add(start + local_i)
            bs["docs_processed"] += 1
            del text
            if (local_i + 1) % 100 == 0 or (local_i + 1) == n_this:
                frac = (batch_num + (local_i + 1) / n_this) / total_batches
                progress_bar.progress(min(0.90 * frac, 0.90))
                with status:
                    st.write(f"  … {local_i + 1}/{n_this} docs extracted")

        bs["all_concepts"].extend(batch_concepts)
        bs["all_metrics"].extend(batch_metrics)

        min_freq = config.get("MIN_CONCEPT_FREQ", 2)
        top_n = config.get("TOP_N_CONCEPTS", 1000)
        batch_unique: Set[str] = set()
        for cs in batch_concepts:
            batch_unique.update(cs)
        batch_valid = [
            c for c in batch_unique
            if bs["concept_freq"].get(c, 0) >= min_freq
        ]
        batch_valid.sort(
            key=lambda c: bs["concept_freq"][c], reverse=True
        )
        batch_valid = batch_valid[:top_n]
        concept_to_id_batch = {c: i for i, c in enumerate(batch_valid)}

        if use_ontology and bs["builder"] is not None:
            batch_graph = bs["builder"].build_batch_graph(
                batch_concepts, batch_valid, concept_to_id_batch,
                batch_doc_freq, embed_model, config,
            )
        else:
            batch_graph = build_hybrid_graph(
                batch_concepts, batch_valid, concept_to_id_batch,
                embed_model, config, ontology,
            )

        if bs["merged_graph"] is None:
            bs["merged_graph"] = batch_graph
        else:
            bs["merged_graph"] = merge_graphs(bs["merged_graph"], batch_graph)
        recompute_edge_weights(bs["merged_graph"], config)
        bs["next_batch"] = batch_num + 1

        g = bs["merged_graph"]
        with status:
            st.write(
                f"✅ Batch {batch_num + 1} done — cumulative graph: "
                f"{g.number_of_nodes()} nodes, {g.number_of_edges()} edges "
                f"| peak RSS ≈ {get_memory_usage_mb():.0f} MB"
            )
        del batch_concepts, batch_metrics, batch_doc_freq
        del batch_graph, batch_df
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _finalize() -> None:
        merged = bs["merged_graph"]
        if merged is None or merged.number_of_nodes() == 0:
            st.error("No graph could be built from the processed batches.")
            return
        min_freq = config.get("MIN_CONCEPT_FREQ", 2)
        top_n = config.get("TOP_N_CONCEPTS", 1000)
        with status:
            st.write("🧩 Finalizing — selecting top concepts...")
        valid_concepts = [
            c for c, f in bs["concept_freq"].items() if f >= min_freq
        ]
        valid_concepts.sort(
            key=lambda c: len(bs["concept_abstract_map"].get(c, [])),
            reverse=True,
        )
        valid_concepts = valid_concepts[:top_n]
        if len(valid_concepts) < (1 if is_query_focused else 5):
            st.error(
                f"Too few concepts extracted ({len(valid_concepts)}). "
                f"Try lowering frequency thresholds or expanding the query."
            )
            return
        valid_set = set(valid_concepts)
        drop_nodes = [n for n in merged.nodes() if n not in valid_set]
        merged.remove_nodes_from(drop_nodes)
        del drop_nodes
        concept_to_id = {c: i for i, c in enumerate(valid_concepts)}
        id_to_concept = {i: c for i, c in enumerate(valid_concepts)}
        concept_abstract_map = {
            c: bs["concept_abstract_map"][c] for c in valid_concepts
        }
        progress_bar.progress(0.90)

        with status:
            st.write("🔢 Generating node embeddings...")
        try:
            with torch.no_grad():
                embeddings = embed_model.encode(
                    valid_concepts, show_progress_bar=False,
                    batch_size=32, convert_to_numpy=True,
                )
            node_features = torch.tensor(embeddings, dtype=torch.float32)
            del embeddings
        except Exception:
            node_features = torch.randn(len(valid_concepts), 384)
        gc.collect()

        with status:
            st.write("🧠 Training GraphSAGE (final, once)...")
        pos_pairs, neg_pairs = sample_edges_for_training(
            merged, valid_concepts, concept_to_id, config, memory_safe=True,
        )
        epochs = int(st.session_state.get("batch_gnn_epochs", 40))

        def _gnn_progress(epoch, loss):
            frac = 0.90 + (epoch / max(epochs, 1)) * 0.05
            progress_bar.progress(min(frac, 0.95))
            if epoch % 10 == 0:
                with status:
                    st.write(f"Epoch {epoch}/{epochs} | Loss: {loss:.4f}")

        gnn_model, final_emb, adj_indices, adj_values = train_gnn(
            node_features, merged, concept_to_id,
            pos_pairs, neg_pairs, _gnn_progress, epochs=epochs,
        )
        del pos_pairs, neg_pairs, adj_indices, adj_values
        gc.collect()

        with status:
            st.write("🎯 Scoring research directions...")
        concept_properties: Dict[str, float] = {}
        all_metrics = bs["all_metrics"]
        for concept in valid_concepts:
            values: List[float] = []
            for idx in concept_abstract_map.get(concept, []):
                if idx < len(all_metrics):
                    for metric_values in all_metrics[idx].values():
                        values.extend(metric_values)
            concept_properties[concept] = (
                float(np.median(values)) if values else 0.0
            )
        X_feat: List[List[float]] = []
        y_target: List[float] = []
        for u, v in merged.edges():
            pu = concept_properties.get(u, 0)
            pv = concept_properties.get(v, 0)
            w = merged[u][v].get('weight', 1)
            X_feat.append([pu, pv, w])
            y_target.append(
                max(pu, pv) * 1.08 if max(pu, pv) > 0 else 0
            )
        ridge = None
        if len(X_feat) > 5:
            ridge = Ridge(alpha=1.0).fit(
                np.array(X_feat), np.array(y_target)
            )
        top_scores = compute_research_direction_scores(
            gnn_model, node_features, final_emb, merged,
            valid_concepts, concept_properties, ridge, embed_model,
        )
        del X_feat, y_target, node_features
        gc.collect()

        with status:
            st.write("🧪 Distillation + advanced analytics...")
        distill_df = compute_concept_distillation(
            valid_concepts, concept_abstract_map, bs["all_texts"],
            max_docs_per_concept=30,
        )
        burst_df = None
        drift_df = None
        genealogy_df = None
        bridge_df = None
        motifs: Dict[str, Any] = {}
        try:
            burst_df = detect_keyword_bursts(
                df_filtered, valid_concepts,
                concept_abstract_map, selected_text_cols,
            )
            drift_df = detect_semantic_drift(
                df_filtered, valid_concepts,
                concept_abstract_map, selected_text_cols,
            )
            genealogy_df = build_concept_genealogy(
                merged, valid_concepts, concept_abstract_map,
            )
            bridge_df = detect_cross_domain_bridges(
                merged, valid_concepts, concept_abstract_map,
            )
            motifs = analyze_network_motifs(merged)
        except Exception as e:
            st.warning(f"Some analytics skipped: {e}")
        st.session_state.burst_df = burst_df
        st.session_state.drift_df = drift_df
        st.session_state.genealogy_df = genealogy_df
        st.session_state.bridge_df = bridge_df
        st.session_state.motifs = motifs
        gc.collect()

        analysis_data = {
            "valid_concepts": valid_concepts,
            "concept_to_id": concept_to_id,
            "id_to_concept": id_to_concept,
            "concept_abstract_map": concept_abstract_map,
            "nx_graph": merged,
            "concept_properties": concept_properties,
            "ridge": ridge,
            "top_scores": top_scores,
            "distill_df": distill_df,
            "gnn_model": gnn_model,
            "final_emb": final_emb,
            "embed_model": embed_model,
            "all_metrics": bs["all_metrics"],
            "all_texts": bs["all_texts"],
            "config": config,
            "df_filtered": df_filtered,
            "selected_text_cols": selected_text_cols,
            "batch_info": {
                "mode": "batch",
                "batch_size": batch_size,
                "total_batches": total_batches,
                "total_docs": total_docs,
            },
        }
        if use_ontology:
            analysis_data.update({
                "ontology": ontology,
                "resolver": bs["resolver"],
                "extractor": bs["extractor"],
                "graph_builder": bs["builder"],
                "reasoning_paths": (
                    bs["builder"].reasoning_paths if bs["builder"] else []
                ),
            })
        st.session_state.analysis_data = analysis_data
        st.session_state.edit_history = GraphEditHistory()
        st.session_state.edit_history.save_snapshot(
            merged, valid_concepts, concept_to_id,
            id_to_concept, concept_abstract_map,
        )
        bs["all_concepts"] = []
        bs["valid_doc_indices"] = set()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        bs["done"] = True

    try:
        for b in pending:
            _process_one_batch(b)
        if bs["next_batch"] >= total_batches:
            with status:
                st.write("🏁 All batches processed — finalizing...")
            _finalize()
            total_time = time.perf_counter() - overall_start
            progress_bar.progress(1.0)
            status.update(
                label=(
                    f"Batch analysis complete! ({total_time:.1f}s, "
                    f"peak RSS ≈ {get_memory_usage_mb():.0f} MB)"
                ),
                state="complete", expanded=False,
            )
            st.success(
                f"✅ All {total_batches} batches processed in "
                f"{total_time:.1f}s — peak memory ≈ "
                f"{get_memory_usage_mb():.0f} MB"
            )
        else:
            status.update(
                label=(
                    f"Batch {bs['next_batch']}/{total_batches} complete"
                ),
                state="complete", expanded=False,
            )
            st.info(
                f"📦 {total_batches - bs['next_batch']} batch(es) remaining "
                f"— click ▶️ Next batch or ⏩ All remaining in the sidebar."
            )
    except Exception as e:
        st.error(f"Batch pipeline error: {e}")
        with st.expander("Traceback"):
            st.code(traceback.format_exc())
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================================
# LLM QUERY PANEL (Sidebar) and Q&A TAB (Main)
# ============================================================================
class LaserProblem(Enum):
    BEAM_PROFILE_IMPACT = "beam_profile_impact"
    THERMOPHYSICAL_PROPERTIES = "thermophysical_properties"
    MELT_POOL_DYNAMICS = "melt_pool_dynamics"
    DEFECT_FORMATION = "defect_formation"
    GENERAL = "general"
    MULTI_PROBLEM = "multi_problem"

@dataclass
class LaserProblemDefinition:
    problem_id: LaserProblem
    title: str
    scientific_description: str
    root_cause: str
    key_concepts: List[str]
    key_relationships: List[Tuple[str, str, str]]
    solution_directions: List[str]
    relevant_descriptors: List[str]
    relevant_phenomena: List[str]
    relevant_properties: List[str]
    example_queries: List[str]
    visualization_focus: List[str]

    def get_ontology_concepts(self) -> Set[str]:
        concepts = set(self.key_concepts + self.relevant_descriptors +
                       self.relevant_phenomena + self.relevant_properties)
        for src, _, tgt in self.key_relationships:
            concepts.update([src, tgt])
        return concepts

LASER_RESEARCH_PROBLEMS: Dict[LaserProblem, LaserProblemDefinition] = {
    LaserProblem.BEAM_PROFILE_IMPACT: LaserProblemDefinition(
        problem_id=LaserProblem.BEAM_PROFILE_IMPACT,
        title="Impact of Laser Beam Profile on Melt Pool Geometry",
        scientific_description="How Gaussian, Flat-Top, Ring, and Bessel beam profiles and their irradiance distribution shape the melt pool depth, width, and thermal gradients in multicomponent alloys.",
        root_cause="Beam geometry sets the spatial energy deposition; peaky Gaussian profiles deepen melt pools while flat-top profiles widen them, altering Marangoni flow and defect risk.",
        key_concepts=["laser_beam_profile", "beam_profile_configuration", "melt_pool_geometry", "temperature_field", "marangoni_convection"],
        key_relationships=[("laser_beam_profile", "DETERMINES", "temperature_field"),
                           ("marangoni_convection", "INFLUENCES", "melt_pool_geometry")],
        solution_directions=["Select flat-top beams for uniform melt pools",
                             "Use ring beams to stabilize the keyhole and reduce porosity",
                             "Match irradiance to material absorptivity"],
        relevant_descriptors=["melt_pool", "absorptivity"],
        relevant_phenomena=["phase_transformation", "microstructure_evolution"],
        relevant_properties=["melt_pool_geometry", "temperature_field"],
        example_queries=["How does a Gaussian beam profile affect melt pool depth compared to a Flat-Top beam?",
                         "Which beam geometry minimizes spatter while preserving melt pool width?"],
        visualization_focus=["beam_profile_comparison", "melt_pool_map"]
    ),
    LaserProblem.THERMOPHYSICAL_PROPERTIES: LaserProblemDefinition(
        problem_id=LaserProblem.THERMOPHYSICAL_PROPERTIES,
        title="Thermophysical Properties and Phase-Field Coupling",
        scientific_description="How Gibbs free energy, thermal conductivity, absorptivity, and interfacial energy govern phase transformation and microstructure evolution under laser heating.",
        root_cause="Temperature-dependent thermophysical properties set the driving force and transport rates that determine phase stability and grain-growth kinetics.",
        key_concepts=["gibbs_free_energy", "interfacial_energy", "thermal_conductivity", "absorptivity", "phase_transformation", "phase_field_order_parameter"],
        key_relationships=[("gibbs_free_energy", "DRIVES", "microstructure_evolution"),
                           ("absorptivity", "MODIFIES", "temperature_field")],
        solution_directions=["Tune alloy composition for favorable Gibbs free energy landscapes",
                             "Account for temperature-dependent thermal conductivity",
                             "Maximize absorptivity at the operating wavelength"],
        relevant_descriptors=["alloy_composition", "temperature_field"],
        relevant_phenomena=["phase_transformation", "microstructure_evolution"],
        relevant_properties=["gibbs_free_energy", "interfacial_energy", "thermal_conductivity", "absorptivity"],
        example_queries=["How does Gibbs free energy drive microstructure evolution during laser processing?",
                         "What is the role of absorptivity in determining the temperature field?"],
        visualization_focus=["free_energy_landscape", "thermal_field"]
    ),
    LaserProblem.MELT_POOL_DYNAMICS: LaserProblemDefinition(
        problem_id=LaserProblem.MELT_POOL_DYNAMICS,
        title="Melt Pool Dynamics and Marangoni Convection",
        scientific_description="How Marangoni convection, heat and mass transfer, and alloy composition redistribute solute and shape the melt pool during laser irradiation.",
        root_cause="Surface-tension gradients drive Marangoni flow that redistributes heat and solute; flow strength and direction set melt pool geometry and segregation.",
        key_concepts=["marangoni_convection", "heat_mass_transfer", "melt_pool", "melt_pool_geometry", "alloy_composition"],
        key_relationships=[("marangoni_convection", "INFLUENCES", "melt_pool_geometry"),
                           ("powder_packing_density", "CONSTRAINS", "heat_mass_transfer")],
        solution_directions=["Moderate Marangoni flow to limit spatter",
                             "Optimize scan speed for stable melt tracks",
                             "Balance alloy composition for fluidity"],
        relevant_descriptors=["multicomponent_alloy", "high_entropy_alloy"],
        relevant_phenomena=["phase_transformation", "microstructure_evolution"],
        relevant_properties=["melt_pool_geometry", "temperature_field"],
        example_queries=["How does Marangoni convection affect melt pool geometry?",
                         "What melt pool conditions promote defect-free tracks?"],
        visualization_focus=["flow_field", "melt_pool_geometry"]
    ),
    LaserProblem.DEFECT_FORMATION: LaserProblemDefinition(
        problem_id=LaserProblem.DEFECT_FORMATION,
        title="Defect Formation: Spatter, Porosity, and IMC Growth",
        scientific_description="How spatter ejection, porosity evolution, residual stress, and intermetallic compound growth (e.g., Cu6Sn5, Ti3Au) degrade laser-processed microstructures.",
        root_cause="Rapid heating/cooling, recoil pressure, and interfacial reactions nucleate spatter, keyhole porosity, and brittle IMC layers that compromise integrity.",
        key_concepts=["spatter_formation", "porosity_formation", "residual_stress", "defect_suppression", "powder_bed", "powder_packing_density"],
        key_relationships=[("spatter_formation", "RESULTS_IN", "porosity_formation"),
                           ("residual_stress", "CAUSES", "defect_suppression")],
        solution_directions=["Use flat-top beams to reduce spatter",
                             "Optimize powder packing density to limit lack-of-fusion porosity",
                             "Control IMC thickness via scan speed"],
        relevant_descriptors=["melt_pool", "beam_profile_configuration"],
        relevant_phenomena=["spatter_formation", "porosity_formation", "microstructure_evolution"],
        relevant_properties=["residual_stress", "melt_pool_geometry"],
        example_queries=["How does spatter formation lead to porosity?",
                         "What reduces residual stress in laser-processed multicomponent alloys?"],
        visualization_focus=["defect_map", "imc_thickness"]
    ),
    LaserProblem.GENERAL: LaserProblemDefinition(
        problem_id=LaserProblem.GENERAL,
        title="General Laser-Microstructure Inquiry",
        scientific_description="General question about laser-microstructure interaction in multicomponent alloys.",
        root_cause="N/A",
        key_concepts=["microstructure_evolution", "phase_field_method"],
        key_relationships=[],
        solution_directions=[],
        relevant_descriptors=[],
        relevant_phenomena=[],
        relevant_properties=[],
        example_queries=["What factors govern melt pool depth and defect formation in laser-processed multicomponent alloys?"],
        visualization_focus=["general_overview"]
    ),
    LaserProblem.MULTI_PROBLEM: LaserProblemDefinition(
        problem_id=LaserProblem.MULTI_PROBLEM,
        title="Multi-Pillar Laser-Microstructure Inquiry",
        scientific_description="Inquiry spanning multiple pillars (beam geometry, thermophysical properties, melt pool dynamics, defect formation, computational models).",
        root_cause="N/A",
        key_concepts=[],
        key_relationships=[],
        solution_directions=[],
        relevant_descriptors=[],
        relevant_phenomena=[],
        relevant_properties=[],
        example_queries=[],
        visualization_focus=["multi_pillar_comparison"]
    ),
}

# ============================================================================
# QDWA: QUERY DISTILLATION & WEIGHTED ALLOCATION (5-PILLAR STRATEGY, v6.3)
# ----------------------------------------------------------------------------
# v6.3 adds a 5th pillar `numerical_models` so that queries about Configs. A–F
# are routed through the dedicated QDWA weight bucket. The 32 LatentMoE
# experts keep their original 4-category mapping; the 5th pillar acts purely
# at the QDWA weight level (it changes which existing experts get amplified).
# ============================================================================
# v6.4: Extended from 5 to 8 pillars. Original 5 preserved for backward
# compatibility with the v6.3 Physics tab, VLM two-pass pipeline, and the
# NUMERICAL_CONFIGS_PHYSICS dict.
FOUR_CATEGORIES = [
    "laser_beam_geometry",
    "phase_properties",
    "melt_pool_dynamics",
    "defect_formation",
    "computational_models",          # KEEP — load-bearing for Physics tab + VLM pipeline
    "materials_microstructure",      # v6.4 NEW
    "multicomponent_alloy_systems",  # v6.4 NEW
    "uncertainty_minimization",      # v6.4 NEW
]
CATEGORY_DISPLAY = {
    "laser_beam_geometry": "Laser Beam Geometry",
    "phase_properties": "Thermophysical Properties",
    "melt_pool_dynamics": "Melt Pool Dynamics",
    "defect_formation": "Defect Formation",
    "computational_models": "Configurations A–F",   # v6.6 display rename
    "materials_microstructure": "Microstructure",           # v6.4 NEW
    "multicomponent_alloy_systems": "Alloy Systems",        # v6.4 NEW
    "uncertainty_minimization": "Uncertainty",              # v6.4 NEW
}
CATEGORY_DISPLAY["configurations"] = "Configurations A–F"   # QDWA Title_Case key alias
_LABEL2KEY = {
    "Laser Beam Geometry": "laser_beam_geometry",
    "Thermophysical Properties": "phase_properties",
    "Melt Pool Dynamics": "melt_pool_dynamics",
    "Defect Formation": "defect_formation",
    "Configurations": "computational_models",
    "Microstructure": "materials_microstructure",           # v6.4 NEW
    "Alloy Systems": "multicomponent_alloy_systems",        # v6.4 NEW
    "Uncertainty": "uncertainty_minimization",              # v6.4 NEW
}

CATEGORY_SEEDS: Dict[str, List[str]] = {k: [] for k in FOUR_CATEGORIES}
for _c, (_parent, _) in _HIERARCHY_PARENTS.items():
    if _parent in _LABEL2KEY:
        CATEGORY_SEEDS[_LABEL2KEY[_parent]].append(_c)

PROBLEM_TO_CATEGORY = {
    LaserProblem.BEAM_PROFILE_IMPACT: "laser_beam_geometry",
    LaserProblem.THERMOPHYSICAL_PROPERTIES: "phase_properties",
    LaserProblem.MELT_POOL_DYNAMICS: "melt_pool_dynamics",
    LaserProblem.DEFECT_FORMATION: "defect_formation",
    LaserProblem.GENERAL: None,
    LaserProblem.MULTI_PROBLEM: None,
}

# Blocks b(i) for the 32 LatentMoE experts (order = LASER_EXPERT_LABELS).
# v6.3 NOTE: The 5th QDWA pillar `numerical_models` has no dedicated experts
# in this list — it influences routing purely through the QDWA weight vector
# `W[numerical_models]`, which boosts the priors of experts whose underlying
# concepts appear in the 6 configurations' physics (e.g. S/L Ratio expert #17,
# Horizontal Layering expert #18, Von Mises Stress expert #12, etc.).
EXPERT_CATEGORY = [
    "laser_beam_geometry",      # 0  Laser Beam Profiles
    "laser_beam_geometry",      # 1  Gaussian Beam
    "laser_beam_geometry",      # 2  Flat-Top Beam
    "laser_beam_geometry",      # 3  Ring Beam
    "laser_beam_geometry",      # 4  Bessel Beam
    "melt_pool_dynamics",       # 5  Melt Pool Dynamics
    "melt_pool_dynamics",       # 6  Marangoni Convection
    "phase_properties",         # 7  Thermal Distribution
    "phase_properties",         # 8  Phase Transformation
    "computational_models",     # 9  Phase Field Method
    "phase_properties",         # 10 Order Parameter Evolution
    "phase_properties",         # 11 Gibbs Free Energy
    "phase_properties",         # 12 Interfacial Energy
    "phase_properties",         # 13 Thermal Conductivity
    "phase_properties",         # 14 Absorptivity & Reflectivity
    "melt_pool_dynamics",       # 15 Multicomponent Alloys
    "melt_pool_dynamics",       # 16 High Entropy Alloys
    "melt_pool_dynamics",       # 17 Al-based Alloys
    "melt_pool_dynamics",       # 18 Sn-based Alloys
    "defect_formation",         # 19 Intermetallic Compounds
    "defect_formation",         # 20 Cu6Sn5 Growth
    "defect_formation",         # 21 Ti3Au Formation
    "defect_formation",         # 22 Powder Bed Characteristics
    "defect_formation",         # 23 Particle Size Distribution
    "computational_models",     # 24 Selective Laser Melting
    "computational_models",     # 25 Laser Powder Bed Fusion
    "defect_formation",         # 26 Spatter Formation
    "defect_formation",         # 27 Porosity Evolution
    "defect_formation",         # 28 Defect Evolution Rate
    "phase_properties",         # 29 Microstructure Evolution
    "computational_models",     # 30 Physics-Informed Digital Twins
    "computational_models",     # 31 Process-Structure-Property
]

@st.cache_resource(show_spinner=False)
def get_category_anchors() -> Tuple[List[str], np.ndarray]:          # Eq. (1)
    model = load_embedding_model()
    rows = []
    for k in FOUR_CATEGORIES:
        texts = [c.replace("_", " ") for c in CATEGORY_SEEDS[k]] or [CATEGORY_DISPLAY[k]]
        emb = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        mu = emb.mean(axis=0)
        rows.append(mu / (np.linalg.norm(mu) + 1e-9))
    return FOUR_CATEGORIES, np.stack(rows)

def soft_category_membership(term: str, beta: float = 8.0) -> Dict[str, float]:   # Eq. (2)
    try:
        keys, A = get_category_anchors()
        t = load_embedding_model().encode(
            term.replace("_", " "), show_progress_bar=False, convert_to_numpy=True
        )
        t = t / (np.linalg.norm(t) + 1e-9)
        z = beta * (A @ t)
        e = np.exp(z - z.max())
        return dict(zip(keys, e / e.sum()))
    except Exception:
        hard = categorize_laser_concept(term)
        # v6.3: distribute the residual mass evenly across the other N-1
        # categories (was hardcoded `0.1 / 3` for the 4-pillar case).
        residual = 0.1 / max(1, (len(FOUR_CATEGORIES) - 1))
        return {k: (0.9 if k == hard else residual) for k in FOUR_CATEGORIES}

def allocate_category_weights(
    raw: Dict[str, float], alpha: float = 0.25
) -> Dict[str, float]:                                              # Eq. (4)
    # v6.3: denominator is now `len(FOUR_CATEGORIES) * alpha` (was `4 * alpha`)
    # so the formula generalizes to the 5-pillar case.
    n_cats = len(FOUR_CATEGORIES)
    tot = n_cats * alpha + sum(raw.get(k, 0.0) for k in FOUR_CATEGORIES)
    return {k: (alpha + raw.get(k, 0.0)) / tot for k in FOUR_CATEGORIES}

def concentration_of(W: Dict[str, float]) -> float:                 # Eq. (5)
    H = -sum(w * math.log(w) for w in W.values() if w > 1e-12)
    # v6.3: normalize by log(N) where N is the number of active categories.
    return float(np.clip(1.0 - H / math.log(len(FOUR_CATEGORIES)), 0.0, 1.0))

def compute_query_category_weights(
    query: str,
    primary_problem: Optional[LaserProblem] = None,
) -> Tuple[Dict[str, float], float, int]:                           # Eqs. (3),(4),(5),(7)
    q = query.lower()
    raw = {k: 0.0 for k in FOUR_CATEGORIES}

    # 1. Keyword-based problem detection (GENERAL excluded -> fixes dilution)
    for p, kws in FallbackAnalyzer.PROBLEM_KEYWORDS.items():
        if p == LaserProblem.GENERAL:
            continue
        hits = sum(1 for kw in kws if kw in q)
        if hits:
            cat = PROBLEM_TO_CATEGORY.get(p)
            if cat:
                raw[cat] += hits

    # 2. Problem-definition mass injection
    if primary_problem is not None:
        pdef = LASER_RESEARCH_PROBLEMS.get(primary_problem)
        if pdef is not None:
            for concept in pdef.key_concepts:
                cat = categorize_laser_concept(concept)
                if cat in raw:
                    raw[cat] += 1.0
            for concept in (
                pdef.relevant_descriptors
                + pdef.relevant_phenomena
                + pdef.relevant_properties
            ):
                cat = categorize_laser_concept(concept)
                if cat in raw:
                    raw[cat] += 0.5

    # 3. Soft term evidence from extracted concepts
    for term in extract_laser_concepts_from_text(q):
        for k, m in soft_category_membership(term).items():
            raw[k] += m

    W = allocate_category_weights(raw)
    c = concentration_of(W)
    K = 2 + int(round(2 * c))                                      # K in {2,3,4}
    return W, c, K

def render_category_weight_gauge(
    W: Dict[str, float], c: float, container=None
) -> None:
    if container is None:
        container = st
    # v6.3.2 FIX: was `container.columns(4)` + `zip(cols, FOUR_CATEGORIES)`
    # which silently dropped the 5th category (numerical_models) because
    # zip truncates to the shorter iterable. Now creates exactly as many
    # columns as there are categories.
    n_cats = len(FOUR_CATEGORIES)
    cols = container.columns(n_cats)
    for col, k in zip(cols, FOUR_CATEGORIES):
        col.metric(CATEGORY_DISPLAY[k], f"{W.get(k, 0.25):.2f}")
    container.caption(
        f"Pillar concentration c={c:.2f} -> subgraph depth K={2 + int(round(2*c))}"
    )

# ============================================================================
# QDWA CHART CUSTOMIZATION HELPERS (Publication-Quality)
# ----------------------------------------------------------------------------
# v6.2 FIX: Panel returns a dict; never writes to a widget-backed session key.
# ============================================================================

def render_qdwa_customization_panel() -> Dict[str, Any]:
    """Comprehensive customization panel for QDWA visualizations.

    Returns a dict consumed directly by the caller. All widget keys are
    seeded by ``init_widget_defaults()`` at the top of ``main()``.
    """

    def _reset_qdwa_defaults() -> None:
        for k in (
            "qdwa_cmap",
            "qdwa_post_font_size",
            "qdwa_post_title_size",
            "qdwa_post_font_family",
            "qdwa_post_sankey_pad",
            "qdwa_post_sankey_thick",
            "qdwa_post_sankey_opacity",
            "qdwa_post_bar_text_pos",
            "qdwa_post_bar_text_size",
            "qdwa_sim_alpha",
            "qdwa_major_padding_pct",
        ):
            st.session_state[k] = _MT_WIDGET_DEFAULTS[k]

    with st.expander("🎨 QDWA Visualization Customization", expanded=False):
        st.markdown("**Colormap & Theme**")
        col1, col2 = st.columns(2)
        with col1:
            # Widget with key="qdwa_cmap" owns that session key.
            qdwa_cmap_selected = st.selectbox(
                "Colormap (QDWA)",
                options=list(SUPPORTED_COLORMAPS.keys()),
                key="qdwa_cmap",
            )
        with col2:
            st.checkbox("Reverse Colormap", key="qdwa_cmap_reverse")

        st.markdown("**Typography**")
        col3, col4, col5 = st.columns(3)
        with col3:
            st.slider("Font Size", 8, 54, key="qdwa_post_font_size")
        with col4:
            st.slider("Title Size", 12, 32, key="qdwa_post_title_size")
        with col5:
            st.selectbox(
                "Font Family",
                [
                    "Inter, Segoe UI, Roboto, sans-serif",
                    "Arial, Helvetica, sans-serif",
                    "Georgia, serif",
                    "Courier New, monospace",
                ],
                key="qdwa_post_font_family",
            )

        st.markdown("**Sankey Settings**")
        col6, col7, col8 = st.columns(3)
        with col6:
            st.slider("Node Padding", 5, 50, key="qdwa_post_sankey_pad")
        with col7:
            st.slider("Node Thickness", 10, 40, key="qdwa_post_sankey_thick")
        with col8:
            st.slider("Link Opacity", 0.1, 1.0, step=0.05,
                      key="qdwa_post_sankey_opacity")

        st.markdown("**Bar Chart Settings**")
        col9, col10 = st.columns(2)
        with col9:
            st.selectbox(
                "Text Position",
                ["outside", "inside", "auto", "none"],
                key="qdwa_post_bar_text_pos",
            )
        with col10:
            st.slider("Text Size", 6, 16, key="qdwa_post_bar_text_size")

        st.markdown("**Hybrid Similarity (v6.3.5)**")
        st.slider(
            "Categorical weight α (0=numeric only, 1=categorical only)",
            0.0, 1.0, 0.4, 0.05,
            key="qdwa_sim_alpha",
            help=(
                "Convex combination weight between numeric and categorical "
                "similarity blocks. α=0 reproduces the old numeric-only cosine; "
                "α=0.4 treats geometry as a modifier of physics (default); "
                "α=1 uses structural (categorical) similarity only."
            ),
        )

        # --- NEW: Sankey Query Label Override ---
        st.markdown("**Sankey Query Label (Publication Edit)**")
        st.text_input(
            "Override Query Text (leave blank to use actual query)",
            value="",
            key="qdwa_sankey_query_label",
            help="Shorten or edit the query text that appears as the source node in Sankey diagrams for publication.",
        )

        # --- NEW: Major-marker padding for the QDWA bar chart ---
        st.markdown("**Bar Chart Major-Marker Padding**")
        st.slider(
            "Major-marker padding (% of axis)",
            0, 20, 6,
            key="qdwa_major_padding_pct",
            help=(
                "Horizontal offset of the ⭐ MAJOR annotation from the bar end, "
                "expressed as a percentage of the x-axis range. 6% keeps the "
                "marker clear of both the bar label and the y-axis text; "
                "increase if the marker still clips on very long bars."
            ),
        )

        # --- Inline colormap preview (uses widget return value) ---
        preview_cmap = qdwa_cmap_selected
        colors = get_colormap_colors(preview_cmap.replace("_r", ""), 10)
        st.markdown(
            "<div style='display:flex; height:15px; border-radius:3px; "
            "overflow:hidden;'>"
            + "".join(f"<div style='flex:1; background:{c};'></div>" for c in colors)
            + "</div>",
            unsafe_allow_html=True,
        )

        st.button(
            "🔄 Reset to Defaults",
            key="qdwa_post_reset",
            on_click=_reset_qdwa_defaults,
        )

    return {
        "cmap": qdwa_cmap_selected,
        "font_size": st.session_state.get("qdwa_post_font_size", 11),
        "title_size": st.session_state.get("qdwa_post_title_size", 15),
        "font_family": st.session_state.get(
            "qdwa_post_font_family", "Inter, Segoe UI, Roboto, sans-serif"
        ),
        "sankey_node_pad": st.session_state.get("qdwa_post_sankey_pad", 20),
        "sankey_node_thickness": st.session_state.get("qdwa_post_sankey_thick", 25),
        "sankey_link_opacity": st.session_state.get("qdwa_post_sankey_opacity", 0.4),
        "bar_text_position": st.session_state.get("qdwa_post_bar_text_pos", "outside"),
        "bar_text_size": st.session_state.get("qdwa_post_bar_text_size", 10),
        "sim_alpha": st.session_state.get("qdwa_sim_alpha", 0.4),
        # --- NEW KEYS ---
        "sankey_query_label": st.session_state.get("qdwa_sankey_query_label", ""),
        "major_padding_pct": st.session_state.get("qdwa_major_padding_pct", 6),
    }

def apply_qdwa_pub_style(fig, is_axial=True, post_params=None):
    """Applies publication-quality styling to a Plotly figure.

    When ``post_params`` is provided (the dict returned by
    ``render_qdwa_customization_panel()``), the panel's font / title-size /
    font-size choices are honored.  When ``post_params`` is None the
    function falls back to the legacy session-state keys
    (``qdwa_font``, ``qdwa_title_size``, ``qdwa_tick_size``,
    ``qdwa_margin_*``, ``qdwa_tick_len``) for backward compatibility with
    any non-QDWA caller.

    v6.4.3 FIX: Previously this function unconditionally overwrote
    ``font.size`` and ``title.font.size`` with values from session-state
    keys that the QDWA customization panel never sets — so they always
    fell back to hardcoded defaults (font 12, title 18), wiping out the
    ``post_params`` values the chart function had just applied.  Now when
    ``post_params`` is passed, those values are used instead.

    Also migrates the deprecated ``title_font=`` shortcut to the modern
    ``title=dict(font=...)`` form.
    """
    if post_params is not None:
        font = post_params.get("font_family", "Inter, sans-serif")
        title_size = post_params.get("title_size", 15)
        tick_size = post_params.get("font_size", 13)
        # When post_params is provided, honor the chart function's own
        # margin settings (it set them chart-specifically); only override
        # font + title + bg colors here.
        fig.update_layout(
            font=dict(family=font, size=tick_size, color="#1e293b"),
            title=dict(font=dict(family=font, size=title_size, color="#0f172a")),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
    else:
        font = st.session_state.get("qdwa_font", "Inter, sans-serif")
        title_size = st.session_state.get("qdwa_title_size", 18)
        tick_size = st.session_state.get("qdwa_tick_size", 12)
        mt = st.session_state.get("qdwa_margin_t", 50)
        mb = st.session_state.get("qdwa_margin_b", 40)
        ml = st.session_state.get("qdwa_margin_l", 60)
        mr = st.session_state.get("qdwa_margin_r", 40)
        fig.update_layout(
            font=dict(family=font, size=tick_size, color="#1e293b"),
            title=dict(font=dict(family=font, size=title_size, color="#0f172a")),
            margin=dict(l=ml, r=mr, t=mt, b=mb),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
    tl = st.session_state.get("qdwa_tick_len", 5)
    if is_axial:
        fig.update_xaxes(tickfont=dict(size=tick_size, family=font, color="#475569"), ticklen=tl, showgrid=True, gridcolor="rgba(128,128,128,0.15)", zeroline=False)
        fig.update_yaxes(tickfont=dict(size=tick_size, family=font, color="#475569"), ticklen=tl, showgrid=True, gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    return fig

# ============================================================================
# QDWA CHART RENDERING FUNCTIONS
# ============================================================================

def render_qdwa_bar(df: pd.DataFrame, scale: List[str], post_params: Dict[str, Any] = None):
    """Horizontal bar chart; major category gets a glow border."""
    if post_params is None:
        post_params = {}
    sorted_df = df.sort_values("Weight", ascending=True)
    colors = []
    border_colors = []
    border_widths = []
    lw = st.session_state.get("qdwa_line_width", 1.5)
    for _, row in sorted_df.iterrows():
        colors.append(row["Color"])
        if row["Is Major"]:
            border_colors.append("#FFD700")
            border_widths.append(lw * 2)
        else:
            border_colors.append(row["Color"])
            border_widths.append(lw)
    fig = go.Figure(go.Bar(
        x=sorted_df["Weight"], y=sorted_df["Short Name"], orientation="h",
        marker_color=colors, marker_line_color=border_colors, marker_line_width=border_widths,
        text=sorted_df["Weight"].map("{:.1%}".format),
        textposition=post_params.get("bar_text_position", "outside"),
        textfont=dict(size=post_params.get("bar_text_size", 10)),
        hovertemplate="<b>%{y}</b><br>Weight: %{x:.4f}<extra></extra>",
    ))
    major_row = sorted_df[sorted_df["Is Major"]].iloc[0]
    # Compute a padding offset = ~6% of the axis range so the marker
    # never overlaps the bar end or the y-axis label.
    x_max = max(sorted_df["Weight"]) * 1.50   # matches xaxis_range below
    x_pad = x_max * (post_params.get("major_padding_pct", 6) / 100.0)
    fig.add_annotation(
        x=major_row["Weight"] + x_pad,          # ← push text BEYOND the bar end
        y=major_row["Short Name"],
        text="⭐ MAJOR",
        showarrow=False,                        # ← cleaner; arrow was redundant
        xanchor="left",                         # ← text grows to the right
        yanchor="middle",
        font=dict(size=post_params.get("font_size", 11) + 2,
                  color="#FFD700",
                  family=post_params.get("font_family", "Inter, sans-serif")),
        bgcolor="rgba(0,0,0,0)",                # transparent background
        bordercolor="#FFD700",
        borderwidth=1,
        borderpad=4,
    )
    fig.update_layout(
        title=dict(
            text="QDWA Category Weights (Major Highlighted ⭐)",
            font=dict(size=post_params.get("title_size", 15), family=post_params.get("font_family", "Inter, sans-serif"))
        ),
        xaxis_title="Weight", 
        xaxis_range=[0, max(sorted_df["Weight"]) * 1.50],  # was 1.35 → more room
        height=300, 
        showlegend=False,
        font=dict(family=post_params.get("font_family", "Inter, sans-serif"), size=post_params.get("font_size", 11))
    )
    st.plotly_chart(apply_qdwa_pub_style(fig, post_params=post_params), width="stretch")

def render_qdwa_donut(df: pd.DataFrame, scale: List[str], post_params: Dict[str, Any] = None):
    """Donut chart; major slice is 'exploded' outward."""
    if post_params is None:
        post_params = {}
    cats = list(df["Short Name"])
    weights = list(df["Weight"])
    colors = list(df["Color"])
    major_cat = df.loc[df["Is Major"], "Short Name"].iloc[0]
    pull = [0.12 if c == major_cat else 0 for c in cats]
    fig = go.Figure(go.Pie(
        labels=[f"{c}\n({w:.1%})" for c, w in zip(cats, weights)],
        values=weights,
        marker_colors=colors,
        hole=0.50,
        pull=pull,
        textfont=dict(size=post_params.get("font_size", 11), family=post_params.get("font_family", "Inter, sans-serif")),
        hovertemplate="<b>%{label}</b><br>Weight: %{value:.4f}<extra></extra>",
    ))
    fig.add_annotation(
        text=f"⭐ {major_cat}",
        x=0.5, y=0.5,
        font=dict(size=post_params.get("title_size", 15), color="#FFD700", family=post_params.get("font_family", "Inter, sans-serif")),
        showarrow=False,
    )
    fig.update_layout(
        title=dict(
            text="QDWA Weight Distribution (Donut)",
            font=dict(size=post_params.get("title_size", 15), family=post_params.get("font_family", "Inter, sans-serif"))
        ),
        height=400,
        margin=dict(l=20, r=20, t=50, b=20),
        showlegend=True,
        legend=dict(font=dict(size=post_params.get("font_size", 11), family=post_params.get("font_family", "Inter, sans-serif"))),
        font=dict(family=post_params.get("font_family", "Inter, sans-serif"), size=post_params.get("font_size", 11)),
    )
    st.plotly_chart(apply_qdwa_pub_style(fig, is_axial=False, post_params=post_params), width="stretch")

def render_qdwa_radar(df: pd.DataFrame, scale: List[str], post_params: Dict[str, Any] = None):
    """Spider chart — excellent for showing which category dominates."""
    if post_params is None:
        post_params = {}
    cats = list(df["Short Name"])
    weights = list(df["Weight"])
    colors = list(df["Color"])
    n = len(cats)
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    weights_closed = weights + [weights[0]]
    theta_closed = theta + [theta[0]]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=weights_closed,
        theta=theta_closed,
        fill="toself",
        fillcolor="rgba(99,102,241,0.25)",
        line=dict(color="#6366F1", width=2),
        name="Weight profile",
        hovertemplate="<b>%{theta}</b><br>Weight: %{r:.4f}<extra></extra>",
    ))
    for i in range(n):
        fig.add_trace(go.Scatterpolar(
            r=[weights[i]],
            theta=[np.degrees(theta[i])],
            mode="markers+text",
            marker=dict(size=14, color=colors[i], line=dict(width=2, color="white")),
            text=[f"{weights[i]:.1%}"],
            textposition="top center",
            textfont=dict(size=post_params.get("font_size", 11), color=colors[i], family=post_params.get("font_family", "Inter, sans-serif")),
            name=cats[i],
            showlegend=False,
            hoverinfo="skip",
        ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, max(weights) * 1.4],
                           tickfont=dict(size=post_params.get("font_size", 11), family=post_params.get("font_family", "Inter, sans-serif"))),
            angularaxis=dict(tickfont=dict(size=post_params.get("font_size", 11), family=post_params.get("font_family", "Inter, sans-serif"))),
        ),
        showlegend=False,
        title=dict(
            text="QDWA Weight Radar",
            font=dict(size=post_params.get("title_size", 15), family=post_params.get("font_family", "Inter, sans-serif"))
        ),
        height=420,
        margin=dict(l=60, r=60, t=50, b=40),
        font=dict(family=post_params.get("font_family", "Inter, sans-serif"), size=post_params.get("font_size", 11)),
    )
    st.plotly_chart(apply_qdwa_pub_style(fig, is_axial=False, post_params=post_params), width="stretch")

def render_qdwa_sankey(df: pd.DataFrame, query: str, scale: List[str], post_params: Dict[str, Any] = None):
    """Sankey diagram: Query → Categories."""
    if post_params is None:
        post_params = {}

    # Use override label if provided, else truncate query
    query_label = post_params.get("sankey_query_label", "") or query
    if len(query_label) > 40:
        query_label = query_label[:37] + "..."

    n_cats = len(df)
    labels = [f"Query:\n{query_label}"] + list(df["Short Name"])
    sources = [0] * n_cats
    targets = list(range(1, n_cats + 1))
    values = list(df["Weight"])
    colors = list(df["Color"])
    node_colors = ["#6366F1"] + colors

    link_colors = []
    for c in colors:
        if isinstance(c, str) and c.startswith('#') and len(c) == 7:
            r, g, b = int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)
            link_colors.append(f"rgba({r},{g},{b},{post_params.get('sankey_link_opacity', 0.5)})")
        else:
            link_colors.append(c)

    fig = go.Figure(data=[go.Sankey(
        arrangement="snap",
        node=dict(
            pad=post_params.get("sankey_node_pad", 20),
            thickness=post_params.get("sankey_node_thickness", 30),
            label=labels,
            color=node_colors,
            line=dict(color="#fff", width=1),
        ),
        link=dict(
            source=sources, target=targets,
            value=values, color=link_colors,
        ),
    )])

    fig.update_layout(
        title=dict(
            text="QDWA Weight Flow (Query → Categories)",
            font=dict(size=post_params.get("title_size", 15), family=post_params.get("font_family", "Inter, sans-serif"))
        ),
        height=350,
        margin=dict(l=10, r=10, t=40, b=10),
        font=dict(size=post_params.get("font_size", 13), family=post_params.get("font_family", "Inter, sans-serif")),
    )
    st.plotly_chart(apply_qdwa_pub_style(fig, is_axial=False, post_params=post_params), width="stretch")


def render_qdwa_sankey_twoway(query: str, df: pd.DataFrame, scale: List[str], post_params: Dict[str, Any] = None):
    """Two-Way Sankey: Query -> Extracted Terms -> Categories -> Final Weights"""
    if post_params is None:
        post_params = {}

    # Use override label if provided, else truncate query
    query_label = post_params.get("sankey_query_label", "") or query
    if len(query_label) > 35:
        query_label = query_label[:32] + "..."

    terms = extract_laser_concepts_from_text(query.lower())
    if not terms:
        terms = ["general_microstructure_growth"]
    term_memberships = {}
    for t in terms:
        term_memberships[t] = soft_category_membership(t)

    labels = [f"Query:\n{query_label}"]
    term_labels = [t.replace("_", " ").title() for t in terms]
    labels.extend(term_labels)
    cat_labels = list(df["Short Name"])
    labels.extend(cat_labels)
    labels.append("Final\nWeights")

    sources, targets, values, link_colors = [], [], [], []
    q_idx = 0
    for i, t in enumerate(terms):
        sources.append(q_idx)
        targets.append(1 + i)
        values.append(1.0 / len(terms))
        link_colors.append("rgba(99, 102, 241, 0.3)")

    for i, t in enumerate(terms):
        mems = term_memberships[t]
        for j, cat_key in enumerate(FOUR_CATEGORIES):
            val = mems.get(cat_key, 0)
            if val > 0.05:
                sources.append(1 + i)
                targets.append(1 + len(terms) + j)
                values.append(val)
                c = CATEGORY_COLORS.get(cat_key, "#64748b")
                if isinstance(c, str) and c.startswith('#') and len(c) == 7:
                    r, g, b = int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)
                    link_colors.append(f"rgba({r},{g},{b},{post_params.get('sankey_link_opacity', 0.4)})")
                else:
                    link_colors.append("rgba(100,100,100,0.4)")

    for j, (_, row) in enumerate(df.iterrows()):
        sources.append(1 + len(terms) + j)
        targets.append(1 + len(terms) + len(FOUR_CATEGORIES))
        values.append(row["Weight"])
        c = row["Color"]
        if isinstance(c, str) and c.startswith('#') and len(c) == 7:
            r, g, b = int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)
            link_colors.append(f"rgba({r},{g},{b},{post_params.get('sankey_link_opacity', 0.7)})")
        else:
            link_colors.append("rgba(100,100,100,0.7)")

    node_colors = ["#6366F1"] + ["#94A3B8"] * len(terms) + list(df["Color"]) + ["#10B981"]

    fig = go.Figure(data=[go.Sankey(
        arrangement="snap",
        node=dict(
            pad=post_params.get("sankey_node_pad", 20),
            thickness=post_params.get("sankey_node_thickness", 25),
            label=labels,
            color=node_colors,
            line=dict(color="#fff", width=1)
        ),
        link=dict(source=sources, target=targets, value=values, color=link_colors)
    )])

    fig.update_layout(
        title=dict(
            text="QDWA Two-Way Flow: Query → Terms → Categories → Weights",
            font=dict(size=post_params.get("title_size", 15), family=post_params.get("font_family", "Inter, sans-serif"))
        ),
        height=500,
        font=dict(
            size=post_params.get("font_size", 13),
            color="#1e293b",
            family=post_params.get("font_family", "Inter, sans-serif")
        )
    )
    st.plotly_chart(apply_qdwa_pub_style(fig, is_axial=False, post_params=post_params), width="stretch")

def render_qdwa_chord(df: pd.DataFrame, scale: List[str], post_params: Dict[str, Any] = None):
    """Chord-style diagram: radial bar (chord approximation) plus an interaction heatmap."""
    if post_params is None:
        post_params = {}
    cats = list(df["Short Name"])
    weights = list(df["Weight"])
    colors = list(df["Color"])
    n = len(cats)
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    width = 2 * np.pi / n * 0.75
    fig = go.Figure()
    for i in range(n):
        fig.add_trace(go.Barpolar(
            r=[weights[i]],
            theta=[np.degrees(theta[i])],
            width=[np.degrees(width)],
            marker_color=colors[i],
            marker_line_color="white",
            marker_line_width=2,
            name=cats[i],
            hoverinfo="text",
            text=f"{cats[i]}: {weights[i]:.1%}",
            textfont=dict(size=post_params.get("font_size", 11), family=post_params.get("font_family", "Inter, sans-serif")),
        ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=False, range=[0, max(weights) * 1.3]),
            angularaxis=dict(visible=False),
        ),
        showlegend=True,
        title=dict(
            text="QDWA Category Chord (Radial)",
            font=dict(size=post_params.get("title_size", 15), family=post_params.get("font_family", "Inter, sans-serif"))
        ),
        height=420,
        margin=dict(l=40, r=40, t=50, b=40),
        font=dict(family=post_params.get("font_family", "Inter, sans-serif"), size=post_params.get("font_size", 11)),
    )
    st.plotly_chart(apply_qdwa_pub_style(fig, is_axial=False, post_params=post_params), width="stretch")
    st.markdown("#### Category Interaction Heatmap")
    render_qdwa_heatmap(df, scale, post_params)

def render_qdwa_heatmap(df: pd.DataFrame, scale: List[str], post_params: Dict[str, Any] = None):
    """Heatmap showing final weights, raw cosine similarities, and keyword hit counts."""
    if post_params is None:
        post_params = {}
    cats = list(df["Short Name"])
    matrix = np.array([
        list(df["Weight"]),
        list(df["Raw Similarity"]),
        list(df["Keyword Hits"] / (df["Keyword Hits"].max() + 1)),
    ])
    fig = go.Figure(go.Heatmap(
        z=matrix,
        x=cats,
        y=["Final Weight", "Raw Cosine Sim", "Keyword Hits (norm)"],
        colorscale=scale,
        texttemplate="%{z:.3f}",
        textfont=dict(size=post_params.get("font_size", 11), color="white", family=post_params.get("font_family", "Inter, sans-serif")),
        hovertemplate=(
            "<b>%{y}</b> × <b>%{x}</b><br>Value: %{z:.4f}<extra></extra>"
        ),
        showscale=True,
        colorbar=dict(title=dict(text="Value", font=dict(size=post_params.get("font_size", 11), family=post_params.get("font_family", "Inter, sans-serif")))),
    ))
    major_idx = df.index[df["Is Major"]][0]
    fig.add_vrect(
        x0=major_idx - 0.45, x1=major_idx + 0.45,
        line_width=3, line_color="#FFD700",
        fillcolor="#FFD700", opacity=0.08,
    )
    fig.update_layout(
        title=dict(
            text="QDWA Weight Decomposition Heatmap (⭐ = major column)",
            font=dict(size=post_params.get("title_size", 15), family=post_params.get("font_family", "Inter, sans-serif"))
        ),
        height=260,
        margin=dict(l=140, r=40, t=50, b=30),
        xaxis_side="bottom",
        font=dict(family=post_params.get("font_family", "Inter, sans-serif"), size=post_params.get("font_size", 11)),
    )
    st.plotly_chart(apply_qdwa_pub_style(fig, post_params=post_params), width="stretch")

# ============================================================================
# QUERY ANALYSIS DATA STRUCTURES
# ============================================================================
@dataclass
class ConceptPriority:
    concept_name: str
    concept_type: str
    composite_score: float
    direct_score: float
    problem_affinity_score: float
    causal_path_score: float
    is_explicitly_mentioned: bool
    is_inferred: bool
    inference_reason: str = ""
    ppr_score: float = 0.0
    qc_pmi: float = 0.0
    semantic_resonance: float = 0.0
    cde: float = 0.0
    causal_proximity: float = 0.0

    def to_dict(self) -> Dict:
        return {**self.__dict__, "score": round(self.composite_score, 3)}

@dataclass
class QueryAnalysisResult:
    original_query: str
    normalized_query: str
    primary_problem: LaserProblem
    secondary_problems: List[LaserProblem]
    problem_confidences: Dict[str, float]
    explicitly_mentioned: List[str]
    inferred_concepts: List[str]
    all_relevant_concepts: List[str]
    concept_priorities: Dict[str, ConceptPriority] = field(default_factory=dict)
    query_type: str = "general"
    emphasis_direction: str = "cause"
    comparison_pairs: List[Tuple[str, str]] = field(default_factory=list)
    subgraph_depth: int = 2
    priority_threshold: float = 0.3
    focus_nodes: List[str] = field(default_factory=list)
    bridge_nodes: List[str] = field(default_factory=list)
    suggested_layout: str = "force"
    highlight_paths: List[List[str]] = field(default_factory=list)
    visualization_focus: List[str] = field(default_factory=list)
    reasoning_chain: List[str] = field(default_factory=list)
    confidence: float = 0.0
    category_weights: Dict[str, float] = field(default_factory=dict)
    concentration: float = 0.0

    def get_top_concepts(self, n: int = 10) -> List[ConceptPriority]:
        return sorted(self.concept_priorities.values(), key=lambda x: x.composite_score, reverse=True)[:n]

    def get_concepts_above_threshold(self, threshold: float = None) -> List[str]:
        thresh = threshold or self.priority_threshold
        return [name for name, cp in self.concept_priorities.items() if cp.composite_score >= thresh]

# ============================================================================
# LLM QUERY ANALYZERS (Fallback, OpenAI, Local)
# ============================================================================
class LLMQueryAnalyzer(ABC):
    @abstractmethod
    def analyze_query(self, query: str, ontology: Any) -> QueryAnalysisResult:
        pass
    @abstractmethod
    def is_available(self) -> bool:
        pass

class FallbackAnalyzer(LLMQueryAnalyzer):
    PROBLEM_KEYWORDS = {
        LaserProblem.BEAM_PROFILE_IMPACT: {"beam", "gaussian", "flat-top", "flat top", "ring", "bessel", "irradiance", "beam profile", "laser profile", "profile"},
        LaserProblem.THERMOPHYSICAL_PROPERTIES: {"gibbs free energy", "free energy", "thermal conductivity", "absorptivity", "reflectivity", "interfacial energy", "surface energy", "order parameter", "phase field"},
        LaserProblem.MELT_POOL_DYNAMICS: {"melt pool", "marangoni", "convection", "heat transfer", "mass transfer", "melt track", "molten", "fluid flow", "alloy"},
        LaserProblem.DEFECT_FORMATION: {"spatter", "porosity", "pore", "defect", "crack", "void", "residual stress", "imc", "intermetallic", "cu6sn5", "ti3au", "powder bed"},
        LaserProblem.GENERAL: {"microstructure", "laser", "additive manufacturing", "phase field", "multicomponent"},
    }
    def is_available(self) -> bool:
        return True

    def analyze_query(self, query: str, ontology: Any) -> QueryAnalysisResult:
        q = query.lower().strip()
        problem_scores = {p: sum(1 for kw in kws if kw in q) for p, kws in self.PROBLEM_KEYWORDS.items()}
        primary = max(problem_scores, key=problem_scores.get) if sum(problem_scores.values()) > 0 else LaserProblem.GENERAL
        secondary = [p for p, s in sorted(problem_scores.items(), key=lambda x: -x[1]) if s > 0 and p != primary][:2]

        W, c, K = compute_query_category_weights(query, primary_problem=primary)

        explicitly_mentioned = []
        for canonical, node in ontology.concepts.items():
            if canonical.replace("_", " ") in q or any(syn.replace("_", " ") in q for syn in node.synonyms):
                explicitly_mentioned.append(canonical)

        inferred = []
        if primary != LaserProblem.GENERAL:
            pdef = LASER_RESEARCH_PROBLEMS[primary]
            for concept in pdef.get_ontology_concepts():
                if concept not in explicitly_mentioned and concept in ontology.concepts:
                    inferred.append(concept)

        all_relevant = list(dict.fromkeys(explicitly_mentioned + inferred))
        priorities = {}
        pdef = LASER_RESEARCH_PROBLEMS.get(primary, LASER_RESEARCH_PROBLEMS[LaserProblem.GENERAL])
        problem_concept_set = pdef.get_ontology_concepts()

        for concept in all_relevant:
            is_explicit = concept in explicitly_mentioned
            priorities[concept] = ConceptPriority(
                concept_name=concept, concept_type=ontology.get_concept_type(concept).value,
                composite_score=(1.0 if is_explicit else 0.6) * 0.5 + (1.0 if concept in problem_concept_set else 0.4) * 0.5,
                direct_score=1.0 if is_explicit else 0.6, problem_affinity_score=1.0 if concept in problem_concept_set else 0.4,
                causal_path_score=0.5, is_explicitly_mentioned=is_explicit, is_inferred=not is_explicit,
                inference_reason="problem_affinity" if not is_explicit else "explicit_mention"
            )

        query_type = "general"
        if any(w in q for w in ["compare", "vs", "versus", "difference"]):
            query_type = "comparison"
        elif any(w in q for w in ["why", "cause", "reason", "lead to"]):
            query_type = "causal"
        elif any(w in q for w in ["how", "improve", "enhance", "optimize", "strategy"]):
            query_type = "solution"

        highlight_paths = [[src, tgt] for src, rel, tgt in pdef.key_relationships if src in ontology.concepts and tgt in ontology.concepts]
        total = max(sum(problem_scores.values()), 1)

        return QueryAnalysisResult(
            original_query=query, normalized_query=q, primary_problem=primary, secondary_problems=secondary,
            problem_confidences={p.value: s / total for p, s in problem_scores.items()},
            explicitly_mentioned=explicitly_mentioned, inferred_concepts=inferred, all_relevant_concepts=all_relevant,
            concept_priorities=priorities, query_type=query_type, emphasis_direction="cause" if query_type == "causal" else "neutral",
            subgraph_depth=K, priority_threshold=0.3, focus_nodes=explicitly_mentioned[:5], bridge_nodes=inferred[:3],
            suggested_layout="force" if query_type != "comparison" else "bisected", highlight_paths=highlight_paths,
            visualization_focus=pdef.visualization_focus, reasoning_chain=[f"Query normalized: '{q}'", f"Primary problem: {primary.value}"],
            confidence=min(sum(problem_scores.values()) / 3.0, 1.0),
            category_weights=W, concentration=c,
        )

class OpenAIQueryAnalyzer(LLMQueryAnalyzer):
    def __init__(self, api_key: str = None, model: str = "gpt-4o-mini"):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.model = model
        self._client = None
        self._pending_new_concepts = []
        self._pending_new_relationships = []

    def _get_client(self):
        if self._client is None and self.api_key and OpenAI is not None:
            self._client = OpenAI(api_key=self.api_key)
        return self._client

    def is_available(self) -> bool:
        return self._get_client() is not None

    def analyze_query(self, query: str, ontology: Any) -> QueryAnalysisResult:
        client = self._get_client()
        if client is None:
            return FallbackAnalyzer().analyze_query(query, ontology)

        concept_list = list(ontology.concepts.keys())[:50]
        system_prompt = """You are an expert in laser-microstructure interaction in multicomponent alloys (additive manufacturing, melt pool dynamics, and phase-field modeling). Analyze the user's query and return ONLY valid JSON with:
        1. "primary_problem": One of: beam_profile_impact, thermophysical_properties, melt_pool_dynamics, defect_formation, general, multi_problem
        2. "explicitly_mentioned": List of canonical concept names from the query (use snake_case)
        3. "inferred_concepts": List of additional relevant concepts the query implies
        4. "query_type": One of: causal, comparison, solution, definition, general
        5. "highlight_paths": List of [source, target] concept pairs to highlight
        6. "reasoning_chain": List of strings explaining analysis steps
        7. "new_concepts": List of objects with "name" (snake_case), "type" (material/property/phenomenon/process/method/parameter/microstructure), "definition", "synonyms" (list)
        8. "new_relationships": List of [source, relationship_type, target, confidence] for NEW relationships between EXISTING concepts."""
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": f"Analyze: '{query}'. Available concepts: {', '.join(concept_list)}"}],
                temperature=0.1,
                max_tokens=1500,
                response_format={"type": "json_object"}
            )
            parsed = json.loads(response.choices[0].message.content)
            self._pending_new_concepts = parsed.get("new_concepts", [])
            self._pending_new_relationships = parsed.get("new_relationships", [])
            problem_map = {p.value: p for p in LaserProblem}
            primary = problem_map.get(parsed.get("primary_problem", "general"), LaserProblem.GENERAL)
            W, c, K = compute_query_category_weights(query, primary_problem=primary)
            explicitly_mentioned = [c for c in parsed.get("explicitly_mentioned", []) if c in ontology.concepts]
            inferred = [c for c in parsed.get("inferred_concepts", []) if c in ontology.concepts and c not in explicitly_mentioned]
            priorities = {c: ConceptPriority(c, ontology.get_concept_type(c).value, 0.9 if c in explicitly_mentioned else 0.6, 1.0 if c in explicitly_mentioned else 0.5, 0.8, 0.5, c in explicitly_mentioned, c not in explicitly_mentioned, "llm_inferred") for c in list(dict.fromkeys(explicitly_mentioned + inferred))}
            return QueryAnalysisResult(
                original_query=query, normalized_query=query.lower().strip(), primary_problem=primary, secondary_problems=[],
                problem_confidences={}, explicitly_mentioned=explicitly_mentioned, inferred_concepts=inferred, all_relevant_concepts=list(dict.fromkeys(explicitly_mentioned + inferred)),
                concept_priorities=priorities, query_type=parsed.get("query_type", "general"), emphasis_direction="cause",
                subgraph_depth=K, priority_threshold=0.3, focus_nodes=explicitly_mentioned[:5], bridge_nodes=inferred[:3],
                suggested_layout="bisected" if parsed.get("query_type") == "comparison" else "force",
                highlight_paths=[[p[0], p[1]] for p in parsed.get("highlight_paths", []) if len(p) >= 2],
                visualization_focus=LASER_RESEARCH_PROBLEMS[primary].visualization_focus,
                reasoning_chain=parsed.get("reasoning_chain", ["LLM analysis completed"]), confidence=0.85,
                category_weights=W, concentration=c,
            )
        except Exception as e:
            st.warning(f"OpenAI analysis failed ({e}), falling back to rule-based.")
            return FallbackAnalyzer().analyze_query(query, ontology)

class LocalLLMQueryAnalyzer(LLMQueryAnalyzer):
    def __init__(self, model_name: str = "distilgpt2"):
        self.model_name = model_name
        self._pipeline = None
        self._loaded = False
        self._pending_new_concepts = []
        self._pending_new_relationships = []

    def _load_model(self):
        if self._loaded:
            return
        try:
            if pipeline is None:
                st.warning("transformers not installed; cannot use local LLM.")
                return

            st.info(f"⏳ Loading local model: `{self.model_name}`… (first run may take 1–2 min)")
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)

            # Pick a quantization strategy that fits the model size on a
            # single 24 GB GPU:
            #   * sub-1B / CPU           → fp32, no quantization
            #   * ≤14B dense             → 8-bit (≈7–10 GB VRAM)
            #   * ≥30B (Qwen3-30B-A3B / 32B) → 4-bit NF4 (≈18–22 GB VRAM)
            #     The 30B-A3B MoE keeps only ~3B params active per token, so
            #     even though it occupies 18 GB of VRAM the inference latency
            #     is closer to a 7B dense model.
            is_large_qwen3 = (
                "Qwen3-30B" in self.model_name
                or "Qwen3-32B" in self.model_name
            )

            load_kwargs: Dict[str, Any] = {}
            if torch.cuda.is_available():
                load_kwargs["torch_dtype"] = torch.float16
                load_kwargs["device_map"] = "auto"
                if is_large_qwen3:
                    # 4-bit NF4 — mandatory for ≥30B on a 24 GB card.
                    load_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.float16,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4",
                    )
                    st.caption("📐 Using 4-bit NF4 quantization (large ≥30B model).")
                else:
                    load_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_8bit=True
                    )
            else:
                load_kwargs["torch_dtype"] = torch.float32
                load_kwargs["device_map"] = None
                if is_large_qwen3:
                    st.warning(
                        f"⚠️ `{self.model_name}` is a ≥30B model and you are on "
                        "CPU. This will likely exhaust system RAM and is not "
                        "recommended. Switch to a CUDA device or pick a smaller "
                        "model from the sidebar."
                    )

            model = AutoModelForCausalLM.from_pretrained(self.model_name, **load_kwargs)

            self._pipeline = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=512,
                temperature=0.1,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
            self._loaded = True
            st.success(f"✅ Model `{self.model_name}` loaded!")

        except Exception as e:
            st.warning(f"⚠️ Failed to load local model `{self.model_name}`: {e}")
            self._loaded = False
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def is_available(self) -> bool:
        self._load_model()
        return self._loaded

    def analyze_query(self, query: str, ontology: Any) -> QueryAnalysisResult:
        if not self.is_available():
            return FallbackAnalyzer().analyze_query(query, ontology)
        prompt = f"[INST] You are an expert in laser-microstructure interaction in multicomponent alloys (additive manufacturing, melt pool dynamics, and phase-field modeling). Analyze: '{query}'. Return ONLY valid JSON with: primary_problem (one of beam_profile_impact, thermophysical_properties, melt_pool_dynamics, defect_formation, general, multi_problem), explicitly_mentioned (snake_case list), inferred_concepts (list), query_type, highlight_paths (list of [src, tgt]), reasoning_chain (list). [/INST]"
        try:
            result = self._pipeline(prompt)[0]["generated_text"]
            json_match = re.search(r'\{.*\}', result, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group())
                fake_openai = OpenAIQueryAnalyzer()
                fake_openai._pending_new_concepts = parsed.get("new_concepts", [])
                fake_openai._pending_new_relationships = parsed.get("new_relationships", [])
                return fake_openai.analyze_query(query, ontology)
        except Exception as e:
            st.warning(f"Local LLM parsing failed: {e}")
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return FallbackAnalyzer().analyze_query(query, ontology)

    def unload_model(self) -> None:
        if self._pipeline is not None:
            if hasattr(self._pipeline, 'tokenizer'):
                del self._pipeline.tokenizer
            if hasattr(self._pipeline, 'model'):
                del self._pipeline.model
            del self._pipeline
            self._pipeline = None
        self._loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================================
# v6.4 — OLLAMA BACKEND QUERY ANALYZER (text-only LLMs)
# ----------------------------------------------------------------------------
# Calls a local Ollama server (default: http://localhost:11434) for any text
# LLM already pulled via `ollama pull <tag>`.  No VRAM management needed —
# Ollama handles GPU/CPU offloading internally.  Falls back gracefully to
# `FallbackAnalyzer` if the server is down or the model is not pulled.
# ============================================================================
class OllamaQueryAnalyzer(LLMQueryAnalyzer):
    """LLM analyzer backed by a local Ollama server.
    Uses the `ollama` Python client to call models already pulled on the
    host machine.  No VRAM management needed — Ollama handles it.
    """
    def __init__(self, model_tag: str):
        self.model_tag = model_tag
        self._pending_new_concepts: List[Any] = []
        self._pending_new_relationships: List[Any] = []

    def is_available(self) -> bool:
        if not OLLAMA_AVAILABLE:
            return False
        return _ollama_has_model(self.model_tag)

    def analyze_query(self, query: str, ontology: Any) -> QueryAnalysisResult:
        if not self.is_available():
            st.warning(
                f"⚠️ Ollama model `{self.model_tag}` is not pulled locally. "
                f"Run: `ollama pull {self.model_tag}`"
            )
            return FallbackAnalyzer().analyze_query(query, ontology)

        prompt = (
            "You are an expert in laser-microstructure interaction in multicomponent alloys "
            "(additive manufacturing, melt pool dynamics, and phase-field modeling). "
            f"Analyze: '{query}'. Return ONLY valid JSON with:\n"
            "  primary_problem (one of beam_profile_impact, thermophysical_properties, "
            "melt_pool_dynamics, defect_formation, general, multi_problem),\n"
            "  explicitly_mentioned (snake_case list of canonical concepts),\n"
            "  inferred_concepts (list),\n"
            "  query_type (causal|comparison|solution|definition|general),\n"
            "  highlight_paths (list of [src, tgt]),\n"
            "  reasoning_chain (list of strings).\n"
        )
        try:
            client = ollama.Client(host=OLLAMA_BASE_URL)
            response = client.chat(
                model=self.model_tag,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.1, "num_predict": 1500},
                format="json",
            )
            content = _ollama_content(response)
            json_match = re.search(r"\{.*\}", content, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group())
                # Reuse OpenAI result-builder for consistency
                fake_openai = OpenAIQueryAnalyzer()
                fake_openai._pending_new_concepts = parsed.get("new_concepts", [])
                fake_openai._pending_new_relationships = parsed.get("new_relationships", [])
                return fake_openai.analyze_query(query, ontology)
            else:
                st.warning("Ollama response did not contain JSON; falling back.")
        except Exception as e:
            st.warning(f"Ollama call failed: {e}")
        return FallbackAnalyzer().analyze_query(query, ontology)

    def unload_model(self) -> None:
        # Ollama manages its own memory; ask it to unload this model.
        try:
            client = ollama.Client(host=OLLAMA_BASE_URL)
            client.generate(model=self.model_tag, keep_alive=0)
        except Exception:
            pass


class VLMQueryAnalyzer(LLMQueryAnalyzer):
    """
    Multimodal (Vision-Language) query analyzer.

    Supports the Qwen2.5-VL and Qwen3-VL series.  Default is
    ``Qwen/Qwen2.5-VL-7B-Instruct`` (≈6 GB at 4-bit); the larger
    ``Qwen/Qwen3-VL-30B-Instruct`` (≈19 GB) and
    ``Qwen/Qwen3-VL-32B-Instruct`` (≈20 GB) variants can be selected from the
    sidebar when the user has pulled them locally via ``ollama pull
    qwen3-vl:30b`` / ``qwen3-vl:32b``.

    The model is always loaded in 4-bit NF4 quantization so that even the
    32B variant fits comfortably within ~20 GB of VRAM, leaving ample headroom
    on a 24 GB card (e.g. RTX 3090 / 4090) for high-resolution image contexts
    and SFT/LoRA adapters.

    If the VLM cannot be loaded (missing dependencies, no GPU, OOM, ...) the
    analyzer transparently falls back to :class:`FallbackAnalyzer`.
    """

    def __init__(self, model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct"):
        self.model_name = model_name
        self.processor = None
        self.model = None
        self._loaded = False
        self._pending_new_concepts: List[Any] = []
        self._pending_new_relationships: List[Any] = []

    def _load_model(self) -> None:
        if self._loaded:
            return
        try:
            if AutoProcessor is None or AutoModelForVision2Seq is None:
                st.warning(
                    "transformers version too old for VLM. Please upgrade: "
                    "pip install --upgrade transformers accelerate pillow qwen-vl-utils"
                )
                return

            st.info(f"⏳ Loading VLM: `{self.model_name}`… (may take 1–2 min)")
            self.processor = AutoProcessor.from_pretrained(
                self.model_name, trust_remote_code=True
            )

            # 4-bit NF4 quantization is mandatory to leave VRAM for SFT/LoRA
            # adapters and high-resolution image contexts on a 48 GB card.
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )

            self.model = AutoModelForVision2Seq.from_pretrained(
                self.model_name,
                device_map="auto",
                quantization_config=quantization_config,
                torch_dtype=torch.float16,
                trust_remote_code=True,
            )
            self._loaded = True
            # Report actual VRAM headroom used so the user can confirm the
            # chosen model fit on their card.
            if "Qwen3-VL-32B" in self.model_name:
                vram_msg = "~20 GB VRAM at 4-bit NF4 (24 GB card recommended)"
            elif "Qwen3-VL-30B" in self.model_name:
                vram_msg = "~19 GB VRAM at 4-bit NF4"
            elif "7B" in self.model_name:
                vram_msg = "~6 GB VRAM at 4-bit NF4"
            else:
                vram_msg = "loaded successfully"
            st.success(f"✅ VLM `{self.model_name}` loaded! ({vram_msg})")
        except Exception as e:
            st.warning(f"⚠️ Failed to load VLM `{self.model_name}`: {e}")
            self._loaded = False
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def is_available(self) -> bool:
        self._load_model()
        return self._loaded

    def _build_result_from_parsed(
        self, parsed: Dict[str, Any], query: str, ontology: Any
    ) -> "QueryAnalysisResult":
        """Translate the VLM JSON response into a :class:`QueryAnalysisResult`.

        Reuses :class:`FallbackAnalyzer` for safe concept-id resolution and
        inference defaults, then overrides the fields the VLM was confident
        about.  We do NOT recursively call OpenAIQueryAnalyzer (which would
        re-issue a network/text LLM call and discard this parsed JSON).
        """
        base = FallbackAnalyzer().analyze_query(query, ontology)

        # Primary problem -------------------------------------------------
        raw_problem = (parsed.get("primary_problem") or "").strip().lower()
        problem_map = {
            "beam_profile_impact": LaserProblem.BEAM_PROFILE_IMPACT,
            "thermophysical_properties": LaserProblem.THERMOPHYSICAL_PROPERTIES,
            "melt_pool_dynamics": LaserProblem.MELT_POOL_DYNAMICS,
            "defect_formation": LaserProblem.DEFECT_FORMATION,
            "general": LaserProblem.GENERAL,
            "multi_problem": LaserProblem.MULTI_PROBLEM,
        }
        if raw_problem in problem_map:
            base.primary_problem = problem_map[raw_problem]

        # Concept lists ---------------------------------------------------
        explicitly_mentioned = parsed.get("explicitly_mentioned") or []
        inferred_concepts = parsed.get("inferred_concepts") or []
        if isinstance(explicitly_mentioned, list):
            base.explicitly_mentioned = [str(c) for c in explicitly_mentioned]
        if isinstance(inferred_concepts, list):
            base.inferred_concepts = [str(c) for c in inferred_concepts]

        # Query type ------------------------------------------------------
        qtype = parsed.get("query_type")
        if isinstance(qtype, str) and qtype.strip():
            base.query_type = qtype.strip()

        # Highlight paths -------------------------------------------------
        highlight_paths = parsed.get("highlight_paths") or []
        if isinstance(highlight_paths, list):
            cleaned: List[Tuple[str, str]] = []
            for item in highlight_paths:
                if (
                    isinstance(item, (list, tuple))
                    and len(item) == 2
                    and all(isinstance(x, str) for x in item)
                ):
                    cleaned.append((item[0], item[1]))
            if cleaned:
                base.highlight_paths = cleaned

        # Reasoning chain --------------------------------------------------
        reasoning_chain = parsed.get("reasoning_chain") or []
        if isinstance(reasoning_chain, list):
            base.reasoning_chain = [str(r) for r in reasoning_chain]

        # Stash any new concepts/relationships the VLM proposed, so the
        # DynamicOntologyExpander can pick them up via the same hooks the
        # OpenAI analyzer uses.
        self._pending_new_concepts = list(parsed.get("new_concepts", []) or [])
        self._pending_new_relationships = list(
            parsed.get("new_relationships", []) or []
        )

        return base

    def analyze_query(
        self,
        query: str,
        ontology: Any,
        image_input: Any = None,
        latex_text: str = "",
    ) -> "QueryAnalysisResult":
        if not self.is_available():
            return FallbackAnalyzer().analyze_query(query, ontology)

        # Construct multimodal prompt ------------------------------------
        system_prompt = (
            "You are an expert in laser-microstructure interaction in multicomponent alloys "
            "(phase-field modeling). Analyze the provided image (if any), "
            "LaTeX/text context, and user query. Return ONLY valid JSON with: "
            '"primary_problem" (beam_profile_impact, thermophysical_properties, '
            "melt_pool_dynamics, defect_formation, general, "
            "multi_problem), \"explicitly_mentioned\" (snake_case list), "
            "\"inferred_concepts\" (list), \"visual_observations\" (objects with name, figure, "
            "visual_evidence and confidence, derived from pixels only), \"visual_relationships\" "
            "(image-visible source/target/evidence/confidence objects), \"query_type\", \"highlight_paths\" "
            "(list of [src, tgt]), \"reasoning_chain\" (list of strings)."
        )

        user_content: List[Dict[str, Any]] = []
        if image_input is not None:
            user_content.append({"type": "image", "image": image_input})

        text_prompt = f"User Query: {query}\n"
        if latex_text.strip():
            # Truncate to avoid OOM on very long LaTeX attachments.
            text_prompt += (
                f"Additional LaTeX/Text Context:\n{latex_text[:2000]}\n"
            )
        text_prompt += "\nReturn ONLY valid JSON."
        user_content.append({"type": "text", "text": text_prompt})

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        try:
            # Apply chat template (tokenize=False keeps a single string).
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            # Process inputs (handles both text-only and text+image).
            if image_input is not None:
                inputs = self.processor(
                    text=[text],
                    images=[image_input],
                    padding=True,
                    return_tensors="pt",
                ).to(self.model.device)
            else:
                inputs = self.processor(
                    text=[text],
                    padding=True,
                    return_tensors="pt",
                ).to(self.model.device)

            with torch.no_grad():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=512,
                    temperature=0.1,
                    do_sample=True,
                )

            # Decode only the newly generated tokens.
            response = self.processor.decode(
                output[0][inputs.input_ids.shape[1]:],
                skip_special_tokens=True,
            )

            # Extract the JSON object from the response.
            json_match = re.search(r"\{.*\}", response, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group())
                return self._build_result_from_parsed(parsed, query, ontology)

        except Exception as e:
            st.warning(f"VLM parsing failed: {e}")
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return FallbackAnalyzer().analyze_query(query, ontology)

    def unload_model(self) -> None:
        if self.model is not None:
            del self.model
        if self.processor is not None:
            del self.processor
        self.model = None
        self.processor = None
        self._loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================================
# v6.3 — MULTI-IMAGE VLM ANALYZER
# ----------------------------------------------------------------------------
# Replaces the single-image path in `VLMQueryAnalyzer`.  Accepts up to 6
# figures with per-figure captions and 4000-char LaTeX context.  Falls back
# to `FallbackAnalyzer` if the VLM cannot be loaded.
# ============================================================================
class MultiImageVLMQueryAnalyzer(VLMQueryAnalyzer):
    """VLM analyzer supporting multiple images with per-figure captions.

    Inherits model loading + 4-bit NF4 quantization + result-building from
    :class:`VLMQueryAnalyzer`; only the prompt construction and the
    `processor(...)` call differ (lists of images instead of a single image).
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        max_images: int = 6,
    ):
        super().__init__(model_name=model_name)
        self.max_images = max_images

    def _run_schematic_pass0_hf_composite(
        self, image_inputs: List["Image.Image"], image_captions: List[str]
    ) -> List[Dict[str, Any]]:
        """Hugging Face equivalent of the unified 2–4-image composite pass."""
        labels = [
            (re.sub(r"^(?:figure|fig\.?)[\s._-]*\d+[a-z]?\s*[:._-]?\s*", "",
                    str(image_captions[i] if i < len(image_captions) else f"Image {i+1}").strip(), flags=re.I)
             or f"Image {i+1}")
            for i in range(len(image_inputs))
        ]
        figure_labels = [f"FIG {i+1}: {label}" for i, label in enumerate(labels)]
        min_confidence = float(np.clip(float(st.session_state.get("vlm_pass0_min_confidence", 0.35)), 0.0, 1.0))
        max_side = max(2048, int(st.session_state.get("vlm_pass0_max_side", 2048)))
        try:
            composite = stitch_images_for_pass0(image_inputs, labels)
            if composite is None:
                raise ValueError("No valid images were available to stitch.")
            st.session_state["last_pass0_composite"] = composite
            st.session_state["last_pass0_composite_labels"] = figure_labels
            st.session_state["last_pass0_composite_mode"] = True
            st.caption(f"🧩 Hugging Face unified Pass 0: {len(image_inputs)} figures in one labeled composite.")
            composite = _resize_pil_for_vlm(composite, max_side=max_side)
            prompt = (
                "Read this SINGLE composite image containing multiple independent scientific figures. "
                "The red headers label the regions: " + "; ".join(figure_labels) + ". "
                "Analyze every region independently. Every stage, panel, entity and relationship MUST "
                "include its exact full region label in the figure field. Never mix evidence across figures. "
                "Use figure='UNASSIGNED' if attribution is uncertain. Red headers are provenance metadata, "
                "not scientific evidence. Read visible scientific pixels only; transcribe labels, axes, "
                "symbols, units and numbers exactly. Return schema JSON only."
            )
            content = [{"type": "text", "text": prompt}, {"type": "image", "image": composite}]
            messages = [
                {"role": "system", "content": SCHEMATIC_READER_SYSTEM},
                {"role": "user", "content": content},
            ]
            formatted = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[formatted], images=[composite], padding=True, return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                output = self.model.generate(**inputs, max_new_tokens=4096, do_sample=False)
            raw_text = self.processor.decode(output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            del inputs, output
            parsed = extract_json_from_vlm(raw_text) or {}
            if not isinstance(parsed, dict):
                parsed = {}

            def region_index(value: Any) -> Optional[int]:
                txt = str(value or "").strip()
                if not txt or txt.upper() == "UNASSIGNED":
                    return None
                m = re.search(r"\b(?:FIG(?:URE)?)[ ._-]*(\d+)\b", txt, re.I)
                if m:
                    j = int(m.group(1)) - 1
                    return j if 0 <= j < len(figure_labels) else None
                low = txt.casefold()
                for j, full in enumerate(figure_labels):
                    if low == full.casefold() or full.casefold() in low or labels[j].casefold() == low:
                        return j
                return None

            keys = ("stages", "panels", "entities", "relationships")
            grouped = {i: {k: [] for k in keys} for i in range(len(image_inputs))}
            unassigned = 0
            for key in keys:
                for item in parsed.get(key, []) or []:
                    if not isinstance(item, dict):
                        continue
                    j = region_index(item.get("figure", ""))
                    if j is None:
                        unassigned += 1
                    else:
                        grouped[j][key].append(item)
            readings = []
            for i, label in enumerate(figure_labels):
                raw_for_figure = {
                    "figure_type": parsed.get("figure_type", "multi-figure composite"),
                    "image_summary": parsed.get("image_summary", ""),
                    "image_quality": parsed.get("image_quality", {}),
                    **grouped[i],
                }
                validated = validate_schematic_reading(raw_for_figure, label, min_confidence)
                validated.update({"figure_label": label, "image_index": i,
                                  "image_id": f"Uploaded image {i+1}", "reader_model": self.model_name,
                                  "image_hash": _image_fingerprint(image_inputs[i]), "composite_pass": True})
                readings.append(validated)
            assigned = sum(len(x["entities"]) + len(x["panels"]) for x in readings)
            if assigned == 0 and unassigned:
                st.warning("HF composite attribution was not reliable; using independent image reading.")
                st.session_state["last_pass0_composite_fallback"] = True
                return self._run_schematic_pass0_hf_sequential(image_inputs, image_captions)
            st.session_state["last_vlm_pass0_debug"] = [{
                "figure_label": "COMPOSITE — " + ", ".join(figure_labels),
                "reader_model": self.model_name, "composite": True,
                "panels": [x for r in readings for x in r.get("panels", [])],
                "entities": [x for r in readings for x in r.get("entities", [])],
                "relationships": [x for r in readings for x in r.get("relationships", [])],
                "unassigned_count": unassigned, "raw_response": str(raw_text)[:80000], "error": "",
            }]
            st.session_state["last_pass0_composite_fallback"] = False
            return readings
        except Exception as exc:
            st.warning(f"HF composite Pass 0 failed: {exc}; falling back to independent image reading.")
            st.session_state["last_pass0_composite_fallback"] = True
            return self._run_schematic_pass0_hf_sequential(image_inputs, image_captions)
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _run_schematic_pass0_hf_sequential(self, image_inputs: List["Image.Image"], image_captions: List[str]) -> List[Dict[str, Any]]:
        """Original HF sequential reader retained as provenance-safe fallback."""
        return self._run_schematic_pass0_hf_original(image_inputs, image_captions)

    def _run_schematic_pass0_hf(self, image_inputs: List["Image.Image"], image_captions: List[str]) -> List[Dict[str, Any]]:
        st.session_state["last_pass0_composite"] = None
        st.session_state["last_pass0_composite_labels"] = []
        st.session_state["last_pass0_composite_mode"] = False
        if 2 <= len(image_inputs) <= 4:
            return self._run_schematic_pass0_hf_composite(image_inputs, image_captions)
        return self._run_schematic_pass0_hf_original(image_inputs, image_captions)

    def _run_schematic_pass0_hf_original(self, image_inputs: List["Image.Image"], image_captions: List[str]) -> List[Dict[str, Any]]:
        readings: List[Dict[str, Any]] = []
        max_side = int(st.session_state.get("vlm_pass0_max_side", 2048))
        min_confidence = float(st.session_state.get("vlm_pass0_min_confidence", 0.35))
        use_tiles = bool(st.session_state.get("vlm_pass0_use_tiles", True))
        for idx, img in enumerate(image_inputs):
            figure_label = _figure_label_from_caption(image_captions[idx] if idx < len(image_captions) else "", idx)
            image_hash = _image_fingerprint(img)
            cache_key = f"hf_vlm_pass0_v70_{image_hash}_{self.model_name}_{max_side}_{int(use_tiles)}"
            cached = st.session_state.get(cache_key)
            if isinstance(cached, dict) and cached.get("entities") is not None:
                readings.append(cached)
                continue
            try:
                full = _resize_pil_for_vlm(img, max_side=max_side)
                tiles = [_resize_pil_for_vlm(tile, max_side=max_side) for tile in _make_overlapping_tiles(img)] if use_tiles else []
                pass_images = [full] + tiles
                def _infer(images_for_call: List["Image.Image"], retry: bool = False) -> Dict[str, Any]:
                    tile_note = "Full figure followed by overlapping 2×2 zoom tiles." if not retry else "Only overlapping zoomed quadrants from the same figure."
                    prompt = (
                        f"Read the visible pixels for {figure_label}. {tile_note} "
                        "Transcribe panel labels, all readable symbols/numbers/units, chart axes, and visible arrow links. "
                        "Use only the pixels. Do not use query/caption/manuscript context or outside knowledge. Return JSON only."
                    )
                    content = [{"type": "text", "text": prompt}]
                    for image in images_for_call:
                        content.append({"type": "image", "image": image})
                    messages = [
                        {"role": "system", "content": SCHEMATIC_READER_SYSTEM},
                        {"role": "user", "content": content},
                    ]
                    formatted = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    inputs = self.processor(text=[formatted], images=images_for_call, padding=True, return_tensors="pt").to(self.model.device)
                    with torch.no_grad():
                        output = self.model.generate(**inputs, max_new_tokens=2048, do_sample=False)
                    response = self.processor.decode(output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
                    del inputs, output
                    return extract_json_from_vlm(response) or {}
                raw = _infer(pass_images, retry=False)
                validated = validate_schematic_reading(raw, figure_label)
                if use_tiles and (not validated.get("image_quality", {}).get("readable", True) or len(validated.get("panels", [])) < 8):
                    retry = validate_schematic_reading(_infer(tiles, retry=True), figure_label)
                    for key in ("stages", "panels", "entities", "relationships"):
                        existing = validated.get(key, [])
                        seen = {json.dumps(x, sort_keys=True, ensure_ascii=False) for x in existing}
                        for item in retry.get(key, []) or []:
                            sig = json.dumps(item, sort_keys=True, ensure_ascii=False)
                            if sig not in seen:
                                existing.append(item)
                                seen.add(sig)
                        validated[key] = existing
                validated["reader_model"] = self.model_name
                validated["image_hash"] = image_hash
                st.session_state[cache_key] = validated
                readings.append(validated)
            except Exception as exc:
                st.warning(f"HF schematic-reading pass failed for {figure_label}: {exc}")
            finally:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        return readings

    def analyze_query(
        self,
        query: str,
        ontology: Any,
        image_inputs: Any = None,
        image_captions: Any = None,
        latex_text: str = "",
    ) -> "QueryAnalysisResult":
        if not self.is_available():
            return FallbackAnalyzer().analyze_query(query, ontology)

        # Normalize image_inputs to a list (cap at max_images) --------------
        if image_inputs is None:
            image_inputs = []
        if isinstance(image_inputs, Image.Image):
            image_inputs = [image_inputs]
        image_inputs = list(image_inputs)[: self.max_images]

        if image_captions is None:
            image_captions = [f"Figure {i+1}" for i in range(len(image_inputs))]
        image_captions = list(image_captions)[: len(image_inputs)]
        # Pad captions if the user gave fewer than images
        while len(image_captions) < len(image_inputs):
            image_captions.append(f"Figure {len(image_captions)+1}")

        # Dedicated visual-only schematic pass; no query/caption/text is sent.
        schematic_readings: List[Dict[str, Any]] = []
        if image_inputs:
            with st.spinner("🖼️ Pass 0/3: Reading figure panels and pixel-grounded evidence…"):
                schematic_readings = self._run_schematic_pass0_hf(image_inputs, image_captions)

        # Build the multimodal prompt --------------------------------------
        # v6.3.9: Same manifest + schema-first restructure as the Ollama
        # VLM analyzer.  The HF VLMs (Qwen2.5-VL, Qwen3-VL) don't support
        # server-side schema enforcement (no `format=<schema>` kwarg in the
        # `transformers` generate() API), but the prompt-side mitigation
        # alone is enough — moving `config_descriptions` to the front of the
        # schema description, including the manifest, and trimming the
        # LaTeX budget to 1500 chars substantially reduces the truncation
        # failure mode.
        figure_file_paths: List[str] = []
        for cap in image_captions:
            if ":" in cap:
                fname = cap.split(":", 1)[1].strip()
            else:
                fname = cap.strip()
            figure_file_paths.append(fname)

        base_physics = get_all_config_physics()
        manifest = build_figure_manifest(
            figure_file_paths, image_captions, base_physics
        )
        n_figs = len(image_inputs)

        config_signatures = build_config_signature_block(base_physics)
        evidence_cards = build_evidence_pool(latex_text)
        evidence_block = format_evidence_cards(evidence_cards)

        system_prompt = (
            "You are a careful evidence-attribution assistant for laser-material "
            "processing and microstructure research. You must analyse the supplied "
            "images AND supplied manuscript/plain text. Do not invent observations. "
            "In addition to configuration descriptions, populate visual_observations "
            "ONLY from visible pixels (not from query, caption or manuscript text): each "
            "item must include name, figure, visual_evidence and confidence 0-1. Populate "
            "visual_relationships only for relationships visibly connected by arrows, "
            "labels or an unambiguous diagram structure, with source, target, figure, "
            "evidence and confidence. If the image is only a conceptual loop, report its "
            "visible labels and arrows without treating them as measured results.\n\n"
            "TASK: For each Config. A–F, retrieve relevant evidence, decide whether "
            "it matches that configuration, and assign only supported fields. "
            "A configuration may receive evidence from a text evidence card, a "
            "visible figure, or both. Do not assign by upload order.\n\n"
            "MATCHING PRIORITY: (1) explicit Config./figure mapping in filename, "
            "caption or supplied text; (2) material system; (3) beam profile; "
            "(4) process state; (5) numerical/process details. Config signatures "
            "below are categorical matching aids only, not evidence that a value "
            "was observed. A material-only match that cannot distinguish two "
            "configs must remain ambiguous rather than be arbitrarily assigned.\n\n"
            "EVIDENCE RULES: Every assigned field must be supported by one evidence "
            "ID and a short exact source quote. Use E# for a supplied text card, or "
            "figure:N for a visible feature/label in Figure N. Never cite a card "
            "that does not support the field. For numerical values copy the exact "
            "number and unit from the source; convert nm to µm only when needed. "
            "Do not infer numeric values from schematic geometry. If evidence is "
            "weak, contradictory, generic, or cannot be attributed to one config, "
            "use not_found and confidence below 0.55.\n\n"
            "Do not use hardcoded baseline values, model descriptions, or hidden "
            "application defaults as evidence. Distinguish source-reported values "
            "from visual interpretations. A conceptual loop/schematic is not a "
            "configuration result unless it visibly labels a config and its data.\n\n"
            f"CONFIGURATION SIGNATURES (matching aid only):\n{config_signatures}\n\n"
            f"FIGURE MANIFEST (explicit mappings only; unknown means unknown):\n{manifest}\n\n"
            f"TEXT EVIDENCE CARDS:\n{evidence_block}\n\n"
            "Return one JSON object with config_descriptions. Include all six "
            "config keys. For each config include beam_profile, material_system, "
            "state, laser_power_w, scan_speed_mm_s, melt_pool_depth_um, "
            "imc_thickness_um, spatter_risk, porosity_risk, free_text, evidence_id, "
            "quote, confidence, rationale and field_evidence. For every populated "
            "field, field_evidence must contain its own evidence_id, quote and "
            "confidence. "
            "Use not_found for unsupported fields. If different fields come from "
            "different evidence cards, use the most specific single card for the "
            "primary assignment and explain limitations in rationale."
        )

        # ==================================================================
        # v6.3.10: Manuscript caption manifest (the definitive fix for
        # composite images — same logic as OllamaVLMQueryAnalyzer).
        # ==================================================================
        # When the uploaded images are composite panels (one image containing
        # Configs. A, B, C side-by-side), the filename-only manifest cannot
        # tell which visual region is which.  This block parses the user's
        # uploaded LaTeX file for `\\includegraphics{...} + \\caption{...}`
        # pairs and injects the matching manuscript caption into the prompt
        # *before* the image tokens, so the VLM reads "(i) Config. A
        # (S/L=4:1) ..." and then sees the corresponding composite image.
        # The HF VLM can then deterministically emit "Config. A": "Panel (i)
        # shows..." in its JSON output.
        # v6.3.11: Merge LaTeX captions with plain-text "Figure N = Config. X"
        # mappings (same logic as OllamaVLMQueryAnalyzer).  Users who don't
        # have the LaTeX source can upload a plain-text mapping file instead.
        latex_mapping = extract_figure_captions_from_latex(latex_text)
        text_mapping = extract_figure_captions_from_text(latex_text)
        caption_mapping = merge_caption_sources(
            latex_mapping, text_mapping, figure_file_paths
        )
        caption_manifest_block = build_caption_manifest_block(
            figure_file_paths, caption_mapping
        ) if figure_file_paths else ""

        user_content: List[Dict[str, Any]] = []
        # v6.3.10: Inject the manuscript caption manifest FIRST, before any
        # image tokens, so the VLM has the ground-truth panel-to-model
        # mapping in context while it processes the images.
        if caption_manifest_block:
            user_content.append({"type": "text", "text": caption_manifest_block})

        # Interleave images with their captions so the VLM can ground each
        # caption to the corresponding visual region.
        for img, cap in zip(image_inputs, image_captions):
            user_content.append({"type": "image", "image": img})
            user_content.append({"type": "text", "text": f"[{cap}]"})

        text_prompt = (
            f"User query/context: {query}\n"
            "Read every supplied image and use the evidence cards in the system "
            "instructions. Assign only when there is a defensible match. Return "
            "ONLY one JSON object; do not add prose outside JSON."
        )
        user_content.append({"type": "text", "text": text_prompt})

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        try:
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            if image_inputs:
                inputs = self.processor(
                    text=[text],
                    images=image_inputs,           # ← LIST of images
                    padding=True,
                    return_tensors="pt",
                ).to(self.model.device)
            else:
                inputs = self.processor(
                    text=[text],
                    padding=True,
                    return_tensors="pt",
                ).to(self.model.device)

            with torch.no_grad():
                output = self.model.generate(
                    **inputs,
                    # v6.3.9: bumped from 2048 → 4096 (matches Ollama VLM).
                    # `config_descriptions` for 6 configurations × 7 fields each
                    # alone can exceed 1500 tokens; 4096 leaves comfortable
                    # headroom for the other JSON blocks.
                    max_new_tokens=4096,
                    temperature=0.1,
                    do_sample=True,
                )

            response = self.processor.decode(
                output[0][inputs.input_ids.shape[1]:],
                skip_special_tokens=True,
            )

            # v6.3.9: Defensive JSON parsing (markdown fences, trailing
            # commas, json_repair fallback).
            parsed = extract_json_from_vlm(response)
            if parsed:
                parsed["config_descriptions"] = validate_vlm_provenance(
                    parsed.get("config_descriptions") or {}, evidence_cards, len(image_inputs)
                )
                parsed = merge_schematic_into_parsed(schematic_readings, parsed, ontology)
                result = self._build_result_from_parsed(parsed, query, ontology)
                setattr(result, "visual_observations", parsed.get("visual_observations", []) or [])
                setattr(result, "visual_relationships", parsed.get("visual_relationships", []) or [])
                setattr(result, "schematic_reading", schematic_readings)
                # Attach config_descriptions for downstream dashboards.
                model_desc = parsed.get("config_descriptions") or {}
                if isinstance(model_desc, dict):
                    # Stash on the result object via a dynamic attribute.
                    setattr(result, "config_descriptions", model_desc)
                else:
                    setattr(result, "config_descriptions", {})
                return result

            # v6.3.9: JSON parsing failed entirely — try prose recovery.
            st.warning(
                "Multi-image VLM response did not contain parseable JSON; "
                "attempting prose recovery for config_descriptions."
            )
            recovered = recover_config_descriptions_from_prose(response)
            if recovered or schematic_readings:
                fallback_parsed = merge_schematic_into_parsed(schematic_readings, {}, ontology)
                result = self._build_result_from_parsed(fallback_parsed, query, ontology)
                setattr(result, "config_descriptions", recovered or {})
                setattr(result, "visual_observations", fallback_parsed.get("visual_observations", []))
                setattr(result, "visual_relationships", fallback_parsed.get("visual_relationships", []))
                setattr(result, "schematic_reading", schematic_readings)
                return result

        except Exception as e:
            st.warning(f"Multi-image VLM parsing failed: {e}")
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if schematic_readings:
            fallback_parsed = merge_schematic_into_parsed(schematic_readings, {}, ontology)
            result = self._build_result_from_parsed(fallback_parsed, query, ontology)
            setattr(result, "visual_observations", fallback_parsed.get("visual_observations", []))
            setattr(result, "visual_relationships", fallback_parsed.get("visual_relationships", []))
            setattr(result, "schematic_reading", schematic_readings)
            return result
        return FallbackAnalyzer().analyze_query(query, ontology)


# ============================================================================
# v6.3.7 — VLM-ENRICHED PHYSICS PIPELINE
# ----------------------------------------------------------------------------
# Bridges the gap between the sidebar VLM analysis and the Computational Models
# Physics tab.  The VLM (MultiImageVLMQueryAnalyzer or OllamaVLMQueryAnalyzer)
# extracts `config_descriptions` from uploaded figures, but until now those
# observations were stored only on the QueryAnalysisResult and never merged
# into the physics dict that drives the similarity matrices and tables.
#
# These two helpers parse the VLM's free-text descriptions into structured
# physics fields and merge them with the hardcoded NUMERICAL_CONFIGS_PHYSICS,
# so a 7B vs 30B VLM will produce measurably different similarity scores.
# ============================================================================
def _parse_vlm_config_descriptions(
    config_descriptions: Dict[str, Any]
) -> Dict[str, Dict[str, Any]]:
    """Normalise structured VLM JSON and free-text descriptions.

    Only explicit observations are populated. Missing or uncertain fields stay
    None; they are never copied from the hardcoded physics database.
    """
    parsed: Dict[str, Dict[str, Any]] = {}

    aliases = {
        "beam_profile": "vlm_beam_profile",
        "material_system": "vlm_material_system",
        "state": "vlm_state",
        "laser_power_w": "vlm_laser_power_w",
        "scan_speed_mm_s": "vlm_scan_speed_mm_s",
        "melt_pool_depth_um": "vlm_melt_pool_depth_um",
        "imc_thickness_um": "vlm_imc_thickness_um",
        "spatter_risk": "vlm_spatter_risk",
        "porosity_risk": "vlm_porosity_risk",
    }
    missing_tokens = {"", "none", "null", "not_found", "not visible",
                      "not_visible", "unknown", "n/a", "na", "not applicable"}

    def clean_text(value: Any) -> Optional[str]:
        if value is None:
            return None
        value = str(value).strip()
        return None if value.lower() in missing_tokens else value

    def canonical_category(value: Any, kind: str) -> Optional[str]:
        value = clean_text(value)
        if value is None:
            return None
        low = value.lower().replace("_", " ").strip()
        if kind == "beam":
            if "flat" in low and "top" in low:
                return "Flat-Top"
            if "gaussian" in low:
                return "Gaussian"
            if "ring" in low:
                return "Ring"
            if "bessel" in low:
                return "Bessel"
        elif kind == "material":
            compact = re.sub(r"[\s_]", "", low).replace("–", "-")
            if "al-si-mg" in compact or "alsimg" in compact:
                return "Al-Si-Mg"
            if "sn-ag-cu" in compact or "snagcu" in compact:
                return "Sn-Ag-Cu"
            if "high entropy" in low or low == "hea":
                return "High Entropy Alloy"
        elif kind == "state":
            if "powder" in low:
                return "Powder"
            if "solid" in low or "substrate" in low:
                return "Solid"
        elif kind == "risk":
            for level in ("high", "medium", "low"):
                if level in low:
                    return level.title()
        return value

    def numeric_um(value: Any) -> Optional[float]:
        if value is None:
            return None
        if isinstance(value, (int, float, np.number)):
            number = float(value)
            return number if np.isfinite(number) and number >= 0 else None
        raw = str(value).strip().lower().replace(",", ".")
        if raw in missing_tokens:
            return None
        match = re.search(
            r"(-?\d+(?:\.\d+)?)\s*(nm|nanomet(?:er|re)s?|um|µm|μm|"
            r"micromet(?:er|re)s?)?",
            raw,
        )
        if not match:
            return None
        number = float(match.group(1))
        unit = (match.group(2) or "um").lower()
        if number < 0:
            return None
        if unit.startswith("nm") or unit.startswith("nanomet"):
            number /= 1000.0
        return number if np.isfinite(number) else None

    for model_name, raw_desc in (config_descriptions or {}).items():
        if not model_name:
            continue

        obs: Dict[str, Any] = {
            "vlm_description": "",
            "vlm_beam_profile": None,
            "vlm_material_system": None,
            "vlm_state": None,
            "vlm_laser_power_w": None,
            "vlm_scan_speed_mm_s": None,
            "vlm_melt_pool_depth_um": None,
            "vlm_imc_thickness_um": None,
            "vlm_spatter_risk": None,
            "vlm_porosity_risk": None,
            "vlm_evidence_id": None,
            "vlm_evidence_quote": None,
            "vlm_confidence": None,
            "vlm_rationale": None,
            "vlm_field_evidence": {},
        }

        # Structured schema response: {beam_profile: "...", ...}
        if isinstance(raw_desc, dict):
            free_text = clean_text(raw_desc.get("free_text") or
                                   raw_desc.get("description"))
            obs["vlm_description"] = free_text or ""
            obs["vlm_evidence_id"] = clean_text(raw_desc.get("evidence_id"))
            obs["vlm_evidence_quote"] = clean_text(raw_desc.get("quote"))
            obs["vlm_rationale"] = clean_text(raw_desc.get("rationale"))
            field_evidence = raw_desc.get("field_evidence")
            if isinstance(field_evidence, dict):
                obs["vlm_field_evidence"] = field_evidence
            try:
                conf = float(raw_desc.get("confidence", 0.0) or 0.0)
                obs["vlm_confidence"] = conf if np.isfinite(conf) else 0.0
            except (TypeError, ValueError):
                obs["vlm_confidence"] = 0.0
            for key, target in aliases.items():
                value = raw_desc.get(key)
                if value is None:
                    # Also accept already-prefixed keys from overrides.
                    value = raw_desc.get(target)
                if key in ("laser_power_w", "scan_speed_mm_s",
                           "melt_pool_depth_um", "imc_thickness_um"):
                    obs[target] = numeric_um(value)
                elif key == "beam_profile":
                    obs[target] = canonical_category(value, "beam")
                elif key == "material_system":
                    obs[target] = canonical_category(value, "material")
                elif key == "state":
                    obs[target] = canonical_category(value, "state")
                else:
                    obs[target] = canonical_category(value, "risk")

            # Free text can fill only fields omitted by the structured object.
            text_desc = free_text or " ".join(
                f"{k}: {v}" for k, v in raw_desc.items()
                if v is not None and k != "free_text"
            )
        elif isinstance(raw_desc, str):
            text_desc = raw_desc.strip()
            obs["vlm_description"] = text_desc
        else:
            continue

        low = text_desc.lower()

        if obs["vlm_beam_profile"] is None:
            obs["vlm_beam_profile"] = canonical_category(
                next((x for x in ("Gaussian", "Flat-Top", "Ring", "Bessel")
                      if x.lower() in low), None), "beam")
        if obs["vlm_material_system"] is None:
            mat = None
            if re.search(r"al[\s\-–]?si[\s\-–]?mg", low):
                mat = "Al-Si-Mg"
            elif re.search(r"sn[\s\-–]?ag[\s\-–]?cu", low):
                mat = "Sn-Ag-Cu"
            elif "high entropy" in low or re.search(r"\bhea\b", low):
                mat = "High Entropy Alloy"
            obs["vlm_material_system"] = mat
        if obs["vlm_state"] is None:
            if "powder" in low:
                obs["vlm_state"] = "Powder"
            elif "solid" in low or "substrate" in low:
                obs["vlm_state"] = "Solid"

        # Explicit numeric labels only; do not mistake laser power or scan speed
        # for melt-pool depth.
        if obs["vlm_melt_pool_depth_um"] is None:
            m = re.search(
                r"(?:melt[\s-]*pool[\s-]*)?depth\s*[:=~]?\s*"
                r"(\d+(?:\.\d+)?)\s*(nm|µm|μm|um|nanometers?|micrometers?)",
                low,
            )
            if m:
                obs["vlm_melt_pool_depth_um"] = numeric_um(
                    m.group(1) + m.group(2)
                )
        if obs["vlm_imc_thickness_um"] is None:
            m = re.search(
                r"(?:imc|intermetallic)(?:\s+layer)?\s+thickness\s*[:=~]?\s*"
                r"(\d+(?:\.\d+)?)\s*(nm|µm|μm|um|nanometers?|micrometers?)",
                low,
            )
            if m:
                obs["vlm_imc_thickness_um"] = numeric_um(
                    m.group(1) + m.group(2)
                )

        # Risk labels require an explicit association with the relevant defect.
        for defect, target in (("spatter", "vlm_spatter_risk"),
                               ("porosity", "vlm_porosity_risk")):
            if obs[target] is None:
                m = re.search(
                    rf"{defect}(?:\s+(?:formation|risk|level))?"
                    rf"\s*[:=]\s*(low|medium|high)\b",
                    low,
                )
                if not m:
                    m = re.search(
                        rf"\b(low|medium|high)\s+{defect}\s+risk\b", low
                    )
                if m:
                    obs[target] = m.group(1).title()

        # Provenance gate: each populated field must have its own evidence
        # reference where possible. Legacy top-level provenance is accepted as
        # a fallback only when a single source quote supports the config record.
        field_evidence = obs.get("vlm_field_evidence") or {}
        field_to_target = {key: target for key, target in aliases.items()}
        per_field_mode = isinstance(field_evidence, dict) and bool(field_evidence)
        valid_field_count = 0
        if per_field_mode:
            for field_name, target in field_to_target.items():
                value = obs.get(target)
                if value is None:
                    continue
                evidence = field_evidence.get(field_name, {})
                if not isinstance(evidence, dict):
                    obs[target] = None
                    continue
                ev_id = str(evidence.get("evidence_id", "")).strip()
                quote = str(evidence.get("quote", "")).strip()
                try:
                    conf = float(evidence.get("confidence", 0.0) or 0.0)
                except (TypeError, ValueError):
                    conf = 0.0
                valid_ref = bool(re.fullmatch(r"(?:E\d+|figure:\d+)", ev_id, re.I))
                if not (valid_ref and len(quote) >= 8 and conf >= 0.55):
                    obs[target] = None
                else:
                    valid_field_count += 1
        else:
            evidence_id = str(obs.get("vlm_evidence_id") or "").strip()
            evidence_quote = str(obs.get("vlm_evidence_quote") or "").strip()
            confidence = float(obs.get("vlm_confidence") or 0.0)
            valid_id = bool(re.fullmatch(r"(?:E\d+|figure:\d+)", evidence_id, re.I))
            provenance_ok = valid_id and len(evidence_quote) >= 8 and confidence >= 0.55
            if not provenance_ok:
                for target in field_to_target.values():
                    obs[target] = None
            else:
                valid_field_count = sum(obs.get(t) is not None for t in field_to_target.values())
        obs["_vlm_provenance_valid"] = bool(valid_field_count)
        obs["_vlm_valid_field_count"] = int(valid_field_count)
        # Description is retained for human audit, but cannot independently
        # contribute to the similarity matrix.
        parsed[str(model_name)] = obs

    return parsed


def get_vlm_enriched_physics() -> Dict[str, Dict[str, Any]]:
    """Merge hardcoded physics with VLM-extracted observations.

    Returns a per-configuration physics dict where each model carries both:
      * the hardcoded values from ``NUMERICAL_CONFIGS_PHYSICS`` (always
        present), and
      * any VLM-extracted fields (prefixed ``vlm_``) that the sidebar
        VLM analysis produced from the uploaded figures.

    If no VLM analysis has run yet (``st.session_state['last_query_analysis']``
    is None or has no ``config_descriptions`` attribute), the function is a
    no-op and returns the unmodified hardcoded physics.
    """
    base_physics = get_all_config_physics()

    analysis = st.session_state.get("last_query_analysis")
    if analysis is None:
        return base_physics

    config_descriptions = getattr(analysis, "config_descriptions", {}) or {}
    if not config_descriptions:
        return base_physics

    vlm_obs = _parse_vlm_config_descriptions(config_descriptions)

    enriched: Dict[str, Dict[str, Any]] = {}
    for model_name, physics in base_physics.items():
        enriched[model_name] = dict(physics)  # copy hardcoded values
        if model_name in vlm_obs:
            for key, value in vlm_obs[model_name].items():
                # Only overwrite / add non-None observations so partial
                # VLM output does not erase hardcoded physics.
                if value is not None:
                    enriched[model_name][key] = value
    return enriched


# ============================================================================
# v6.3.9 — STRUCTURED-VLM PIPELINE (schema-enforced JSON + manifest)
# ----------------------------------------------------------------------------
# Two independent failures compound into the "config_descriptions was empty"
# warning:
#   (a) The VLM emits prose + JSON-wrapped-in-markdown-fences, and the strict
#       `re.search(r"\{.*\}")` extractor fails on the fenced form.
#   (b) Even with `format="json"`, the VLM silently drops `config_descriptions`
#       when the prompt is too long (6 figures + 4k LaTeX) or when it cannot
#       confidently tell which panel is which.
#
# v6.3.9 closes both gaps:
#   1. A JSON Schema is passed via `format=<schema>` to ollama's chat() so the
#      server *structurally* enforces the response shape (Ollama ≥0.4).
#   2. A deterministic figure→model manifest is built from filenames and
#      captions, giving the VLM explicit grounding instead of asking it to
#      guess.
#   3. The LaTeX context budget is cut from 4000 → 1500 chars to reduce
#      prompt pressure.
#   4. A defensive JSON extractor (`extract_json_from_vlm`) strips markdown
#      fences, repairs trailing commas, and falls back to `json_repair`.
#   5. A prose-recovery function (`recover_config_descriptions_from_prose`)
#      scans for "Config. A … Config. B …" blocks when JSON parsing fails.
#   6. A merge function (`merge_vlm_with_defaults`) overlays VLM observations
#      on top of the hardcoded physics so the Computational Models Physics tab
#      never shows an empty table; rows are tagged `_vlm_source`.
# ============================================================================

# JSON Schema enforced by Ollama ≥0.4 when passed as `format=<schema>`.
# Putting `config_descriptions` first in the `required` list nudges the VLM
# to emit it before anything else — the most reliable mitigation for the
# `num_predict` truncation problem.
CONFIG_DESCRIPTIONS_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "config_descriptions": {
            "type": "object",
            "properties": {
                f"Config. {m}": {
                    "type": "object",
                    "properties": {
                        "beam_profile":        {"type": "string"},
                        "material_system":     {"type": "string"},
                        "state":               {"type": "string"},
                        "laser_power_w":       {"type": "string"},
                        "scan_speed_mm_s":     {"type": "string"},
                        "melt_pool_depth_um":  {"type": "string"},
                        "imc_thickness_um":    {"type": "string"},
                        "spatter_risk":        {"type": "string"},
                        "porosity_risk":       {"type": "string"},
                        "free_text":           {"type": "string"},
                        "evidence_id":         {"type": "string"},
                        "quote":               {"type": "string"},
                        "confidence":          {"type": "number"},
                        "rationale":           {"type": "string"},
                        "field_evidence": {
                            "type": "object",
                            "properties": {
                                field: {
                                    "type": "object",
                                    "properties": {
                                        "evidence_id": {"type": "string"},
                                        "quote": {"type": "string"},
                                        "confidence": {"type": "number"},
                                    },
                                }
                                for field in [
                                    "beam_profile", "material_system", "state",
                                    "laser_power_w", "scan_speed_mm_s",
                                    "melt_pool_depth_um", "imc_thickness_um",
                                    "spatter_risk", "porosity_risk",
                                ]
                            },
                        },
                    },
                    "required": [
                        "free_text", "evidence_id", "quote",
                        "confidence", "rationale", "field_evidence",
                    ],
                }
                for m in ["A", "B", "C", "D", "E", "F"]
            },
            # All 6 configurations required → server rejects responses that drop any.
            "required": ["Config. A", "Config. B", "Config. C",
                         "Config. D", "Config. E", "Config. F"],
        },
        "primary_problem":     {"type": "string"},
        "explicitly_mentioned": {
            "type": "array",
            "items": {"type": "string"},
        },
        "inferred_concepts": {
            "type": "array",
            "items": {"type": "string"},
        },
        "visual_observations": {
            "type": "array",
            "description": "Concepts grounded in visible pixels only, separate from manuscript text/query.",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "figure": {"type": "string"},
                    "visual_evidence": {"type": "string"},
                    "confidence": {"type": "number"},
                    "relation_to": {"type": "string"},
                    "relation_type": {"type": "string"}
                },
                "required": ["name", "figure", "visual_evidence", "confidence"]
            }
        },
        "visual_relationships": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "target": {"type": "string"},
                    "figure": {"type": "string"},
                    "evidence": {"type": "string"},
                    "confidence": {"type": "number"}
                },
                "required": ["source", "target", "figure", "evidence", "confidence"]
            }
        },
        "query_type":      {"type": "string"},
        "highlight_paths": {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "reasoning_chain": {
            "type": "array",
            "items": {"type": "string"},
        },
        "new_concepts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name":       {"type": "string"},
                    "type":       {"type": "string"},
                    "definition": {"type": "string"},
                    "synonyms": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
            },
        },
        "new_relationships": {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
    },
    "required": ["config_descriptions"],
}


# ============================================================================
# v6.3.12 — TWO-PASS VLM SCHEMAS & PROMPTS
# ----------------------------------------------------------------------------
# Diagnosis: when a 30B VLM is asked to do two semantically distinct tasks
# (enumerate abstract concepts AND describe 6 visual panels) in one prompt,
# it "flips a coin" on which task to prioritize.  Schema enforcement stops
# malformed JSON, but cannot stop the model from returning valid-but-empty
# arrays (`[]`) or objects (`{}`).
#
# Fix: split into two focused passes.  Each pass has exactly ONE job, pinned
# sampling (`temperature=0.0`, `seed=42`), and its own tight schema.  The
# passes share the same images and manifest but cannot compete with each
# other for the model's attention budget.
#
#   Pass 1 (concepts):   enumerate physics concepts from figures + query.
#   Pass 2 (models):     describe each of Configs. A–F from figures + manifest.
#
# Both schemas are subsets of the combined `CONFIG_DESCRIPTIONS_SCHEMA` above,
# so the result-merging logic in `_build_result_from_parsed` works unchanged.
# ============================================================================

# Pass 1 schema: concepts only (no config_descriptions key at all).
# The model cannot "spend tokens on descriptions" because the schema doesn't
# have that key — it is structurally impossible to emit it.
CONCEPT_ONLY_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "explicitly_mentioned": {
            "type": "array",
            "items": {"type": "string"},
        },
        "inferred_concepts": {
            "type": "array",
            "items": {"type": "string"},
        },
        "visual_observations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "figure": {"type": "string"},
                    "visual_evidence": {"type": "string"},
                    "confidence": {"type": "number"},
                    "relation_to": {"type": "string"},
                    "relation_type": {"type": "string"}
                },
                "required": ["name", "figure", "visual_evidence", "confidence"]
            }
        },
        "visual_relationships": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "target": {"type": "string"},
                    "figure": {"type": "string"},
                    "evidence": {"type": "string"},
                    "confidence": {"type": "number"}
                },
                "required": ["source", "target", "figure", "evidence", "confidence"]
            }
        },
        "primary_problem": {
            "type": "string",
            "enum": [
                "beam_profile_impact", "thermophysical_properties",
                "melt_pool_dynamics", "defect_formation",
                "general", "multi_problem",
            ],
        },
        "query_type": {
            "type": "string",
            "enum": ["causal", "comparison", "solution", "definition", "general"],
        },
        "highlight_paths": {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "reasoning_chain": {
            "type": "array",
            "items": {"type": "string"},
        },
        "new_concepts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name":       {"type": "string"},
                    "type":       {"type": "string"},
                    "definition": {"type": "string"},
                    "synonyms": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
        "new_relationships": {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
    },
    "required": ["explicitly_mentioned", "inferred_concepts", "primary_problem"],
}

# Pass 2 schema: model descriptions only (reuses the nested per-configuration
# structure from CONFIG_DESCRIPTIONS_SCHEMA, strips all concept keys).
# All 6 model keys are REQUIRED → server rejects responses that drop any.
MODEL_ONLY_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "config_descriptions": CONFIG_DESCRIPTIONS_SCHEMA["properties"]["config_descriptions"],
    },
    "required": ["config_descriptions"],
}

# Pinned sampling options for both passes.  `temperature=0.0` eliminates the
# "coin flip" behavior; `seed=42` + `top_p=1.0` get to ~99.9% reproducibility
# for a fixed image set on most GPU paths.
_VLM_PINNED_OPTIONS: Dict[str, Any] = {
    "temperature": 0.0,
    "top_p": 1.0,
    "seed": 42,
    "num_predict": 4096,
    # num_ctx is set per-call from self.num_ctx (tunable from sidebar).
}


_VLM_MATERIAL_PATTERNS = [
    (r"al[\s\-–]?si[\s\-–]?mg|alsimg", "Al-Si-Mg"),
    (r"sn[\s\-–]?ag[\s\-–]?cu|\bsac\b|sn-?\d*ag", "Sn-Ag-Cu"),
    (r"high[\s\-–]?entropy|\bhea\b|\bmpea\b|cantor|crcofe?ni|co-?cr-?fe-?ni", "High Entropy Alloy"),
    (r"ti[\s\-–]?au|ti3au", "Ti-Au"),
    (r"ti[\s\-–]?cr|laves", "Ti-Cr"),
    (r"sdss|2507|super duplex", "SDSS-2507"),
    (r"ti6al4v|ti[\s\-–]?cu|ti2cu", "Ti6Al4V-Cu"),
    (r"\bau\b|gold", "Au"),
]
_VLM_BEAM_PATTERNS = [
    (r"gaussian", "Gaussian"),
    (r"flat[\s\-–]?top|super[\s\-–]?gaussian|top[\s\-–]?hat", "Flat-Top"),
    (r"\bring\b|annular|donut", "Ring"),
    (r"bessel", "Bessel"),
]
_VLM_STATE_PATTERNS = [
    (r"powder\s*bed|\bslm\b|\blpbf\b|powder", "Powder"),
    (r"\bsolid\b|substrate|soldering|cladding|surface alloying", "Solid"),
]
_VLM_NUM_PATTERNS = {
    "laser_power_w": r"(?:laser\s*)?power\s*(?:(?:was|is|of)|=|:)?\s*(\d+(?:\.\d+)?)\s*w\b",
    "scan_speed_mm_s": r"(?:scan\s*)?speed\s*(?:(?:was|is|of)|=|:)?\s*(\d+(?:\.\d+)?)\s*(?:mm\s*/\s*s|mm\s*s\s*\^?-?1)",
    "melt_pool_depth_um": r"(?:melt[\s-]*pool\s*)?depth\s*(?:(?:was|is|of)|=|:)?\s*(\d+(?:\.\d+)?)\s*(nm|µm|μm|um)",
    "imc_thickness_um": r"(?:imc|intermetallic)(?:\s+layer)?(?:\s+thickness)?\s*(?:(?:was|is|of)|=|:)?\s*(\d+(?:\.\d+)?)\s*(nm|µm|μm|um)",
    "porosity_pct": r"(\d+(?:\.\d+)?)\s*%\s*(?:porosity|pores)",
}


def build_evidence_pool(text: str, max_cards: int = 60) -> List[Dict[str, Any]]:
    """Create auditable evidence cards from supplied manuscript/plain text.

    Cards preserve the source sentence and only add lightweight searchable tags.
    No configuration is assigned here; assignment is a separate VLM decision.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    # Split on sentence boundaries while retaining enough local context for values.
    chunks = re.split(r"(?<=[.!?;])\s+|\n+", text)
    cards: List[Dict[str, Any]] = []
    seen = set()
    for chunk in chunks:
        quote = re.sub(r"\s+", " ", chunk).strip()
        if len(quote) < 24:
            continue
        low = quote.lower()
        materials = sorted({label for pat, label in _VLM_MATERIAL_PATTERNS if re.search(pat, low, re.I)})
        beams = sorted({label for pat, label in _VLM_BEAM_PATTERNS if re.search(pat, low, re.I)})
        states = [label for pat, label in _VLM_STATE_PATTERNS if re.search(pat, low, re.I)]
        risks: Dict[str, str] = {}
        for defect in ("spatter", "porosity"):
            risk_match = re.search(
                rf"(?:{defect})(?:\s+(?:formation|risk|level))?\s*[:=]\s*(low|medium|high)\b|\b(low|medium|high)\s+{defect}\s+risk\b",
                low, re.I,
            )
            if risk_match:
                risks[defect + "_risk"] = next(g for g in risk_match.groups() if g).title()
        numbers: Dict[str, Any] = {}
        for key, pattern in _VLM_NUM_PATTERNS.items():
            m = re.search(pattern, low, re.I)
            if not m:
                continue
            try:
                value = float(m.group(1))
                if key in ("melt_pool_depth_um", "imc_thickness_um"):
                    unit = (m.group(2) or "um").lower()
                    if unit == "nm":
                        value /= 1000.0
                numbers[key] = value
            except (TypeError, ValueError, IndexError):
                pass
        # Keep relevant cards even when they do not contain a material keyword;
        # the VLM may connect them to a material in an adjacent evidence sentence.
        if not (materials or beams or states or numbers or risks):
            continue
        digest = re.sub(r"\W+", "", low)[:120]
        if digest in seen:
            continue
        seen.add(digest)
        cards.append({
            "id": f"E{len(cards)+1}",
            "materials": materials,
            "beams": beams,
            "state": states[0] if states else None,
            "numbers": numbers,
            "risks": risks,
            "quote": quote[:420],
        })
        if len(cards) >= max_cards:
            break
    return cards


def build_config_signature_block(model_physics: Dict[str, Dict[str, Any]]) -> str:
    """Return categorical config signatures only; never expose baseline numbers."""
    lines = []
    for name in get_dynamic_config_names():
        item = model_physics.get(name, {})
        lines.append(
            f"{name}: material={item.get('material_system', 'unspecified')}; "
            f"beam={item.get('beam_profile', 'unspecified')}; "
            f"state={item.get('state', 'unspecified')}"
        )
    return "\n".join(lines) if lines else "(no configuration signatures available)"


def format_evidence_cards(cards: List[Dict[str, Any]]) -> str:
    if not cards:
        return "(No searchable evidence cards could be extracted from the supplied text.)"
    return "\n".join(
        f"[{c['id']}] material={c['materials'] or 'not stated'}; "
        f"beam={c['beams'] or 'not stated'}; state={c['state'] or 'not stated'}; "
        f"numbers={c['numbers'] or 'none'}; risks={c.get('risks', {}) or 'none'}; "
        f"source_quote=\"{c['quote']}\""
        for c in cards
    )


def validate_vlm_provenance(
    config_descriptions: Dict[str, Any],
    evidence_cards: List[Dict[str, Any]],
    n_figures: int,
) -> Dict[str, Any]:
    """Validate evidence IDs and text-field claims against supplied cards."""
    if not isinstance(config_descriptions, dict):
        return {}
    cards = {str(card.get("id")): card for card in evidence_cards}
    category_fields = {
        "beam_profile": ("beams", "beam_profile"),
        "material_system": ("materials", "material_system"),
        "state": ("state", "state"),
        "spatter_risk": ("risks", "spatter_risk"),
        "porosity_risk": ("risks", "porosity_risk"),
    }
    numeric_fields = {
        "laser_power_w": "laser_power_w",
        "scan_speed_mm_s": "scan_speed_mm_s",
        "melt_pool_depth_um": "melt_pool_depth_um",
        "imc_thickness_um": "imc_thickness_um",
    }

    def valid_ref(evidence_id: str) -> bool:
        if evidence_id in cards:
            return True
        match = re.fullmatch(r"figure:(\d+)", evidence_id, re.I)
        return bool(match and 1 <= int(match.group(1)) <= int(n_figures))

    for _config, desc in config_descriptions.items():
        if not isinstance(desc, dict):
            continue
        field_evidence = desc.get("field_evidence")
        if isinstance(field_evidence, dict) and field_evidence:
            for field_name, ev in list(field_evidence.items()):
                if not isinstance(ev, dict):
                    field_evidence[field_name] = {"evidence_id": "not_found", "quote": "", "confidence": 0.0}
                    continue
                ev_id = str(ev.get("evidence_id", "")).strip()
                quote = str(ev.get("quote", "")).strip()
                try:
                    conf = float(ev.get("confidence", 0.0) or 0.0)
                except (TypeError, ValueError):
                    conf = 0.0
                ok = valid_ref(ev_id) and len(quote) >= 8 and conf >= 0.55
                card = cards.get(ev_id)
                if ok and card is not None:
                    quote_norm = re.sub(r"\s+", " ", quote).strip().lower()
                    card_quote_norm = re.sub(r"\s+", " ", str(card.get("quote", ""))).strip().lower()
                    ok = quote_norm in card_quote_norm or card_quote_norm in quote_norm
                    if ok and field_name in category_fields:
                        card_key, _ = category_fields[field_name]
                        observed = card.get(card_key)
                        value = str(desc.get(field_name, "")).strip().lower()
                        if field_name == "state":
                            ok = bool(observed and str(observed).lower() == value)
                        else:
                            aliases = {"hea": "high entropy alloy", "alsimg": "al-si-mg", "snagcu": "sn-ag-cu"}
                            value_norm = aliases.get(re.sub(r"[\s_-]+", "", value), value)
                            ok = any(
                                aliases.get(re.sub(r"[\s_-]+", "", str(x).lower()), str(x).lower()) == value_norm
                                for x in (observed or [])
                            )
                    elif field_name in numeric_fields:
                        expected = card.get("numbers", {}).get(numeric_fields[field_name])
                        try:
                            raw_value = str(desc.get(field_name)).lower().replace(",", ".")
                            number_match = re.search(r"-?\d+(?:\.\d+)?", raw_value)
                            if not number_match:
                                raise ValueError("no numeric value")
                            actual = float(number_match.group(0))
                            if field_name in ("melt_pool_depth_um", "imc_thickness_um") and re.search(r"\bnm\b", raw_value):
                                actual /= 1000.0
                            ok = expected is not None and abs(actual - float(expected)) <= max(0.01, abs(float(expected)) * 0.01)
                        except (TypeError, ValueError):
                            ok = False
                if not ok:
                    ev["evidence_id"] = "not_found"
                    ev["quote"] = ""
                    ev["confidence"] = 0.0
        else:
            ev_id = str(desc.get("evidence_id", "")).strip()
            if not valid_ref(ev_id):
                desc["confidence"] = 0.0
                desc["evidence_id"] = "not_found"
                desc["quote"] = ""
    return config_descriptions


def build_figure_manifest(
    figure_paths: List[str],
    figure_captions: List[str],
    model_physics: Dict[str, Dict[str, Any]],
) -> str:
    """Deterministic figure↔model mapping.

    Uses only explicit configuration identifiers in filenames/captions.
    It deliberately does not infer a configuration from upload order or expose
    baseline physics values to the VLM.
    """
    if not figure_paths:
        return "  (no figures attached)"

    def _config_aliases(m: str) -> Tuple[str, str, str]:
        """Config. name -> (config_key, legacy_model_key, bare_letter)."""
        letter = m.rsplit(" ", 1)[-1].lower()
        return f"config_{letter}", f"model_{letter}", letter

    # Preserve uploaded image order so figure:N identifies the actual image.
    # The order itself is never used to assign a configuration.
    indexed = list(enumerate(zip(figure_paths, figure_captions)))

    lines: List[str] = []
    for display_i, (_orig_idx, (fp, cap)) in enumerate(indexed, 1):
        stem = Path(fp).stem.lower() if fp else (cap or "").lower()
        matched: Optional[str] = None
        for m in NUMERICAL_CONFIG_NAMES:
            key, legacy, alt = _config_aliases(m)
            if key in stem or legacy in stem or stem == alt or stem.startswith(alt + "_"):
                matched = m
                break
        if matched is None:
            # Caption-keyword fallback: "Config. A", "model b", etc.
            cap_lower = (cap or "").lower()
            for m in NUMERICAL_CONFIG_NAMES:
                letter = m.rsplit(" ", 1)[-1].lower()
                if m.lower() in cap_lower or f"model {letter}" in cap_lower:
                    matched = m
                    break
        # No positional assignment: upload order is not scientific evidence.
        # Only explicit filename/caption mappings are treated as known mappings.
        cap_preview = (cap or "")[:180]
        mapping_text = matched if matched is not None else "unmapped — infer only if visible evidence supports it"
        lines.append(
            f"  Figure {display_i}: file={Path(fp).name if fp else '?'} | "
            f"explicit_mapping={mapping_text} | caption={cap_preview}"
        )
    return "\n".join(lines)


def extract_json_from_vlm(text: str) -> Optional[Dict[str, Any]]:
    """Defensive JSON extractor for VLM responses.

    Handles:
      * Markdown-fenced blocks (```json ... ``` or ``` ... ```)
      * Trailing commas (common Ollama sin)
      * Single-quote JSON (less common, but cheap to repair)
      * Newlines inside objects (sometimes break greedy regex)
      * `json_repair` library fallback when stdlib parsing fails
    """
    if not text or not text.strip():
        return None

    candidate = text

    # 1) Strip markdown fences
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, re.S | re.I)
    if fence:
        candidate = fence.group(1)
    else:
        # Loose fence: opening ``` with optional language tag, no closer
        loose = re.search(r"```(?:json)?\s*(\{.*\})", candidate, re.S | re.I)
        if loose:
            candidate = loose.group(1)

    # 2) Greedy first {...} block (existing behaviour, kept for compat)
    brace = re.search(r"\{.*\}", candidate, re.S)
    if not brace:
        return None
    candidate = brace.group(0)

    # 3) Repair common Ollama JSON sins
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)  # trailing commas
    candidate = candidate.replace("'", '"')               # single → double quotes

    # 4) Try standard library parser (with and without newline stripping)
    for attempt in (candidate, candidate.replace("\n", " ")):
        try:
            return json.loads(attempt)
        except json.JSONDecodeError:
            continue

    # 5) Last resort: json_repair (if installed)
    try:
        from json_repair import repair_json
        repaired = repair_json(candidate)
        return json.loads(repaired)
    except Exception:
        return None


def recover_config_descriptions_from_prose(text: str) -> Dict[str, str]:
    """Fallback: scan prose for model/panel descriptions when JSON fails.

    v6.3.13: Enhanced to catch BOTH "Config. A" headers AND panel-label
    headers ("Panel (i)", "Figure 1", "Fig 2") that the VLM commonly
    emits when analyzing composite images.  Roman numerals and digits
    are mapped to Config. letters via the standard manuscript ordering:

        Panel (i) / Figure 1 → Config. A
        Panel (ii) / Figure 2 → Config. B
        Panel (iii) / Figure 3 → Config. C
        Panel (iv) / Figure 4 → Config. D
        Panel (v) / Figure 5 → Config. E
        Panel (vi) / Figure 6 → Config. F

    Returns a flat ``dict[str, str]`` mapping "Config. A" → free-text
    description, which is then merged with the hardcoded physics by
    ``merge_vlm_with_defaults``.
    """
    if not text or not text.strip():
        return {}

    # Mapping from panel identifiers to Config. letters.
    # Roman numerals (i–vi) and digits (1–6) both map to A–F.
    panel_to_config: Dict[str, str] = {
        "i": "A", "ii": "B", "iii": "C", "iv": "D", "v": "E", "vi": "F",
        "1": "A", "2": "B", "3": "C", "4": "D", "5": "E", "6": "F",
    }

    out: Dict[str, str] = {}

    # --- Strategy 1: Catch "Panel (i)", "Figure 1", "Fig 2" headers ---
    # The VLM often writes prose like:
    #   "Panel (i) shows a boundary layer with S/L=4:1..."
    #   "Figure 2: alternating layers with numerous side branches..."
    panel_pattern = re.compile(
        r"(?:Panel|Figure|Fig)\s*\(?([iIvVxX1-6]+)\)?\s*[:\-\u2014]?\s*"
        r"(.*?)(?=(?:Panel|Figure|Fig|Config\.)\s|\Z)",
        re.IGNORECASE | re.DOTALL,
    )
    for m in panel_pattern.finditer(text):
        panel_id = m.group(1).lower()
        desc = m.group(2).strip().replace("\n", " ")
        # Truncate to keep it brief (matching the MAX 15 WORDS spirit)
        desc = desc[:200]
        if panel_id in panel_to_config and desc and len(desc) >= 10:
            config_key = f"Config. {panel_to_config[panel_id]}"
            # Don't overwrite if already captured (first match wins)
            if config_key not in out:
                out[config_key] = desc

    # --- Strategy 2: Also catch standard "Config. A" headers ---
    # v6.3.13: Always run this (not just when `out` is empty), because the
    # VLM may mix styles — e.g. "Panel (i)..." for some models and
    # "Config. C:..." for others.  This fills in any gaps left by Strategy 1.
    model_pattern = re.compile(
        r"(Config\.\s+([A-F]))[:\s\u2014\-]+(.{10,400}?)(?=Config\.\s+[A-F]|\Z)",
        re.IGNORECASE | re.DOTALL,
    )
    for m in model_pattern.finditer(text):
        letter = m.group(2).upper()
        name = f"Config. {letter}"
        body = m.group(3).strip().replace("\n", " ")[:200]
        if body and len(body) >= 10 and name not in out:
            out[name] = body

    return out


def merge_vlm_with_defaults(
    vlm_descs: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Merge explicit VLM observations with baseline physics.

    Baseline fields remain intact. VLM values are stored separately under
    ``vlm_*`` keys, and missing VLM fields remain None rather than inheriting
    baseline values (which would falsely imply visual confirmation).
    """
    import copy as _copy

    merged: Dict[str, Dict[str, Any]] = _copy.deepcopy(NUMERICAL_CONFIGS_PHYSICS)
    parsed = _parse_vlm_config_descriptions(vlm_descs or {})

    for name in get_dynamic_config_names():
        merged.setdefault(name, dict(get_config_physics(name)))
        obs = parsed.get(name)
        if not obs:
            merged[name]["_vlm_source"] = "hardcoded (VLM omitted)"
            continue

        meaningful_fields = [
            "vlm_beam_profile", "vlm_material_system", "vlm_state",
            "vlm_laser_power_w", "vlm_scan_speed_mm_s",
            "vlm_melt_pool_depth_um", "vlm_imc_thickness_um",
            "vlm_spatter_risk", "vlm_porosity_risk",
        ]
        for key in meaningful_fields:
            value = obs.get(key)
            if value is not None:
                merged[name][key] = value

        description = obs.get("vlm_description")
        if description:
            merged[name]["vlm_description"] = description
        for audit_key in (
            "vlm_evidence_id", "vlm_evidence_quote", "vlm_confidence",
            "vlm_rationale", "vlm_field_evidence",
            "_vlm_provenance_valid", "_vlm_valid_field_count",
        ):
            if audit_key in obs:
                merged[name][audit_key] = obs[audit_key]

        n_observed = sum(obs.get(k) is not None for k in meaningful_fields)
        merged[name]["_vlm_observation_count"] = int(n_observed)
        merged[name]["_vlm_source"] = (
            "vlm+hardcoded" if n_observed else "vlm-description-only"
        )

    return merged


def extract_figure_captions_from_latex(latex_text: str) -> Dict[str, str]:
    """Parse LaTeX text to extract a {filename: caption} mapping.

    Scans ``\\begin{figure} ... \\end{figure}`` environments for
    ``\\includegraphics[options]{filename}`` and ``\\caption[short]{long}``
    pairs, returning a dict mapping the included filename (with directory
    paths stripped) to the matching caption text.

    This is the *ground-truth* metadata the VLM needs when the uploaded
    images are **composite panels** (e.g. one image containing Models A, B,
    and C side-by-side).  The LaTeX caption typically reads
    ``"(i) Config. A (S/L = 4:1) ... (ii) Config. B (S/L = 2:3) ..."`` — once
    that string is injected into the VLM prompt alongside the image tokens,
    the VLM can deterministically map each visual panel to its canonical
    model name, bypassing the "couldn't tell which panel is which"
    failure mode that broke earlier filename-only heuristics.

    Captions longer than 600 chars are truncated to keep the VLM prompt
    budget under control (the full LaTeX context is still attached
    separately, capped at 1500 chars).
    """
    if not latex_text or not latex_text.strip():
        return {}

    mapping: Dict[str, str] = {}

    # Find all figure environments.  Use non-greedy `.*?` with re.DOTALL
    # so nested environments don't trip us up.
    figure_envs = re.findall(
        r"\\begin\{figure\}.*?\\end\{figure\}", latex_text, re.DOTALL
    )
    # Also accept `figure*` (two-column spanning) used by some journals.
    figure_envs += re.findall(
        r"\\begin\{figure\*\}.*?\\end\{figure\*\}", latex_text, re.DOTALL
    )

    for env in figure_envs:
        # \includegraphics with optional [options] argument.  Capture the
        # filename inside the mandatory {...} group.
        graphics = re.findall(
            r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", env
        )
        # \caption with optional [short-caption] argument.  The capture is
        # the long caption.  We use a non-greedy match to handle nested
        # braces minimally (true LaTeX nesting needs a real parser, but
        # the manuscript captions here are simple enough for regex).
        caption_match = re.search(
            r"\\caption(?:\[[^\]]*\])?\{([^}]*)\}", env, re.DOTALL
        )
        caption = (
            caption_match.group(1).strip() if caption_match
            else "No caption found."
        )

        # Truncate very long captions to save VLM tokens (the manuscript's
        # multi-panel captions can run 1k+ chars; 600 is a safe budget
        # that still fits the full "(i) Config. A ... (vi) Config. F" structure
        # for the 6-model figure).
        if len(caption) > 600:
            caption = caption[:597] + "..."

        for g in graphics:
            # Strip directory paths ("figures/fig2-fin.png" → "fig2-fin.png")
            fname = g.split("/")[-1] if "/" in g else g
            # Also strip a leading "./" if present.
            if fname.startswith("./"):
                fname = fname[2:]
            mapping[fname] = caption

    return mapping


# ============================================================================
# v6.3.11 — PLAIN-TEXT FIGURE MAPPING PARSER (complementary to LaTeX parser)
# ----------------------------------------------------------------------------
# The existing `extract_figure_captions_from_latex` only handles LaTeX
# `\begin{figure} ... \end{figure}` environments.  Users who don't have the
# LaTeX source can instead upload a plain-text file like:
#
#     Figure 1 = Config. A
#     Figure 2 = Config. B
#     Figure 3 = Config. C
#     Figure 4 = Config. D
#     Figure 5 = Config. E
#     Figure 6 = Config. F
#
# This parser extracts those "Figure N = Config. X" (or "Fig N: Config. X",
# "Panel N - Config. X") pairs and returns a {figure_id: config_name} mapping.
# The mapping is then merged with the LaTeX-derived caption mapping (if any)
# by `merge_caption_sources` below, so both caption sources contribute.
# ============================================================================
def extract_figure_captions_from_text(text: str) -> Dict[str, str]:
    """Extract 'Figure N = Config. X' pairs from a plain-text mapping file.

    Handles these line formats (case-insensitive):
      Figure 1 = Config. A
      Fig 2: Config. B
      Panel 3 - Config. C
      Figure 4 → Config. D
      Figure (i) = Config. A      (roman numeral panels)

    Returns a dict mapping the lowercased figure identifier
    (e.g. "1", "2", "a", "(i)") to the title-cased model name
    (e.g. "Config. A").  Lines that don't match are silently skipped.
    """
    if not text or not text.strip():
        return {}

    mapping: Dict[str, str] = {}
    # Match: (Figure|Fig|Panel) [optional whitespace] [optional "("]
    #        (digit 1-6 | letter A-F | roman (i)-(vi))
    #        [optional ")"] [optional whitespace] [:=→\-]
    #        [optional whitespace] Model [A-F]
    pattern = re.compile(
        r"(?:Figure|Fig\.?|Panel)\s*\(?"
        r"(\s*[1-6A-Fa-f]|\s*\([ivx]+\))"        # figure identifier
        r"\s*\)?\s*[:=\u2192\-]\s*"               # separator: : = → -
        r"(Model\s*[A-F])",                       # Config. A .. Config. F
        re.IGNORECASE,
    )
    for m in pattern.finditer(text):
        fig_id = m.group(1).strip().lower().lstrip("(").rstrip(")")
        letter = m.group(2).strip()[-1].upper()
        model_name = f"Config. {letter}"
        if fig_id and model_name:
            mapping[fig_id] = model_name
    return mapping


def merge_caption_sources(
    latex_mapping: Dict[str, str],
    text_mapping: Dict[str, str],
    figure_file_paths: List[str],
) -> Dict[str, str]:
    """Merge LaTeX captions with plain-text figure→model mappings.

    The LaTeX mapping is keyed by *filename* (e.g. ``"fig2-fin.png"`` →
    caption text).  The plain-text mapping is keyed by *figure identifier*
    (e.g. ``"1"`` → ``"Config. A"``).  This function reconciles them:

    * For each uploaded figure, if its filename appears in the LaTeX mapping,
      that caption is used (richest signal).
    * Otherwise, if its 1-based upload position appears in the plain-text
      mapping, a synthetic caption "Figure N = Config. X (from user mapping
      file)" is generated so the VLM still gets the grounding.
    * Otherwise, no entry is added (the VLM sees "No matching caption").

    Returns the merged {filename: caption} dict, ready for
    ``build_caption_manifest_block``.
    """
    merged: Dict[str, str] = dict(latex_mapping)  # LaTeX takes priority

    for i, fp in enumerate(figure_file_paths, 1):
        fname = fp.split("/")[-1] if "/" in fp else fp
        if fname.startswith("./"):
            fname = fname[2:]
        if fname in merged:
            continue  # LaTeX already has it
        # Try positional lookup: "1", "a", "(i)"
        for key in (str(i), chr(96 + i)):  # "1", "a", "b", ...
            if key in text_mapping:
                merged[fname] = (
                    f"Figure {i} = {text_mapping[key]} "
                    f"(from user-supplied mapping file)"
                )
                break
    return merged


def build_caption_manifest_block(
    figure_file_paths: List[str],
    caption_mapping: Dict[str, str],
) -> str:
    """Build the manuscript-caption manifest block for the VLM prompt.

    For each uploaded figure, looks up its filename in the LaTeX-derived
    ``caption_mapping`` and emits a block like:

        Image 1 (filename: fig2-fin.png):
          Manuscript Caption: (i) Config. A (S/L = 4:1) ... (ii) Config. B ...
          INSTRUCTION: If the caption mentions 'Config. A', 'Panel (i)', etc.,
          map that visual region to 'Config. A' in your JSON output.

    Returns the assembled multi-line string.  Figures with no matching
    LaTeX caption get a clear "no matching caption" notice so the VLM
    doesn't hallucinate one.
    """
    if not figure_file_paths:
        return ""
    lines: List[str] = [
        "=== FIGURE MANIFEST (Ground Truth from Manuscript LaTeX) ===",
        "The following captions belong to the uploaded images. "
        "Use them to identify the models.",
        "",
    ]
    for i, fp in enumerate(figure_file_paths, 1):
        fname = fp.split("/")[-1] if "/" in fp else fp
        if fname.startswith("./"):
            fname = fname[2:]
        manuscript_caption = caption_mapping.get(
            fname, "No matching caption found in the LaTeX file."
        )
        lines.append(f"Image {i} (filename: {fname}):")
        lines.append(f"  Manuscript Caption: {manuscript_caption}")
        lines.append(
            "  INSTRUCTION: If the caption mentions 'Config. A', "
            "'Panel (i)', etc., map that visual region to 'Config. A' "
            "in your JSON output."
        )
        lines.append("")
    return "\n".join(lines)


# ============================================================================
# v6.4 — OLLAMA BACKEND VLM ANALYZER (vision-language models)
# ----------------------------------------------------------------------------
# Multimodal analyzer backed by a local Ollama server.  Supports InternVL,
# Qwen-VL, and any other multimodal model pulled via `ollama pull`.
# Accepts up to 6 images with captions + LaTeX context.  Falls back to
# `FallbackAnalyzer` if the server is down or the model is not pulled.
# ============================================================================
# ============================================================================
# v7.4 — QWEN4 GENERIC SCIENTIFIC-IMAGE READER + EXTRACTION DIAGNOSTICS
# ----------------------------------------------------------------------------
# Qwen4-35B-A3B is treated as a native vision-language model. Generic standalone
# scientific-image analysis is the default and does not require Config A-F
# labels, filenames, a fixed six-image set, or a pre-built figure manifest.
# Config A-F attribution is a separate optional workflow. Pass 0 reads pixels;
# Pass 1 reasons over concepts and, for native vision models, the same images.
# Context defaults to 65,536 when Qwen4 is active and is user-adjustable.
#
# v7.0 — DEDICATED SCHEMATIC READER + EVIDENCE-GROUNDED ONTOLOGY MERGE
# ----------------------------------------------------------------------------
# The schematic pass is deliberately separate from text reasoning. It reads
# visible pixels only, uses the full figure plus overlapping 2×2 tiles, and
# preserves panel-level provenance (figure, panel, exact printed text, cue,
# value kind and confidence). Its output is then merged into the ontology and
# QDWA inputs. It does NOT turn model confidence into a calibrated probability.
# ============================================================================

SCHEMATIC_READER_SYSTEM = r"""COMPOSITE IMAGE PROTOCOL — CRITICAL WHEN LABELS ARE PRESENT:
- The input may be one composite canvas containing multiple distinct scientific figures arranged in a grid.
- Each source figure is marked with a red burned-in label such as "FIG 1: ..." at its upper-left corner.
- Treat every labeled region as an independent source figure. Never merge evidence across regions.
- For EVERY stage, panel, entity and relationship, populate its "figure" field with the exact complete burned-in label for the region containing that evidence.
- If a region cannot be attributed confidently, use the literal "UNASSIGNED"; do not guess a figure number.
- Do not treat the red label itself as scientific evidence; it is provenance metadata added by the application.

You are a careful scientific-image reader for materials science,
engineering and physical-science figures. The uploaded images may be schematic
diagrams, process maps, uncertainty loops, micrographs, plots, charts, tables,
photographs, screenshots or multi-panel scientific figures. They are NOT
assumed to represent Configurations A-F or any predefined experimental setup.

SOURCE DISCIPLINE — READ THE PIXELS, NOT THE PROMPT:
- Extract only information visibly present in the supplied image pixels.
- Do not use the user query, filenames, captions, manuscript text, metadata,
  prior knowledge or typical engineering practice to fill an absent or
  unreadable field. Image identifiers supplied by the application are for
  bookkeeping only and are not evidence about image content.
- Transcribe visible wording, symbols, axes, legends, units and numbers before
  interpreting them. Preserve exact wording in verbatim_text.
- Use value_kind = "printed" for text/numbers printed in the figure;
  "schematic" for depicted mechanisms, shapes or relationships without a
  numerical measurement; and "measured" only when the image clearly presents
  experimental data. A number printed inside a conceptual schematic is not
  thereby a measured result.
- Element labels (Fe, Cr, Ni, Co, Mn, etc.) support only the elements visibly
  labelled. Do NOT infer a commercial alloy grade such as 316L or Inconel from
  a few element symbols.
- Do not infer laser type, wavelength, alloy grade, composition, physical
  property or unprinted numerical values. Use "not_found" or omit fields that
  are not visible or legible.
- For conceptual diagrams, report visible stages/panels and arrow-supported
  links, but do not describe schematic arrows as experimentally proven
  causality.

READING PROCEDURE:
1. Classify each image: closed-loop schematic, process diagram, micrograph,
   plot, chart, table, photograph, map, screenshot or other.
2. Identify visible stage numbers/titles, panel identifiers, axes, legends,
   regions, objects and labels. Panel identifiers may use any visible format
   (A, B, 1A, (i), ROI-1, etc.). Use identifiers only when actually visible;
   otherwise set panel_id to "not_found". Never force a panel label.
3. For each visible region or panel, transcribe legible labels, symbols, axes,
   units and values exactly, then provide a restrained one-sentence meaning.
4. ENUMERATE DISTINCT SHAPES AND PROFILES. If multiple beam-profile shapes
   are visibly shown, create a separate laser_and_beam entity for EACH shape,
   with its own visible panel/region and evidence. Examples include Gaussian
   or peaked, flat-top, ring-shaped and Bessel/non-diffracting profiles. Include
   only shapes actually visible; do not collapse them into one generic entity.
5. READ AXIS BINS, THRESHOLDS AND RANGES. Extract every legible plotted bin,
   threshold, category boundary or range as an entity under the most relevant
   category. For example, if printed, record D/W < 0.5, D/W = 0.5-1.0 and
   D/W > 1.0 separately under melt_pool, preserving operators, decimals and
   units exactly. Do not estimate unreadable ticks or interpolate missing data.
6. EXTRACT ELEMENT LABELS AND MATERIAL INDICATORS. Element symbols/names
   printed in spectra, lattices, legends or composition panels (for example
   Fe, Cr, Ni, Co and Mn) are separate alloys_materials entities. Never expand
   them into a commercial alloy grade or infer unprinted composition. Keep
   individually legible symbols distinct even if a combined label is also
   visible.
7. Extract other useful concepts that are visibly represented. Categories may
   include alloys_materials, laser_and_beam, process_parameters,
   interaction_physics, melt_pool, microstructure, defects, characterization,
   modeling, calibration, uncertainty, geometry, objects, methods, data or
   another concise category appropriate to the image.
8. Report relationships only when a visible arrow, connector, spatial link,
   labelled sequence or unambiguous graphical cue supports them. Allowed
   relations: causes, feeds_back_to, calibrates, constrains, measures,
   selects, drives. State the visible cue and panel/region; otherwise do not
   invent an edge.
9. If the image is not an AM/materials-science figure, still describe its
   visible content faithfully using appropriate categories. Do not force AM
   terminology onto an unrelated image.
10. If the input contains a full image and zoomed tiles, use the full image for
    global layout and arrows, and the tiles for exact small text, symbols,
    values and axis labels. They are views of the same original image.

OUTPUT: Return ONLY JSON matching the supplied schema. Include a concise
image_summary based only on visible pixels. Every entity needs name, category,
panel_id (or "not_found"), verbatim_text, visible_cue, value_kind and
confidence between 0 and 1. Do not fabricate missing fields."""

SCHEMATIC_READER_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "figure_type": {"type": "string"},
        "image_summary": {"type": "string", "description": "Brief description based only on visible image pixels."},
        "image_quality": {
            "type": "object",
            "properties": {
                "readable": {"type": "boolean"},
                "unreadable_regions": {"type": "array", "items": {"type": "string"}},
            },
        },
        "stages": {
            "type": "array",
            "items": {"type": "object", "properties": {
                "stage_id": {"type": "string"},
                "title": {"type": "string"},
                "figure": {"type": "string", "description": "Exact burned-in FIG label for this region."},
            }},
        },
        "panels": {
            "type": "array",
            "items": {"type": "object", "properties": {
                "panel_id": {"type": "string"},
                "verbatim_text": {"type": "string"},
                "meaning": {"type": "string"},
                "category": {"type": "string"},
                "value_kind": {"type": "string", "enum": ["printed", "schematic", "measured"]},
                "confidence": {"type": "number"},
                "figure": {"type": "string", "description": "Exact burned-in FIG label for this region."},
            }, "required": ["panel_id", "verbatim_text", "confidence", "figure"]},
        },
        "entities": {
            "type": "array",
            "items": {"type": "object", "properties": {
                "category": {"type": "string"},
                "name": {"type": "string"},
                "value": {"type": "string"},
                "unit": {"type": "string"},
                "panel_id": {"type": "string"},
                "verbatim_text": {"type": "string"},
                "visible_cue": {"type": "string"},
                "value_kind": {"type": "string", "enum": ["printed", "schematic", "measured"]},
                "confidence": {"type": "number"},
                "synonyms": {"type": "array", "items": {"type": "string"}},
                "figure": {"type": "string", "description": "Exact burned-in FIG label for this entity; never leave blank."},
            }, "required": ["category", "name", "panel_id", "verbatim_text", "visible_cue", "value_kind", "confidence", "figure"]},
        },
        "relationships": {
            "type": "array",
            "items": {"type": "object", "properties": {
                "source": {"type": "string"},
                "target": {"type": "string"},
                "relation": {"type": "string", "enum": ["causes", "feeds_back_to", "calibrates", "constrains", "measures", "selects", "drives"]},
                "panel_id": {"type": "string"},
                "visible_cue": {"type": "string"},
                "confidence": {"type": "number"},
                "figure": {"type": "string", "description": "Exact burned-in FIG label for this relationship."},
            }, "required": ["source", "target", "relation", "panel_id", "visible_cue", "confidence", "figure"]},
        },
    },
    "required": ["figure_type", "image_summary", "panels", "entities", "relationships"],
}


def _model_has_vision(tag: str) -> bool:
    """Return whether an Ollama model family accepts image inputs.

    Qwen4-35B-A3B is treated as natively multimodal. Other recognised
    vision-capable families include Qwen-VL, InternVL, LLaVA, MiniCPM-V,
    Moondream, Gemma 3 and Mistral Small 3.2. This is a model-family gate;
    actual support still depends on the installed Ollama/model build.
    """
    t = str(tag or "").lower().strip()
    return any(token in t for token in (
        "qwen4",                       # native multimodal Qwen4 family
        "qwen2.5vl", "qwen2.5-vl", "qwen3-vl",
        "internvl", "llava", "minicpm-v", "moondream",
        "gemma3", "mistral-small3.2",
    ))


def _figure_label_from_caption(caption: str, index: int) -> str:
    m = re.search(r"\b(?:figure|fig\.?)[\s._-]*(\d+[a-z]?)\b", str(caption or ""), re.I)
    return f"Figure {m.group(1)}" if m else (str(caption).strip() or f"Figure {index + 1}")


def stitch_images_for_pass0(
    images: List["Image.Image"], labels: List[str], target_height: int = 900,
    padding: int = 34, label_font_size: int = 34,
) -> Optional["Image.Image"]:
    """Build a labeled grid composite for unified Pass-0 reading (2–4 images).

    Source images are never mutated. Aspect ratios are preserved, each image is
    fitted to a common height, and explicit figure labels are rendered into a
    dedicated header strip above each source image so labels do not cover data.
    """
    valid = [im for im in (images or []) if im is not None and hasattr(im, "size")]
    if not valid:
        return None
    if len(valid) > 4:
        raise ValueError("Composite Pass 0 supports at most four source images.")

    try:
        from PIL import ImageDraw, ImageFont
    except Exception as exc:
        raise RuntimeError(f"Pillow drawing support is unavailable: {exc}")

    resampling = getattr(Image, "Resampling", Image).LANCZOS
    resized = []
    for im in valid:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if w <= 0 or h <= 0:
            continue
        new_w = max(1, int(round(w * (target_height / float(h)))))
        resized.append(rgb.resize((new_w, target_height), resampling))
    if not resized:
        return None

    n = len(resized)
    cols = 1 if n == 1 else 2
    rows = int(math.ceil(n / float(cols)))
    cell_w = max(im.width for im in resized)
    header_h = max(66, int(label_font_size * 1.8))
    cell_h = header_h + target_height
    canvas_w = cols * cell_w + (cols + 1) * padding
    canvas_h = rows * cell_h + (rows + 1) * padding
    canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", label_font_size)
    except Exception:
        try:
            font = ImageFont.truetype("arial.ttf", label_font_size)
        except Exception:
            font = ImageFont.load_default()

    for i, im in enumerate(resized):
        r, c = divmod(i, cols)
        x = padding + c * (cell_w + padding)
        y = padding + r * (cell_h + padding)
        raw_label = labels[i] if i < len(labels) and str(labels[i]).strip() else f"Image {i + 1}"
        label = f"FIG {i + 1}: {str(raw_label).strip()}"
        label_font = font
        try:
            font_size = label_font_size
            while font_size > 14 and draw.textbbox((0, 0), label, font=label_font)[2] > cell_w - 30:
                font_size -= 2
                try:
                    label_font = ImageFont.truetype("DejaVuSans-Bold.ttf", font_size)
                except Exception:
                    label_font = ImageFont.truetype("arial.ttf", font_size)
        except Exception:
            pass
        draw.rounded_rectangle((x, y, x + cell_w, y + header_h - 6), radius=8,
                               fill=(255, 255, 255), outline=(220, 38, 38), width=3)
        draw.text((x + 14, y + 10), label, fill=(190, 25, 25), font=label_font)
        # Align images to the left edge of their cell; unused width remains blank.
        canvas.paste(im, (x, y + header_h))
    return canvas


def _make_overlapping_tiles(img: "Image.Image", grid: int = 2, overlap: float = 0.12) -> List["Image.Image"]:
    """Return 2×2 overlapping crops from the original-resolution PIL image."""
    if img is None or not hasattr(img, "size"):
        return []
    W, H = img.size
    if W < 2 or H < 2:
        return []
    tiles: List[Image.Image] = []
    for r in range(grid):
        for c in range(grid):
            x0 = int(c * W / grid)
            y0 = int(r * H / grid)
            x1 = int((c + 1) * W / grid)
            y1 = int((r + 1) * H / grid)
            ox = int((x1 - x0) * overlap)
            oy = int((y1 - y0) * overlap)
            crop = img.crop((max(0, x0 - ox), max(0, y0 - oy), min(W, x1 + ox), min(H, y1 + oy)))
            tiles.append(crop)
    return tiles


def _resize_pil_for_vlm(img: "Image.Image", max_side: int = 2048) -> "Image.Image":
    out = img.copy()
    if max_side and max(out.size) > max_side:
        out.thumbnail((max_side, max_side), getattr(Image, "Resampling", Image).LANCZOS)
    if out.mode not in ("RGB", "RGBA"):
        out = out.convert("RGB")
    return out


def _image_fingerprint(img: "Image.Image") -> str:
    try:
        digest = hashlib.sha256()
        digest.update(str(img.size).encode("utf-8"))
        digest.update(str(img.mode).encode("utf-8"))
        digest.update(img.convert("RGB").tobytes())
        return digest.hexdigest()[:20]
    except Exception:
        return hashlib.sha256(repr(img).encode("utf-8")).hexdigest()[:20]


def validate_schematic_reading(raw: Dict[str, Any], figure_label: str,
                               min_confidence: float = 0.35) -> Dict[str, Any]:
    """Keep only panel/entity/relationship records with visible evidence."""
    raw = raw if isinstance(raw, dict) else {}
    out: Dict[str, Any] = {
        "figure_label": figure_label,
        "figure_type": str(raw.get("figure_type", "other")),
        "image_summary": str(raw.get("image_summary", "")).strip(),
        "image_quality": raw.get("image_quality", {}) if isinstance(raw.get("image_quality", {}), dict) else {},
        "stages": [], "panels": [], "entities": [], "relationships": [],
    }
    for stage in raw.get("stages", []) or []:
        if isinstance(stage, dict) and (stage.get("stage_id") or stage.get("title")):
            out["stages"].append({"stage_id": str(stage.get("stage_id", "")), "title": str(stage.get("title", "")),
                                 "figure": str(stage.get("figure", figure_label)).strip() or figure_label})
    for panel in raw.get("panels", []) or []:
        if not isinstance(panel, dict):
            continue
        try:
            conf = float(np.clip(float(panel.get("confidence", 0)), 0, 1))
        except Exception:
            conf = 0.0
        text = str(panel.get("verbatim_text", "")).strip()
        if conf < min_confidence or not text:
            continue
        out["panels"].append({
            "panel_id": str(panel.get("panel_id", "not_found")),
            "verbatim_text": text,
            "meaning": str(panel.get("meaning", "")),
            "category": str(panel.get("category", "")),
            "value_kind": str(panel.get("value_kind", "printed")),
            "confidence": conf,
            "figure": str(panel.get("figure", figure_label)).strip() or figure_label,
        })
    for entity in raw.get("entities", []) or []:
        if not isinstance(entity, dict):
            continue
        name = str(entity.get("name", "")).strip()
        if name.lower() in {"", "not_found", "n/a", "unknown", "none"}:
            continue
        try:
            conf = float(np.clip(float(entity.get("confidence", 0)), 0, 1))
        except Exception:
            conf = 0.0
        verbatim = str(entity.get("verbatim_text", "")).strip()
        cue = str(entity.get("visible_cue", "")).strip()
        if conf < min_confidence or not (verbatim or cue):
            continue
        value_kind = str(entity.get("value_kind", "printed")).lower()
        if value_kind not in {"printed", "schematic", "measured"}:
            value_kind = "printed"
        out["entities"].append({
            "category": str(entity.get("category", "general")).strip().lower(),
            "name": name,
            "value": str(entity.get("value", "")).strip(),
            "unit": str(entity.get("unit", "")).strip(),
            "panel_id": str(entity.get("panel_id", "not_found")).strip(),
            "verbatim_text": verbatim,
            "visible_cue": cue,
            "value_kind": value_kind,
            "confidence": conf,
            "synonyms": [str(x).strip() for x in (entity.get("synonyms", []) or []) if str(x).strip()],
            "figure": str(entity.get("figure", figure_label)).strip() or figure_label,
        })
    allowed_relations = {"causes", "feeds_back_to", "calibrates", "constrains", "measures", "selects", "drives"}
    for rel in raw.get("relationships", []) or []:
        if not isinstance(rel, dict):
            continue
        source, target = str(rel.get("source", "")).strip(), str(rel.get("target", "")).strip()
        relation = str(rel.get("relation", "")).strip().lower()
        cue = str(rel.get("visible_cue", "")).strip()
        try:
            conf = float(np.clip(float(rel.get("confidence", 0)), 0, 1))
        except Exception:
            conf = 0.0
        if source and target and relation in allowed_relations and cue and conf >= min_confidence:
            out["relationships"].append({
                "source": source, "target": target, "relation": relation,
                "panel_id": str(rel.get("panel_id", "not_found")),
                "visible_cue": cue, "confidence": conf,
                "figure": str(rel.get("figure", figure_label)).strip() or figure_label,
            })
    return out


def _schematic_slug(value: str) -> str:
    text_value = str(value or "").strip().lower()
    text_value = text_value.replace("Δ", "delta_").replace("∇", "gradient_").replace("α", "alpha").replace("μ", "mu")
    return re.sub(r"[^a-z0-9]+", "_", text_value).strip("_") or "image_observation"


def merge_schematic_into_parsed(schematic_readings: List[Dict[str, Any]],
                                parsed: Optional[Dict[str, Any]], ontology: Any,
                                resolver: Any = None) -> Dict[str, Any]:
    """Join image-grounded entities/edges to the query analysis and ontology hooks.

    Direct ontology synonym matching is preferred. AdvancedConceptResolver is
    used as a high-threshold semantic fallback if supplied/available. Unmatched
    image concepts become explicitly provenance-tagged session concepts.
    """
    merged = dict(parsed or {})
    explicit = list(merged.get("explicitly_mentioned", []) or [])
    new_concepts = list(merged.get("new_concepts", []) or [])
    new_relationships = list(merged.get("new_relationships", []) or [])
    observations = list(merged.get("visual_observations", []) or [])
    visual_relationships = list(merged.get("visual_relationships", []) or [])
    slug_to_canonical: Dict[str, str] = {}
    added_new: Dict[str, Dict[str, Any]] = {}

    if resolver is None:
        try:
            resolver = AdvancedConceptResolver(ontology, load_embedding_model())
            resolver.similarity_threshold = 0.90
        except Exception:
            resolver = None

    def resolve_or_add(label: str, category: str, definition: str,
                       synonyms: Optional[List[str]] = None) -> str:
        label = str(label or "").strip()
        if not label:
            return ""
        canonical = None
        try:
            canonical = ontology.resolve_concept(label)
        except Exception:
            canonical = None
        if not canonical and resolver is not None:
            try:
                canonical = resolver.resolve(label, context=definition, use_embedding=True)
            except Exception:
                canonical = None
        if canonical:
            return str(canonical)
        slug = _schematic_slug(label)
        if slug not in ontology.concepts and slug not in added_new:
            category_map = {
                "alloys_materials": "material", "material": "material",
                "laser_and_beam": "parameter", "process_parameters": "parameter",
                "interaction_physics": "phenomenon", "melt_pool": "phenomenon",
                "microstructure": "microstructure", "characterization": "method",
                "modeling": "method", "calibration": "method",
                "uncertainty": "property", "parameter": "parameter",
                "method": "method", "process": "process",
            }
            concept_type = category_map.get(str(category or "").lower(), "general")
            added_new[slug] = {
                "name": slug,
                "type": concept_type,
                "definition": definition or f"Image-grounded concept: {label}",
                "synonyms": list(dict.fromkeys([label.lower()] + [str(x).lower() for x in (synonyms or []) if str(x).strip()])),
            }
        return slug

    for reading in schematic_readings or []:
        if not isinstance(reading, dict):
            continue
        figure = str(reading.get("figure_label", "Figure not specified"))
        for ent in reading.get("entities", []) or []:
            if not isinstance(ent, dict):
                continue
            label = str(ent.get("name", "")).strip()
            if not label:
                continue
            panel_id = str(ent.get("panel_id", "not_found"))
            verbatim = str(ent.get("verbatim_text", "")).strip()
            cue = str(ent.get("visible_cue", "")).strip()
            evidence = "; ".join(x for x in [verbatim, cue] if x)
            definition = f"Visible in {figure}, panel {panel_id}. {evidence} Value kind: {ent.get('value_kind', 'printed')}."
            canonical = resolve_or_add(label, str(ent.get("category", "general")), definition, ent.get("synonyms", []))
            if not canonical:
                continue
            explicit.append(canonical)
            observations.append({
                "name": canonical,
                "display_name": label,
                "figure": figure,
                "image_index": int(reading.get("image_index", -1)),
                "image_id": str(reading.get("image_id", "")),
                "figure_concept_id": f"{int(reading.get('image_index', -1))}::{_schematic_slug(canonical)}",
                "panel_id": panel_id,
                "visual_evidence": evidence,
                "verbatim_text": verbatim,
                "visible_cue": cue,
                "value": str(ent.get("value", "")),
                "unit": str(ent.get("unit", "")),
                "value_kind": str(ent.get("value_kind", "printed")),
                "category": str(ent.get("category", "general")),
                "confidence": float(np.clip(float(ent.get("confidence", 0.5)), 0, 1)),
                "provenance": "VLM Pass 0 — visible pixels",
            })
        relation_map = {
            "causes": "CAUSES", "feeds_back_to": "CORRECTS", "calibrates": "CORRECTS",
            "constrains": "CONSTRAINS", "measures": "IDENTIFIES", "selects": "SELECTS",
            "drives": "DRIVES",
        }
        for rel in reading.get("relationships", []) or []:
            if not isinstance(rel, dict):
                continue
            src_label, tgt_label = str(rel.get("source", "")).strip(), str(rel.get("target", "")).strip()
            if not src_label or not tgt_label:
                continue
            cue = str(rel.get("visible_cue", "")).strip()
            conf = float(np.clip(float(rel.get("confidence", 0.5)), 0, 1))
            src = resolve_or_add(src_label, "general", f"Relationship endpoint visible in {figure}: {cue}")
            tgt = resolve_or_add(tgt_label, "general", f"Relationship endpoint visible in {figure}: {cue}")
            rel_type = str(rel.get("relation", "influences")).lower()
            mapped = relation_map.get(rel_type, "INFLUENCES")
            if src and tgt:
                explicit.extend([src, tgt])
                new_relationships.append([src, mapped, tgt, str(conf)])
                visual_relationships.append({
                    "source": src, "target": tgt, "relation": rel_type,
                    "figure": figure, "panel_id": str(rel.get("panel_id", "not_found")),
                    "evidence": cue, "confidence": conf,
                    "provenance": "VLM Pass 0 — visible connector/arrow",
                })

    for item in added_new.values():
        if not any(str(x.get("name", "")).lower() == item["name"] for x in new_concepts if isinstance(x, dict)):
            new_concepts.append(item)
    # De-duplicate concept names while preserving stable order.
    explicit_out, seen = [], set()
    for item in explicit:
        value = str(item).strip()
        if value and value not in seen:
            explicit_out.append(value)
            seen.add(value)
    # De-duplicate visual relationships by endpoints/relation/figure.
    rel_out, rel_seen = [], set()
    for rel in visual_relationships:
        if not isinstance(rel, dict):
            continue
        key = (str(rel.get("source")), str(rel.get("target")), str(rel.get("relation")), str(rel.get("figure")))
        if key not in rel_seen:
            rel_out.append(rel)
            rel_seen.add(key)
    # Keep one strongest-confidence ontology mutation per relationship triple.
    new_rel_best: Dict[Tuple[str, str, str], List[str]] = {}
    for rel_item in new_relationships:
        if not isinstance(rel_item, (list, tuple)) or len(rel_item) < 3:
            continue
        key = (str(rel_item[0]), str(rel_item[1]).upper(), str(rel_item[2]))
        try:
            confidence = float(rel_item[3]) if len(rel_item) > 3 else 0.5
        except Exception:
            confidence = 0.5
        previous = new_rel_best.get(key)
        if previous is None or confidence > float(previous[3]):
            new_rel_best[key] = [key[0], key[1], key[2], str(confidence)]
    merged["explicitly_mentioned"] = explicit_out
    merged["new_concepts"] = new_concepts
    merged["new_relationships"] = list(new_rel_best.values())
    merged["visual_observations"] = observations
    merged["visual_relationships"] = rel_out
    merged["schematic_reading"] = schematic_readings or []
    merged["visual_concepts_merged"] = len({str(x.get("name", "")) for x in observations if isinstance(x, dict) and x.get("name")})
    return merged


def _combine_schematic_readings(readings: List[Dict[str, Any]]) -> Dict[str, Any]:
    combined = {"figure_type": "multi-figure schematic analysis", "stages": [], "panels": [], "entities": [], "relationships": [], "readings": readings or []}
    for reading in readings or []:
        if not isinstance(reading, dict):
            continue
        for key in ("stages", "panels", "entities", "relationships"):
            combined[key].extend(reading.get(key, []) or [])
    return combined


class OllamaVLMQueryAnalyzer(LLMQueryAnalyzer):
    """Vision-Language analyzer backed by a local Ollama server.
    Supports Qwen4, InternVL, Qwen-VL, and other multimodal models pulled via
    `ollama pull`. Accepts arbitrary uploaded images without Config A-F names.
    Config attribution is an explicit optional mode; generic image analysis is
    the default.
    """
    def __init__(self, model_tag: str, max_images: int = 6, num_ctx: int = 16384,
                 analysis_mode: str = "generic"):
        self.model_tag = model_tag
        self.max_images = max_images
        self.analysis_mode = "config" if str(analysis_mode).lower().startswith("config") else "generic"
        # Ollama's default `num_ctx` is 4096, which is too small for
        # multi-figure prompts (6 figures + captions + LaTeX routinely
        # exceed 12k tokens).  16384 fits most 6-figure prompts; raise to
        # 32768 if context-overflow warnings still appear (uses more
        # VRAM).  Tunable live from the sidebar without editing code.
        self.num_ctx = num_ctx
        self._pending_new_concepts: List[Any] = []
        self._pending_new_relationships: List[Any] = []

    def is_available(self) -> bool:
        if not OLLAMA_AVAILABLE:
            return False
        return _ollama_has_model(self.model_tag)

    # ==================================================================
    # v6.3.12: TWO-PASS VLM ANALYSIS
    # ------------------------------------------------------------------
    # Each pass has ONE job, pinned sampling, and its own tight schema.
    # The passes share image payloads (for vision-capable models) + manifest but cannot compete for attention.
    # ==================================================================

    @staticmethod
    def _image_set_hash(image_b64: List[str]) -> str:
        """SHA-256 hash of the image set for caching (first 16 hex chars)."""
        return hashlib.sha256("|".join(image_b64).encode()).hexdigest()[:16]

    def _call_vlm_pass(
        self,
        client,
        system_prompt: str,
        user_text: str,
        image_b64: List[str],
        schema: Any,
        model_tag: Optional[str] = None,
    ) -> str:
        """Single VLM call with image-shedding retry + older-SDK fallback.

        Encapsulates the retry logic that was inline in the old single-pass
        ``analyze_query``.  Both passes (concepts + models) reuse this helper.
        Uses ``_VLM_PINNED_OPTIONS`` (temperature=0, seed=42) for determinism.
        """
        surviving_imgs: List[str] = list(image_b64)
        model_to_use = model_tag or self.model_tag
        # Rebuild the message each iteration in case images were shed.
        while True:
            message: Dict[str, Any] = {"role": "user", "content": user_text}
            if surviving_imgs:
                message["images"] = surviving_imgs

            opts = dict(_VLM_PINNED_OPTIONS)
            opts["num_ctx"] = self.num_ctx

            try:
                response = client.chat(
                    model=model_to_use,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        message,
                    ],
                    options=opts,
                    keep_alive="10m",
                    format=schema,
                )
                return _ollama_content(response)
            except TypeError:
                # Older ollama SDK (<0.4) doesn't accept a dict for `format`.
                # Fall back to plain "json" mode.
                try:
                    response = client.chat(
                        model=model_to_use,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            message,
                        ],
                        options=opts,
                        keep_alive="10m",
                        format="json",
                    )
                    return _ollama_content(response)
                except Exception as e:
                    if not self._maybe_shed_image(e, surviving_imgs):
                        raise
                    continue
            except Exception as e:
                if not self._maybe_shed_image(e, surviving_imgs):
                    raise
                continue

    def _maybe_shed_image(
        self, error: Exception, surviving_imgs: List[str]
    ) -> bool:
        """If the error is a context-window overflow, shed one image.

        Returns True if an image was shed (caller should retry); False if
        the error is unrecoverable or only one image remains.
        """
        err_str = str(error).lower()
        is_ctx_err = any(
            k in err_str
            for k in (
                "context window", "context length", "num_ctx",
                "too many tokens", "exceed", "maximum context",
            )
        )
        if is_ctx_err and len(surviving_imgs) > 1:
            surviving_imgs.pop()
            st.warning(
                f"⚠️ Context window ({self.num_ctx} tokens) exceeded; "
                f"shedding one figure and retrying. "
                f"To keep all figures, raise `num_ctx` in the sidebar."
            )
            return True
        return False

    def _select_pass0_vision_model(self) -> Optional[str]:
        """Use the selected tag if vision-capable; otherwise auto-route to a pulled VL model."""
        override = st.session_state.get("vlm_pass0_model", "Automatic")
        if override and override != "Automatic":
            if _ollama_has_model(override) and _model_has_vision(override):
                return override
            st.warning(f"Pass 0 override `{override}` is not a pulled, recognised vision model; trying automatic routing.")
        if _model_has_vision(self.model_tag) and _ollama_has_model(self.model_tag):
            return self.model_tag
        info = _check_ollama_available()
        if not info.get("running"):
            return None
        pulled = {str(k).lower(): str(k) for k in (info.get("models", {}) or {}).keys()}
        priority = [
            "qwen4:35b-a3b",      # native vision encoder; preferred schematic reader
            "qwen3-vl:32b", "qwen3-vl:30b",
            "qwen2.5vl:7b", "qwen3-vl:4b", "qwen2.5vl:3b", "qwen3-vl:2b",
            "blaifa/internvl3_5:8b", "llava:latest", "minicpm-v:latest", "gemma3:latest",
        ]
        for candidate in priority:
            if candidate in pulled:
                return pulled[candidate]
        for key, original in pulled.items():
            if _model_has_vision(key):
                return original
        return None

    def _run_schematic_pass0_composite(
        self, client: Any, image_inputs: List["Image.Image"],
        image_captions: List[str], vision_tag: str,
    ) -> List[Dict[str, Any]]:
        """Read 2–4 figures in one labeled composite pass and split evidence by label.

        If the model fails to return usable per-region attribution, transparently
        fall back to the existing per-image reader rather than misassign evidence.
        """
        min_confidence = float(np.clip(float(st.session_state.get("vlm_pass0_min_confidence", 0.35)), 0.0, 1.0))
        max_side = max(2048, int(st.session_state.get("vlm_pass0_max_side", 2048)))
        labels = []
        figure_labels = []
        for i in range(len(image_inputs)):
            caption = str(image_captions[i] if i < len(image_captions) else "").strip()
            caption = re.sub(r"^(?:figure|fig\.?)[\s._-]*\d+[a-z]?\s*[:._-]?\s*", "", caption, flags=re.I)
            caption = caption or f"Image {i + 1}"
            labels.append(caption)
            figure_labels.append(f"FIG {i + 1}: {caption}")

        try:
            composite = stitch_images_for_pass0(image_inputs, labels)
            if composite is None:
                raise ValueError("No valid images were available to stitch.")
            st.session_state["last_pass0_composite"] = composite
            st.session_state["last_pass0_composite_labels"] = figure_labels
            st.session_state["last_pass0_composite_mode"] = True
            st.caption(
                f"🧩 Unified Pass 0: {len(image_inputs)} source figures stitched into one labeled canvas. "
                "The VLM receives one composite image and returns figure-attributed JSON."
            )
            # Keep the composite sufficiently large for small scientific labels.
            composite_b64 = _pil_to_b64(composite, max_side=max_side)
            user_text = (
                "The supplied pixels are ONE composite canvas containing "
                f"{len(image_inputs)} separate scientific figures. The exact region labels are: "
                + "; ".join(figure_labels) + ".\n"
                "Analyze every labeled region independently in this single pass. "
                "For every stage, panel, entity and relationship, set its figure field "
                "to the exact corresponding full label shown in the red header. "
                "Do not combine evidence across figures. If attribution is uncertain, "
                "use figure='UNASSIGNED'. The red header is bookkeeping only, not scientific evidence. "
                "Read the actual scientific pixels: transcribe small labels, symbols, axes, "
                "units and numerical values exactly; distinguish schematic from measured values; "
                "report only visibly supported arrows and relationships. Return the complete "
                "schema JSON in one response."
            )
            raw_response = self._call_vlm_pass(
                client, SCHEMATIC_READER_SYSTEM, user_text, [composite_b64],
                SCHEMATIC_READER_SCHEMA, model_tag=vision_tag,
            )
            parsed = extract_json_from_vlm(raw_response) or {}
            if not isinstance(parsed, dict):
                parsed = {}

            def _region_index(value: Any) -> Optional[int]:
                txt = str(value or "").strip()
                if not txt or txt.upper() == "UNASSIGNED":
                    return None
                # Prefer explicit FIG/Figure number in the model's attribution.
                match = re.search(r"\b(?:FIG(?:URE)?)[ ._-]*(\d+)\b", txt, re.I)
                if match:
                    idx = int(match.group(1)) - 1
                    return idx if 0 <= idx < len(figure_labels) else None
                # Exact/contained label matching is a safe secondary route.
                low = txt.casefold()
                for j, full in enumerate(figure_labels):
                    if low == full.casefold() or full.casefold() in low or labels[j].casefold() == low:
                        return j
                return None

            collection_keys = ("stages", "panels", "entities", "relationships")
            grouped = {i: {k: [] for k in collection_keys} for i in range(len(image_inputs))}
            unassigned = {k: [] for k in collection_keys}
            for key in collection_keys:
                for item in parsed.get(key, []) or []:
                    if not isinstance(item, dict):
                        continue
                    idx = _region_index(item.get("figure", ""))
                    (grouped[idx][key] if idx is not None else unassigned[key]).append(item)

            # Validate each figure independently so the downstream merge keeps
            # source figure identity and image_index even though inference was joint.
            readings = []
            for idx, figure_label in enumerate(figure_labels):
                raw_for_figure = {
                    "figure_type": parsed.get("figure_type", "multi-figure composite"),
                    "image_summary": parsed.get("image_summary", ""),
                    "image_quality": parsed.get("image_quality", {}),
                    **grouped[idx],
                }
                validated = validate_schematic_reading(raw_for_figure, figure_label, min_confidence)
                validated.update({
                    "figure_label": figure_label, "image_index": idx,
                    "image_id": f"Uploaded image {idx + 1}",
                    "reader_model": vision_tag,
                    "image_hash": _image_fingerprint(image_inputs[idx]),
                    "composite_pass": True,
                })
                readings.append(validated)

            assigned_count = sum(len(r.get("entities", [])) + len(r.get("panels", [])) for r in readings)
            unassigned_count = sum(len(v) for v in unassigned.values())
            if assigned_count == 0 and unassigned_count > 0:
                st.warning(
                    "The composite response did not reliably attribute extracted records to figure labels. "
                    "Falling back to independent per-image reading to protect provenance."
                )
                st.session_state["last_pass0_composite_fallback"] = True
                return self._run_schematic_pass0_sequential(image_inputs, image_captions, vision_tag, client)

            debug_record = {
                "figure_label": "COMPOSITE — " + ", ".join(figure_labels),
                "image_id": "Composite image",
                "reader_model": vision_tag,
                "cached": False,
                "composite": True,
                "source_figure_count": len(image_inputs),
                "image_summary": str(parsed.get("image_summary", "")),
                "figure_type": str(parsed.get("figure_type", "multi-figure composite")),
                "panels": [x for r in readings for x in r.get("panels", [])],
                "entities": [x for r in readings for x in r.get("entities", [])],
                "relationships": [x for r in readings for x in r.get("relationships", [])],
                "unassigned_records": unassigned,
                "raw_response": str(raw_response)[:80000],
                "error": "",
            }
            st.session_state["last_vlm_pass0_debug"] = [debug_record]
            st.session_state["last_vlm_pass0_reader_model"] = vision_tag
            st.session_state["last_vlm_pass0_confidence_floor"] = min_confidence
            st.session_state["last_pass0_composite_fallback"] = False
            return readings
        except Exception as exc:
            st.session_state["last_pass0_composite_error"] = f"{type(exc).__name__}: {exc}"
            st.warning(f"Composite Pass 0 failed ({type(exc).__name__}: {exc}); falling back to per-image reading.")
            st.session_state["last_pass0_composite_fallback"] = True
            return self._run_schematic_pass0_sequential(image_inputs, image_captions, vision_tag, client)

    def _run_schematic_pass0_sequential(
        self, image_inputs: List["Image.Image"], image_captions: List[str],
        vision_tag: str, client: Any,
    ) -> List[Dict[str, Any]]:
        """Compatibility fallback using the original independent-image reader."""
        # Re-enter the original implementation through its internal loop path.
        return self._run_schematic_pass0_original(client, image_inputs, image_captions, vision_tag)

    def _run_schematic_pass0(
        self, client: Any, image_inputs: List["Image.Image"], image_captions: List[str], vision_tag: str
    ) -> List[Dict[str, Any]]:
        """Use one stitched attention pass for 2–4 figures; sequential above four."""
        st.session_state["last_pass0_composite"] = None
        st.session_state["last_pass0_composite_labels"] = []
        st.session_state["last_pass0_composite_mode"] = False
        if 2 <= len(image_inputs) <= 4:
            return self._run_schematic_pass0_composite(client, image_inputs, image_captions, vision_tag)
        return self._run_schematic_pass0_original(client, image_inputs, image_captions, vision_tag)

    def _run_schematic_pass0_original(
        self, client: Any, image_inputs: List["Image.Image"], image_captions: List[str], vision_tag: str
    ) -> List[Dict[str, Any]]:
        """Original sequential per-image reader retained as a fallback.

        Raw model responses are kept separately in session state for optional
        debugging. Validated readings remain clean and provenance-tagged for
        ontology expansion and downstream visualisation.
        """
        readings: List[Dict[str, Any]] = []
        debug_records: List[Dict[str, Any]] = []
        max_side = int(st.session_state.get("vlm_pass0_max_side", 2048))
        min_confidence = float(st.session_state.get("vlm_pass0_min_confidence", 0.35))
        min_confidence = float(np.clip(min_confidence, 0.0, 1.0))
        use_tiles = bool(st.session_state.get("vlm_pass0_use_tiles", True))

        for idx, img in enumerate(image_inputs):
            # Keep a human-readable provenance label, but never feed the caption
            # or filename to the VLM as evidence. The model sees only neutral IDs.
            caption = image_captions[idx] if idx < len(image_captions) else ""
            figure_label = _figure_label_from_caption(caption, idx)
            image_id = f"Uploaded image {idx + 1}"
            image_hash = _image_fingerprint(img)
            cache_key = (
                f"vlm_pass0_v76_generic_{image_hash}_{vision_tag}_"
                f"{max_side}_{int(use_tiles)}_{min_confidence:.2f}"
            )
            cached = st.session_state.get(cache_key)
            if isinstance(cached, dict) and cached.get("entities") is not None:
                # Copy cached data and bind provenance to THIS upload slot. A cached
                # image may previously have been analysed under another caption/order.
                cached_reading = dict(cached)
                cached_reading["figure_label"] = figure_label
                cached_reading["image_index"] = idx
                cached_reading["image_id"] = image_id
                readings.append(cached_reading)
                debug_records.append({
                    "figure_label": figure_label,
                    "image_id": image_id,
                    "reader_model": cached.get("reader_model", vision_tag),
                    "cached": True,
                    "image_summary": cached.get("image_summary", ""),
                    "figure_type": cached.get("figure_type", "other"),
                    "panels": cached.get("panels", []),
                    "entities": cached.get("entities", []),
                    "relationships": cached.get("relationships", []),
                    "raw_response": "Cached validated reading; original raw response is not retained.",
                    "error": "",
                })
                continue

            raw_response = ""
            raw_retry = ""
            try:
                full_b64 = _pil_to_b64(img, max_side=max_side)
                tiles = _make_overlapping_tiles(img) if use_tiles else []
                tile_b64 = [_pil_to_b64(tile, max_side=max_side) for tile in tiles]
                all_images = [full_b64] + tile_b64
                user_text = (
                    f"Bookkeeping identifier: {image_id}. This identifier is NOT image evidence. "
                    "Read the supplied pixels as a standalone scientific/technical image. "
                    "Image 1 is the full original image. Subsequent images, if present, are "
                    "overlapping zoomed quadrants of that same image. Use the full image for "
                    "overall layout and connectors, and the tiles for small printed labels, "
                    "symbols, numbers, units and axis bins. Do not infer content from the image "
                    "identifier, filename, caption, user query or manuscript text. Do not assume "
                    "Config A-F, a fixed panel vocabulary, a specific figure number or a "
                    "predefined experimental setup. Identify only labels and regions that are "
                    "actually visible. Enumerate each distinct beam-profile shape separately; "
                    "transcribe printed axis bins/thresholds/ranges and units exactly; extract "
                    "visible element symbols individually. Report arrows/relationships only "
                    "where visible connectors support them. Return image_summary, figure_type, "
                    "stages, panels, entities and relationships as JSON only."
                )
                raw_response = self._call_vlm_pass(
                    client, SCHEMATIC_READER_SYSTEM, user_text, all_images,
                    SCHEMATIC_READER_SCHEMA, model_tag=vision_tag,
                )
                parsed = extract_json_from_vlm(raw_response) or {}
                validated = validate_schematic_reading(
                    parsed, figure_label, min_confidence=min_confidence
                )
                readable = bool(validated.get("image_quality", {}).get("readable", True))

                # Re-read zoomed tiles if small labels/panels were not recovered.
                if use_tiles and (not readable or len(validated["panels"]) < 8):
                    retry_text = (
                        f"Second pixel reading of zoomed quadrants from {image_id}. "
                        "These crops are parts of one image, not separate figures. "
                        "Prioritise exact visible text, panel IDs, small printed values, "
                        "axis ticks, units, element symbols and graphical labels. "
                        "Do not use captions, filenames, user query or outside knowledge. "
                        "Do not infer missing values or Config A-F assignments. Return "
                        "image_summary, panels, entities and arrow-supported relationships "
                        "as JSON only."
                    )
                    raw_retry = self._call_vlm_pass(
                        client, SCHEMATIC_READER_SYSTEM, retry_text, tile_b64,
                        SCHEMATIC_READER_SCHEMA, model_tag=vision_tag,
                    )
                    retry = validate_schematic_reading(
                        extract_json_from_vlm(raw_retry) or {},
                        figure_label,
                        min_confidence=min_confidence,
                    )
                    for key in ("stages", "panels", "entities", "relationships"):
                        existing = list(validated.get(key, []) or [])
                        seen = {json.dumps(x, sort_keys=True, ensure_ascii=False) for x in existing}
                        for item in retry.get(key, []) or []:
                            signature = json.dumps(item, sort_keys=True, ensure_ascii=False)
                            if signature not in seen:
                                existing.append(item)
                                seen.add(signature)
                        validated[key] = existing
                    if retry.get("image_quality"):
                        validated["image_quality"] = retry["image_quality"]
                    if len(str(retry.get("image_summary", ""))) > len(str(validated.get("image_summary", ""))):
                        validated["image_summary"] = retry.get("image_summary", "")

                # Bind the reading to its own input index and figure label. This
                # avoids loop-variable leakage and stale cache labels in multi-image runs.
                validated["figure_label"] = figure_label
                validated["image_index"] = idx
                validated["image_id"] = image_id
                validated["reader_model"] = vision_tag
                validated["image_hash"] = image_hash
                st.session_state[cache_key] = validated
                readings.append(validated)
                debug_records.append({
                    "figure_label": figure_label,
                    "image_id": image_id,
                    "reader_model": vision_tag,
                    "cached": False,
                    "image_summary": validated.get("image_summary", ""),
                    "figure_type": validated.get("figure_type", "other"),
                    "panels": validated.get("panels", []),
                    "entities": validated.get("entities", []),
                    "relationships": validated.get("relationships", []),
                    "raw_response": str(raw_response)[:60000],
                    "raw_retry_response": str(raw_retry)[:40000],
                    "error": "",
                })
            except Exception as exc:
                error_text = f"{type(exc).__name__}: {exc}"
                st.warning(
                    f"Schematic-reading pass failed for {figure_label} "
                    f"with `{vision_tag}`: {error_text}"
                )
                debug_records.append({
                    "figure_label": figure_label,
                    "image_id": image_id,
                    "reader_model": vision_tag,
                    "cached": False,
                    "image_summary": "",
                    "figure_type": "error",
                    "panels": [],
                    "entities": [],
                    "relationships": [],
                    "raw_response": str(raw_response)[:60000],
                    "raw_retry_response": str(raw_retry)[:40000],
                    "error": error_text,
                })

        st.session_state["last_vlm_pass0_debug"] = debug_records
        st.session_state["last_vlm_pass0_reader_model"] = vision_tag
        st.session_state["last_vlm_pass0_confidence_floor"] = min_confidence
        return readings

    def analyze_query(
        self,
        query: str,
        ontology: Any,
        image_inputs: Any = None,
        image_captions: Any = None,
        latex_text: str = "",
    ) -> "QueryAnalysisResult":
        """Analyse arbitrary images with a pixel-only Pass 0 and generic Pass 1.

        Generic scientific-image analysis is the default and does not require
        Config A-F filenames, figure mappings or configuration manifests. The
        optional Config A-F attribution branch runs only when explicitly selected.
        When Qwen4 is selected, the same native multimodal model reads the pixels
        in Pass 0 and also receives them in the subsequent reasoning pass.
        """
        if not self.is_available():
            fallback_vision = self._select_pass0_vision_model()
            if fallback_vision:
                st.warning(
                    f"Selected reasoning model `{self.model_tag}` is not pulled. "
                    f"Using installed vision model `{fallback_vision}` for the complete analysis instead."
                )
                self.model_tag = fallback_vision
            else:
                st.warning(
                    f"⚠️ Ollama model `{self.model_tag}` not pulled locally and no installed vision model is available. "
                    f"Run `ollama pull {self.model_tag}` or install a vision model such as `ollama pull qwen2.5vl:7b`."
                )
                return FallbackAnalyzer().analyze_query(query, ontology)

        # --- Normalize image inputs -----------------------------------------
        if image_inputs is None:
            image_inputs = []
        if isinstance(image_inputs, Image.Image):
            image_inputs = [image_inputs]
        image_inputs = list(image_inputs)[: self.max_images]

        if image_captions is None:
            image_captions = [f"Figure {i+1}" for i in range(len(image_inputs))]
        image_captions = list(image_captions)[: len(image_inputs)]
        while len(image_captions) < len(image_inputs):
            image_captions.append(f"Figure {len(image_captions)+1}")

        # --- Optional Config A-F attribution context ------------------------
        # Generic image mode deliberately does NOT build configuration
        # signatures/manifests or inject hardcoded per-configuration physics.
        # The pixels are analysed as standalone images; filenames are IDs only.
        figure_file_paths: List[str] = []
        for cap in image_captions:
            if ":" in cap:
                fname = cap.split(":", 1)[1].strip()
            else:
                fname = cap.strip()
            figure_file_paths.append(fname)
        n_figs = len(image_inputs)
        base_physics: Dict[str, Any] = {}
        manifest = ""
        caption_manifest_block = ""
        evidence_cards: List[Dict[str, Any]] = []
        evidence_block = ""
        config_signatures = ""
        if self.analysis_mode == "config":
            base_physics = get_all_config_physics()
            manifest = build_figure_manifest(figure_file_paths, image_captions, base_physics)
            latex_mapping = extract_figure_captions_from_latex(latex_text)
            text_mapping = extract_figure_captions_from_text(latex_text)
            caption_mapping = merge_caption_sources(latex_mapping, text_mapping, figure_file_paths)
            caption_manifest_block = build_caption_manifest_block(
                figure_file_paths, caption_mapping
            ) if figure_file_paths else ""
            config_signatures = build_config_signature_block(base_physics)
            evidence_cards = build_evidence_pool(latex_text)
            evidence_block = format_evidence_cards(evidence_cards)

        # --- Encode images to base64 ----------------------------------------
        image_b64 = [_pil_to_b64(img, max_side=2048) for img in image_inputs]

        # --- v6.3.12: Check per-image-hash cache ----------------------------
        cache_key = (
            f"vlm_two_pass_v76_{self.analysis_mode}_{self._image_set_hash(image_b64)}_{self.model_tag}"
        )
        cached = st.session_state.get(cache_key)
        if cached and cached.get("_result"):
            ec = cached.get("explicitly_mentioned", [])
            visual = cached.get("visual_observations", [])
            md = cached.get("config_descriptions", {})
            cache_is_useful = bool(ec or visual or md)
            if cache_is_useful:
                st.info(f"♻️ Using cached {self.analysis_mode} multimodal result for this image set.")
                # Restore ontology mutations as well as the analysis object;
                # otherwise a cache hit could display visual observations but
                # fail to reapply their concepts/relationships to a fresh expander.
                self._pending_new_concepts = cached.get("new_concepts", []) or []
                self._pending_new_relationships = cached.get("new_relationships", []) or []
                if cached.get("pass0_debug") is not None:
                    st.session_state["last_vlm_pass0_debug"] = cached.get("pass0_debug", []) or []
                return cached["_result"]

        # --- Dedicated Pass 0: schematic reading from pixels only ----------
        try:
            client = ollama.Client(host=OLLAMA_BASE_URL)
        except Exception as exc:
            st.warning(f"Could not initialise the Ollama client: {exc}")
            return FallbackAnalyzer().analyze_query(query, ontology)

        # Qwen4-35B-A3B is natively multimodal. When selected, it can read
        # pixels in Pass 0 and also receive the same image set in Passes 1/2.
        # A separate Pass 0 override remains available for alternative setups.
        try:
            vision_tag = self._select_pass0_vision_model() if image_inputs else None
        except Exception:
            vision_tag = self.model_tag if _model_has_vision(self.model_tag) else None
        schematic_readings: List[Dict[str, Any]] = []
        # Avoid showing stale diagnostics from a previous upload when this run
        # has no usable reader or the current upload set differs.
        st.session_state["last_vlm_pass0_debug"] = []
        if image_inputs and vision_tag:
            with st.spinner(f"🖼️ Pass 0/3: Reading generic uploaded images directly with {vision_tag}…"):
                schematic_readings = self._run_schematic_pass0(client, image_inputs, image_captions, vision_tag)
            n_panels = sum(len(x.get("panels", [])) for x in schematic_readings)
            n_entities = sum(len(x.get("entities", [])) for x in schematic_readings)
            n_relations = sum(len(x.get("relationships", [])) for x in schematic_readings)
            n_summaries = sum(bool(str(x.get("image_summary", "")).strip()) for x in schematic_readings)
            n_processed = len(st.session_state.get("last_vlm_pass0_debug", []) or [])
            # Diagnostic is intentionally computed per reading, not from a
            # name-keyed dictionary: repeated concepts across figures remain visible.
            # A list keyed by upload index prevents duplicate/custom labels from
            # overwriting one another in diagnostics.
            figure_distribution = [
                {"image_index": int(r.get("image_index", i)),
                 "image_id": str(r.get("image_id", f"Uploaded image {i + 1}")),
                 "figure_label": str(r.get("figure_label", f"Figure {i + 1}")),
                 "entities": len(r.get("entities", []) or []),
                 "panels": len(r.get("panels", []) or []),
                 "relationships": len(r.get("relationships", []) or [])}
                for i, r in enumerate(schematic_readings) if isinstance(r, dict)
            ]
            st.session_state["last_vlm_pass0_figure_distribution"] = figure_distribution
            st.caption(
                "Pass 0 entity distribution: " + "; ".join(
                    f"{x['image_id']} / {x['figure_label']}: {x['entities']} entities"
                    for x in figure_distribution
                ) if figure_distribution else "Pass 0 returned no per-image entity records."
            )
            st.caption(
                f"Pass 0/3 ({vision_tag}): {n_summaries} image summaries · "
                f"{n_entities} entities extracted · {n_relations} visible relationships · "
                f"{n_processed} images processed · {n_panels} panels/regions."
            )
            if n_entities == 0 and n_summaries == 0:
                st.warning(
                    f"Pass 0 ran on `{vision_tag}` but returned no validated image summary or entities. "
                    "Open the Pass 0 diagnostics below to inspect raw model output and any errors. "
                    "Confirm that the image preview is correct, keep 2×2 tiles enabled for dense figures, "
                    "and check the Ollama log if image payloads were rejected. The confidence floor "
                    "is currently shown in the sidebar and defaults to 0.35."
                )
            elif n_entities == 0:
                st.info(
                    "Pass 0 produced image summaries but no discrete entities. This may be valid "
                    "for an unlabelled photograph; for a labelled scientific schematic, inspect "
                    "the raw output and validation diagnostics."
                )
            if st.session_state.get("vlm_pass0_debug", False):
                with st.expander("🔍 Pass 0 extracted entities and raw JSON diagnostics", expanded=False):
                    for debug_i, record in enumerate(st.session_state.get("last_vlm_pass0_debug", []) or []):
                        st.markdown(
                            f"**{record.get('figure_label', f'Image {debug_i + 1}')}** "
                            f"— `{record.get('figure_type', 'other')}` — "
                            f"reader: `{record.get('reader_model', vision_tag)}`"
                        )
                        if record.get("error"):
                            st.error(record["error"])
                        if record.get("image_summary"):
                            st.write(record["image_summary"])
                        entity_rows = record.get("entities", []) or []
                        if entity_rows:
                            st.dataframe(pd.DataFrame([{
                                "Name": e.get("name", ""),
                                "Category": e.get("category", ""),
                                "Panel": e.get("panel_id", "not_found"),
                                "Visible text": e.get("verbatim_text", ""),
                                "Visual cue": e.get("visible_cue", ""),
                                "Value kind": e.get("value_kind", ""),
                                "Confidence": e.get("confidence", 0.0),
                            } for e in entity_rows]), use_container_width=True, hide_index=True)
                        else:
                            st.caption("No entities survived JSON parsing and the configured confidence/evidence filter.")
                        with st.expander(f"Raw VLM output — {record.get('figure_label', f'Image {debug_i + 1}')}", expanded=False):
                            raw_debug = record.get("raw_response", "")
                            if raw_debug:
                                st.code(raw_debug, language="json")
                            else:
                                st.caption("No raw response is available for this cached result.")
                            if record.get("raw_retry_response"):
                                st.markdown("**Tile retry output**")
                                st.code(record["raw_retry_response"], language="json")
        elif image_inputs:
            st.error(
                "Pass 0/3 was skipped: no installed vision-capable Ollama model was available. "
                f"Selected model `{self.model_tag}` is not recognised as vision-capable, and no "
                "installed vision alternative was found. Install Qwen4 (`ollama pull qwen4:35b-a3b`) "
                "or select another installed vision model in the Pass 0 reader control."
            )

        # Native multimodal models (including qwen4:35b-a3b) receive pixels
        # in the reasoning passes as well as in the dedicated Pass 0 reader.
        # Text-only models continue to receive text only.
        reasoning_images = image_b64 if _model_has_vision(self.model_tag) else []

        # --- Build per-pass system + user prompts ---------------------------
        # Pass 1: CONCEPTS ONLY.  No config_descriptions key in the schema →
        # the model cannot spend tokens on it.
        if self.analysis_mode == "generic":
            concept_system = (
                "You are a scientific and engineering image-analysis assistant. Uploaded inputs may be "
                "standalone figures, plots, diagrams, micrographs, photographs, tables or other images. "
                "Do not assume six configurations, Config. A-F, a fixed figure numbering scheme, or a "
                "specific manuscript layout. Analyse each image as supplied.\n\n"
                "TASK: Extract useful concepts from the user query and supplied evidence while keeping "
                "textual and visual provenance separate. Populate visual_observations and "
                "visual_relationships ONLY from visible image pixels. Do not use filenames, captions, "
                "query wording or manuscript text as proof of a visual finding. For visual observations, "
                "give image/figure identifier, visible cue and confidence 0-1. Add relationships only "
                "where an arrow, connector, legend, spatial cue or labelled sequence is visible. "
                "For multi-panel scientific schematics, transcribe distinct beam-profile shapes separately; "
                "capture printed axis bins, thresholds and numeric ranges exactly; and extract individually "
                "visible element symbols from spectra/lattices without inferring an alloy grade.\n\n"
                "OUTPUT RULES:\n"
                "- Return ONLY JSON matching the schema.\n"
                "- explicitly_mentioned: concepts directly supported by the query or supplied evidence; "
                "do not present a text-derived concept as visually observed unless visible in pixels.\n"
                "- inferred_concepts: cautious concepts implied by the supported evidence.\n"
                "- visual_observations: image-only concepts with figure, visible cue and confidence.\n"
                "- visual_relationships: image-only source-to-target relationships with visible evidence.\n"
                "- For schematic illustrations, distinguish printed/schematic content from measured data.\n"
                "- Do not force AM terminology onto an image that does not show AM/materials content.\n"
                "- primary_problem should be a suitable available category, or general when uncertain.\n"
                "- Never fabricate missing labels, numerical values, alloys, equipment or relationships."
            )
        else:
            concept_system = (
                "You are an expert in laser-microstructure interaction in multicomponent alloys "
                "(additive manufacturing, melt pool dynamics, phase-field modeling). "
                "Analyse the uploaded figures and query for concepts, but keep visual and textual "
                "evidence separate. Do not assume upload order identifies Config. A-F.\n\n"
                "Populate visual_observations ONLY from visible pixels in the supplied images; if no images "
                "are provided to this pass, leave visual_observations and visual_relationships empty. "
                "Do not use the query, captions or manuscript text to claim a visual finding.\n\n"
                "Return ONLY JSON. explicitly_mentioned and inferred_concepts must contain grounded "
                "concepts; visual_observations and visual_relationships must be image-only. For conceptual "
                "schematics, report visible labels/arrows without claiming measured physics. Never fabricate."
            )
        concept_user = f"User Query: {query}\n"
        if reasoning_images:
            concept_user += (
                "Uploaded pixel inputs are provided in upload order as Image 1, Image 2, etc. "
                "Use these neutral identifiers when referring to a specific image; do not infer "
                "content from the filenames.\n"
            )
        if self.analysis_mode == "config" and caption_manifest_block:
            concept_user += "\n" + caption_manifest_block + "\n"
        if self.analysis_mode == "config":
            for cap in image_captions:
                concept_user += f"[{cap}]\n"
        if latex_text.strip():
            concept_user += f"Text Context (not visual evidence):\n{latex_text[:1200]}\n"
        concept_user += (
            "\nReturn ONLY the JSON object. Keep image observations strictly pixel-grounded."
        )

        # Config A-F attribution is an OPTIONAL second branch. Generic mode
        # never asks the model to invent or populate six configuration slots.
        model_system = ""
        model_user = ""
        if self.analysis_mode == "config":
            model_system = (
                "You are a careful evidence-attribution assistant for laser-material "
                "processing and microstructure research. Analyse only evidence actually "
                "linked to a configuration; do not invent observations.\n\n"
                "For each Config. A-F, retrieve relevant evidence and assign only supported "
                "fields. Do not assign by upload order or assumed figure position. "
                "A mapping must be explicit in the text, caption or visible figure label.\n\n"
                "Every populated field requires evidence_id and quote. Use E# for a text "
                "evidence card or figure:N for a visible label/feature. Copy numbers and "
                "units exactly. Never infer numbers from schematics. Do not use hardcoded "
                "baseline values or defaults as evidence. If unsupported or ambiguous, "
                "use not_found and confidence below 0.55.\n\n"
                f"CONFIGURATION SIGNATURES (matching aid only):\n{config_signatures}\n\n"
                f"FIGURE MANIFEST (only explicit mappings):\n{manifest}\n\n"
                f"TEXT EVIDENCE CARDS:\n{evidence_block}\n\n"
                "Return only JSON with config_descriptions containing Config. A through "
                "Config. F. For each populated field, include its own evidence_id, quote "
                "and confidence. Use not_found for unsupported fields."
            )
            model_user = (
                f"User query: {query}\n"
                + (caption_manifest_block + "\n" if caption_manifest_block else "")
                + ("Inspect supplied images and text evidence cards. " if reasoning_images else
                   "Use text evidence only; Pass 0 handled image pixels separately. ")
                + "Return ONLY the required JSON object."
            )
            if not reasoning_images:
                model_system = model_system.replace(
                    "Analyse only evidence actually linked to a configuration; do not invent observations.",
                    "Use manuscript/plain-text evidence only; the pixels were handled by a separate vision-only Pass 0. Do not invent visual assignments."
                )

        # --- Execute both passes --------------------------------------------
        try:
            # PASS 1: Concepts
            with st.spinner("🔬 Pass 1/2: Reasoning over image-grounded and text-grounded concepts…"):
                raw_concepts = self._call_vlm_pass(
                    client, concept_system, concept_user,
                    reasoning_images, CONCEPT_ONLY_SCHEMA,
                )
            concepts_parsed = extract_json_from_vlm(raw_concepts) or {}
            if not isinstance(concepts_parsed, dict):
                concepts_parsed = {}
            if not reasoning_images:
                concepts_parsed["visual_observations"] = []
                concepts_parsed["visual_relationships"] = []
            # This merge is the hand-off from Pass 0 pixel evidence into the
            # ontology-expander mutation hooks and QDWA/visual-observation state.
            concepts_parsed = merge_schematic_into_parsed(
                schematic_readings, concepts_parsed, ontology
            )
            n_merged_visual = int(concepts_parsed.get("visual_concepts_merged", 0) or 0)
            n_merged_explicit = len(concepts_parsed.get("explicitly_mentioned", []) or [])
            st.caption(
                f"After Pass 0 → ontology merge: {n_merged_explicit} explicit concepts · "
                f"{n_merged_visual} unique image-grounded observations · "
                f"{len(concepts_parsed.get('new_concepts', []) or [])} candidate new concepts · "
                f"{len(concepts_parsed.get('new_relationships', []) or [])} relationship mutations."
            )

            # v6.3.12: Reject-then-retry for empty concepts
            if not concepts_parsed.get("explicitly_mentioned"):
                st.warning(
                    "Pass 1 returned no explicit concepts; retrying with "
                    "trimmed prompt…"
                )
                trimmed_concept_user = (
                    f"User Query: {query}\n"
                    f"Enumerate the physics concepts (snake_case). "
                    f"Return ONLY JSON."
                )
                raw_concepts_retry = self._call_vlm_pass(
                    client, concept_system, trimmed_concept_user,
                    reasoning_images, CONCEPT_ONLY_SCHEMA,
                )
                retry_parsed = extract_json_from_vlm(raw_concepts_retry) or {}
                if not isinstance(retry_parsed, dict):
                    retry_parsed = {}
                if not reasoning_images:
                    retry_parsed["visual_observations"] = []
                    retry_parsed["visual_relationships"] = []
                if retry_parsed.get("explicitly_mentioned"):
                    concepts_parsed = merge_schematic_into_parsed(
                        schematic_readings, retry_parsed, ontology
                    )
                    st.caption(
                        "Retry merge complete: "
                        f"{len(concepts_parsed.get('explicitly_mentioned', []) or [])} explicit concepts · "
                        f"{int(concepts_parsed.get('visual_concepts_merged', 0) or 0)} image-grounded observations."
                    )

            models_parsed: Dict[str, Any] = {"config_descriptions": {}}
            if self.analysis_mode == "config":
                # Show config-specific mapping diagnostics only when the user
                # explicitly selected Config A-F attribution mode.
                with st.expander(
                    "🔍 Debug: Optional Config A-F attribution evidence",
                    expanded=False,
                ):
                    st.markdown("**Figure manifest:**")
                    st.code(manifest or "No manifest built.", language="text")
                    if caption_manifest_block:
                        st.markdown("**Caption mapping:**")
                        st.code(caption_manifest_block[:1500], language="text")
                    else:
                        st.info("No explicit caption mapping was found. Unmapped evidence will remain unassigned.")
                with st.spinner("🧭 Optional Pass 2/2: Attributing evidence to Config. A-F…"):
                    raw_models = self._call_vlm_pass(
                        client, model_system, model_user,
                        reasoning_images, MODEL_ONLY_SCHEMA,
                    )
                models_parsed = extract_json_from_vlm(raw_models) or {}
                if not isinstance(models_parsed, dict):
                    models_parsed = {}
                models_parsed["config_descriptions"] = validate_vlm_provenance(
                    models_parsed.get("config_descriptions") or {}, evidence_cards, n_figs
                )
                if not models_parsed.get("config_descriptions"):
                    st.warning(
                        "No sufficiently grounded Config A-F descriptions were returned. "
                        "Generic visual observations and ontology enrichment are retained; "
                        "no configuration assignments are fabricated."
                    )
                    trimmed_model_user = (
                        f"{manifest}\n\nReturn Config. A-F only where the supplied evidence "
                        "explicitly supports an assignment. Use not_found otherwise. Return JSON only."
                    )
                    try:
                        raw_models_retry = self._call_vlm_pass(
                            client, model_system, trimmed_model_user,
                            reasoning_images, MODEL_ONLY_SCHEMA,
                        )
                        retry_parsed = extract_json_from_vlm(raw_models_retry) or {}
                        if not isinstance(retry_parsed, dict):
                            retry_parsed = {}
                        if retry_parsed.get("config_descriptions"):
                            retry_parsed["config_descriptions"] = validate_vlm_provenance(
                                retry_parsed.get("config_descriptions") or {}, evidence_cards, n_figs
                            )
                            models_parsed = retry_parsed
                        else:
                            recovered = recover_config_descriptions_from_prose(raw_models_retry)
                            if recovered:
                                models_parsed = {"config_descriptions": recovered}
                    except Exception as retry_exc:
                        st.warning(f"Optional Config A-F attribution retry failed: {retry_exc}")

            # Empty Config A-F descriptions are valid in generic-image mode.
            # Normalise absent, null or malformed values to an empty dictionary.
            if not isinstance(models_parsed, dict):
                models_parsed = {}
            config_descriptions = models_parsed.get("config_descriptions", {})
            if not isinstance(config_descriptions, dict):
                config_descriptions = {}
            models_parsed["config_descriptions"] = config_descriptions
            if self.analysis_mode == "generic" and not config_descriptions:
                st.caption(
                    "No Config A-F descriptions were requested or required. "
                    "Proceeding with generic pixel-grounded entities and relationships."
                )

            # --- Merge both passes into a single result --------------------
            merged_parsed: Dict[str, Any] = {
                "explicitly_mentioned": concepts_parsed.get(
                    "explicitly_mentioned", []
                ) or [],
                "inferred_concepts": concepts_parsed.get(
                    "inferred_concepts", []
                ) or [],
                "visual_observations": concepts_parsed.get("visual_observations", []) or [],
                "visual_relationships": concepts_parsed.get("visual_relationships", []) or [],
                "schematic_reading": schematic_readings,
                "primary_problem": concepts_parsed.get(
                    "primary_problem", "general"
                ),
                "query_type": concepts_parsed.get("query_type", "general"),
                "highlight_paths": concepts_parsed.get("highlight_paths", []),
                "reasoning_chain": concepts_parsed.get("reasoning_chain", []),
                "new_concepts": concepts_parsed.get("new_concepts", []),
                "new_relationships": concepts_parsed.get(
                    "new_relationships", []
                ),
                "config_descriptions": config_descriptions or {},
            }

            # --- Build the QueryAnalysisResult ------------------------------
            base = FallbackAnalyzer().analyze_query(query, ontology)
            problem_map = {
                "beam_profile_impact": LaserProblem.BEAM_PROFILE_IMPACT,
                "thermophysical_properties": LaserProblem.THERMOPHYSICAL_PROPERTIES,
                "melt_pool_dynamics": LaserProblem.MELT_POOL_DYNAMICS,
                "defect_formation": LaserProblem.DEFECT_FORMATION,
                "general": LaserProblem.GENERAL,
                "multi_problem": LaserProblem.MULTI_PROBLEM,
            }
            raw_problem = (
                merged_parsed.get("primary_problem") or ""
            ).strip().lower()
            if raw_problem in problem_map:
                base.primary_problem = problem_map[raw_problem]
            base.explicitly_mentioned = merged_parsed["explicitly_mentioned"]
            base.inferred_concepts = merged_parsed["inferred_concepts"]
            base.query_type = merged_parsed.get("query_type", "general")
            base.reasoning_chain = merged_parsed.get("reasoning_chain", []) or []
            self._pending_new_concepts = merged_parsed.get("new_concepts", []) or []
            self._pending_new_relationships = merged_parsed.get(
                "new_relationships", []
            ) or []
            model_desc = merged_parsed["config_descriptions"]

            setattr(base, "config_descriptions", model_desc)
            setattr(base, "visual_observations", merged_parsed.get("visual_observations", []) or [])
            setattr(base, "visual_relationships", merged_parsed.get("visual_relationships", []) or [])
            setattr(base, "schematic_reading", schematic_readings)

            # --- Cache successful result (only if both passes produced data) -
            if (self.analysis_mode == "generic" and (base.explicitly_mentioned or getattr(base, "visual_observations", []))) or (self.analysis_mode == "config" and model_desc and base.explicitly_mentioned):
                st.session_state[cache_key] = {
                    "config_descriptions": model_desc,
                    "explicitly_mentioned": base.explicitly_mentioned,
                    "inferred_concepts": base.inferred_concepts,
                    "visual_observations": getattr(base, "visual_observations", []) or [],
                    "schematic_reading": schematic_readings,
                    "new_concepts": self._pending_new_concepts,
                    "new_relationships": self._pending_new_relationships,
                    "pass0_debug": st.session_state.get("last_vlm_pass0_debug", []) or [],
                    "_result": base,
                }

            # --- Diagnostic summary -----------------------------------------
            n_models = len(model_desc) if isinstance(model_desc, dict) else 0
            n_explicit = len(base.explicitly_mentioned)
            n_inferred = len(base.inferred_concepts)
            if self.analysis_mode == "generic":
                n_visual = len(getattr(base, "visual_observations", []) or [])
                n_edges = len(getattr(base, "visual_relationships", []) or [])
                st.caption(
                    f"✅ Generic multimodal analysis complete: {n_figs} uploaded image(s) · "
                    f"{n_visual} image-grounded observations · {n_edges} visible relationships · "
                    f"{n_explicit} explicit concepts · {n_inferred} inferred concepts. "
                    "No Config A-F mapping was required."
                )
            else:
                st.caption(
                    f"✅ Config-attribution analysis complete: {n_models}/6 configurations described | "
                    f"📋 Explicit concepts: {n_explicit} | 🧠 Inferred: {n_inferred}"
                )

            return base

        except Exception as e:
            st.warning(f"Ollama VLM two-pass call failed: {e}")
            # A failed text-reasoning pass must not discard successful pixel
            # evidence from Pass 0. Keep it available for ontology/QDWA use.
            if 'schematic_readings' in locals() and schematic_readings:
                fallback_parsed = merge_schematic_into_parsed(schematic_readings, {}, ontology)
                base = FallbackAnalyzer().analyze_query(query, ontology)
                base.explicitly_mentioned = list(dict.fromkeys(
                    list(base.explicitly_mentioned or []) + list(fallback_parsed.get("explicitly_mentioned", []))
                ))
                self._pending_new_concepts = fallback_parsed.get("new_concepts", []) or []
                self._pending_new_relationships = fallback_parsed.get("new_relationships", []) or []
                setattr(base, "visual_observations", fallback_parsed.get("visual_observations", []))
                setattr(base, "visual_relationships", fallback_parsed.get("visual_relationships", []))
                setattr(base, "schematic_reading", schematic_readings)
                return base
        return FallbackAnalyzer().analyze_query(query, ontology)

    def unload_model(self) -> None:
        try:
            client = ollama.Client(host=OLLAMA_BASE_URL)
            client.generate(model=self.model_tag, keep_alive=0)
        except Exception:
            pass


# ============================================================================
# v6.3 — MODEL ↔ ABSTRACT ASSOCIATION PIPELINE
# ----------------------------------------------------------------------------
# Computes a 6×N similarity matrix between the 6 configurations (A-F) and
# the N abstracts/records in the loaded JSON ground-truth using
# SentenceTransformer embeddings.  Renders as a Plotly heatmap plus per-configuration
# top-abstract listings.
# ============================================================================
@st.cache_data(show_spinner=False, ttl=3600)
def associate_configs_with_abstracts(
    abstracts: List[str],
    _embed_model_state_key: str = "default",
) -> Tuple[List[str], np.ndarray, Dict[str, List[Dict]]]:
    """For each of the 6 configurations, compute cosine similarity to every abstract.

    Returns
    -------
    model_names : List[str]
        The 6 model names in row order.
    sim_matrix : np.ndarray, shape (6, N)
        Cosine similarity matrix (rows = models, cols = abstracts).
    top_per_model : Dict[str, List[Dict]]
        Top-5 abstracts per model: ``{"abstract_idx": int, "score": float}``.
    """
    embed_model = load_embedding_model()
    model_names = NUMERICAL_CONFIG_NAMES
    # Encode each model's physics-flattened text
    model_texts = [config_physics_to_text(name) for name in model_names]
    model_embs = embed_model.encode(
        model_texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
        batch_size=8,
    )
    # Encode abstracts (empty strings → zero vectors so we don't crash)
    safe_abstracts = [a if a and a.strip() else " " for a in abstracts]
    abstract_embs = embed_model.encode(
        safe_abstracts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
        batch_size=32,
    )
    # Cosine similarity matrix: models × abstracts
    sim_matrix = model_embs @ abstract_embs.T  # shape (6, N)
    top_per_model: Dict[str, List[Dict]] = {}
    for i, name in enumerate(model_names):
        scores = sim_matrix[i]
        top_indices = np.argsort(scores)[::-1][:5]
        top_per_model[name] = [
            {"abstract_idx": int(idx), "score": float(scores[idx])}
            for idx in top_indices
        ]
    del model_embs, abstract_embs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model_names, sim_matrix, top_per_model


def render_config_abstract_association(
    sim_matrix: np.ndarray,
    model_names: List[str],
    top_per_model: Dict[str, List[Dict]],
    abstracts: List[str],
    theme: Optional[Dict[str, Any]] = None,
) -> None:
    """Render the 6×N model↔abstract similarity heatmap + per-configuration details."""
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    st.subheader("Configuration ↔ Abstract Association")
    st.caption(
        "Cosine similarity between each configuration's flattened physics text and "
        "each abstract's SentenceTransformer embedding. Brighter = more "
        "relevant. Hover the heatmap for exact scores; expand a configuration "
        "below to see its top-5 supporting abstracts."
    )

    n_abstracts = len(abstracts)
    if n_abstracts == 0:
        st.info("No abstracts loaded — build the concept graph first.")
        return

    # Cap the heatmap at 60 columns for readability; sample evenly if larger.
    max_cols = 60
    col_indices = list(range(n_abstracts))
    if n_abstracts > max_cols:
        col_indices = list(np.linspace(0, n_abstracts - 1, max_cols).astype(int))
    display_matrix = sim_matrix[:, col_indices]
    x_labels = [f"#{i}" for i in col_indices]

    fig = px.imshow(
        display_matrix,
        x=x_labels,
        y=[get_config_display_name(m) for m in model_names],
        labels={"x": "Abstract", "y": "Configuration", "color": "Similarity"},
        title="Configuration–Abstract Similarity Heatmap",
        color_continuous_scale="Viridis",
        aspect="auto",
        text_auto=".2f",
    )
    fig.update_layout(
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
        plot_bgcolor=theme.get("plotly_bg", "#ffffff"),
        font_color=theme.get("font", "#000000"),
        height=380,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    st.plotly_chart(fig, width="stretch")

    # Per-model detail
    st.markdown("### Per-Configuration Top Supporting Abstracts")
    for model_name in model_names:
        top = top_per_model.get(model_name, [])
        if not top:
            continue
        # Compose a short header showing the best score
        best_score = top[0]["score"] if top else 0.0
        with st.expander(
            f"{get_config_display_name(model_name)} — best similarity {best_score:.3f} "
            f"(physics: {get_config_physics(model_name).get('beam_profile', '?')} beam on "
            f"{get_config_physics(model_name).get('material_system', '?')})"
        ):
            for entry in top:
                idx = entry["abstract_idx"]
                score = entry["score"]
                snippet = abstracts[idx][:400] if idx < len(abstracts) else ""
                st.markdown(
                    f"**Abstract #{idx}** (similarity: `{score:.3f}`)"
                )
                st.caption(snippet + ("..." if len(snippet) == 400 else ""))
                st.markdown("---")


# ============================================================================
# v6.3.4 — CSV EXPORT HELPERS
# ----------------------------------------------------------------------------
# Serialize the NUMERICAL_CONFIGS_PHYSICS dict and the physics-based similarity
# matrix into clean DataFrames ready for CSV export.
# ============================================================================
def build_physics_csv_dataframe(all_physics: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Build a DataFrame from the physics dict suitable for physics.csv export.
    Columns: Configuration, Beam Profile, Material System, State, Laser Power (W),
    Scan Speed (mm/s), Melt Pool Depth (µm), IMC Thickness (µm),
    Spatter Risk, Porosity Risk, Defect Risk Level.
    """
    rows = []
    for name in get_dynamic_config_names():
        p = all_physics.get(name, {})
        # Derive defect risk level from spatter + porosity
        risk_rank = {"high": 2, "medium": 1, "low": 0}
        spatter = risk_rank.get(str(p.get("spatter_risk", "Low")).lower(), 0)
        porosity = risk_rank.get(str(p.get("porosity_risk", "Low")).lower(), 0)
        score = spatter + porosity
        if score >= 3:
            risk_level = "High"
        elif score <= 1:
            risk_level = "Low"
        else:
            risk_level = "Medium"
        rows.append({
            "Configuration": name,
            "Beam Profile": p.get("beam_profile", "?"),
            "Material System": p.get("material_system", "?"),
            "State": p.get("state", "?"),
            "Laser Power (W)": float(p.get("laser_power_w", 0)),
            "Scan Speed (mm/s)": float(p.get("scan_speed_mm_s", 0)),
            "Melt Pool Depth (µm)": float(p.get("melt_pool_depth_um", 0)),
            "IMC Thickness (µm)": float(p.get("imc_thickness_um", 0)),
            "Spatter Risk": p.get("spatter_risk", "?"),
            "Porosity Risk": p.get("porosity_risk", "?"),
            "Defect Risk Level": risk_level,
        })
    return pd.DataFrame(rows)


# ============================================================================
# v6.3.4 — PUBLICATION-QUALITY CUSTOMIZATION ENGINE
# ----------------------------------------------------------------------------
# Centralized style configuration that applies to ALL figures in the physics
# tab. A single slider adjustment updates every chart to match the target
# journal's requirements (Nature, Elsevier, ACS, etc.).
# ============================================================================
def render_publication_style_panel() -> Dict[str, Any]:
    """Render the publication-quality customization panel and return a style
    config dict consumed by all visualization functions."""
    with st.expander("🎨 Publication Quality Customization", expanded=False):
        st.markdown("#### Typography & Layout")
        col1, col2, col3 = st.columns(3)
        with col1:
            font_family = st.selectbox(
                "Font Family",
                ["Arial", "Helvetica", "Times New Roman", "Courier New",
                 "Inter", "Segoe UI"],
                index=0, key="pub_font_family",
            )
        with col2:
            font_size = st.slider("Base Font Size", 8, 24, 12, key="pub_font_size")
        with col3:
            title_size = st.slider("Title Font Size", 12, 32, 18, key="pub_title_size")

        st.markdown("#### Dimensions & Export")
        col4, col5, col6 = st.columns(3)
        with col4:
            width = st.slider("Figure Width (px)", 400, 1400, 800, key="pub_width")
        with col5:
            height = st.slider("Figure Height (px)", 300, 900, 500, key="pub_height")
        with col6:
            dpi = st.slider("Export DPI", 150, 600, 300, key="pub_dpi")

        st.markdown("#### Axes & Ticks")
        col7, col8 = st.columns(2)
        with col7:
            show_grid = st.checkbox("Show Gridlines", value=False, key="pub_show_grid")
            grid_color = st.color_picker("Grid Color", "#E2E8F0", key="pub_grid_color")
        with col8:
            tick_len = st.slider("Tick Length", 0, 10, 5, key="pub_tick_len")

        st.markdown("#### Colors & Lines")
        line_width = st.slider("Line Width", 1, 5, 2, key="pub_line_width")
        marker_size = st.slider("Marker Size", 4, 15, 8, key="pub_marker_size")

    return {
        "font_family": font_family,
        "font_size": font_size,
        "title_size": title_size,
        "width": width,
        "height": height,
        "dpi": dpi,
        "show_grid": show_grid,
        "grid_color": grid_color,
        "tick_len": tick_len,
        "line_width": line_width,
        "marker_size": marker_size,
    }


def apply_publication_style(fig: go.Figure, cfg: Dict[str, Any],
                            title: str = "") -> go.Figure:
    """Apply publication-quality styling to any Plotly figure.

    Sets global layout (title, font, margins), axes styling (grid, ticks,
    bold axis lines, mirror), and trace styling (line width, marker size).
    """
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family=cfg["font_family"], size=cfg["title_size"],
                      color="black"),
            x=0.5, xanchor="center",
        ),
        font=dict(family=cfg["font_family"], size=cfg["font_size"], color="black"),
        plot_bgcolor="white",
        paper_bgcolor="white",
        width=cfg["width"],
        height=cfg["height"],
        margin=dict(l=60, r=30, t=60, b=50),
        showlegend=True,
        legend=dict(
            font=dict(size=max(8, cfg["font_size"] - 1)),
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="black",
            borderwidth=1,
        ),
    )
    # Axes styling (only affects cartesian plots; polar/sunburst/sankey ignore)
    try:
        fig.update_xaxes(
            showgrid=cfg["show_grid"], gridcolor=cfg["grid_color"], gridwidth=1,
            zeroline=False,
            tickfont=dict(family=cfg["font_family"], size=cfg["font_size"]),
            titlefont=dict(family=cfg["font_family"], size=cfg["font_size"] + 2),
            ticklen=cfg["tick_len"],
            linecolor="black", linewidth=1.5,
            mirror=True,
        )
        fig.update_yaxes(
            showgrid=cfg["show_grid"], gridcolor=cfg["grid_color"], gridwidth=1,
            zeroline=False,
            tickfont=dict(family=cfg["font_family"], size=cfg["font_size"]),
            titlefont=dict(family=cfg["font_family"], size=cfg["font_size"] + 2),
            ticklen=cfg["tick_len"],
            linecolor="black", linewidth=1.5,
            mirror=True,
        )
    except Exception:
        pass  # Polar/sunburst/sankey figures don't have cartesian axes
    # Trace styling
    try:
        fig.update_traces(
            line=dict(width=cfg["line_width"]),
            marker=dict(size=cfg["marker_size"],
                        line=dict(width=1, color="white")),
        )
    except Exception:
        pass
    return fig


def render_export_buttons(fig: go.Figure, filename_base: str,
                          cfg: Dict[str, Any]) -> None:
    """Render SVG (vector) and high-DPI PNG download buttons for a figure."""
    col1, col2 = st.columns(2)
    with col1:
        try:
            svg_bytes = fig.to_image(format="svg", engine="kaleido")
            st.download_button(
                label="⬇️ Download SVG (Vector)",
                data=svg_bytes,
                file_name=f"{filename_base}.svg",
                mime="image/svg+xml",
                key=f"dl_svg_{filename_base}",
            )
        except Exception as e:
            st.caption(f"SVG export needs `kaleido`: `pip install kaleido` ({e})")
    with col2:
        try:
            png_bytes = fig.to_image(
                format="png",
                width=cfg["width"] * 2,
                height=cfg["height"] * 2,
                scale=cfg["dpi"] / 100,
                engine="kaleido",
            )
            st.download_button(
                label=f"⬇️ Download PNG ({cfg['dpi']} DPI)",
                data=png_bytes,
                file_name=f"{filename_base}_{cfg['dpi']}dpi.png",
                mime="image/png",
                key=f"dl_png_{filename_base}",
            )
        except Exception as e:
            st.caption(f"PNG export needs `kaleido`: `pip install kaleido` ({e})")


# ============================================================================
# v6.3.6 — RADAR + HEATMAP CUSTOMIZATION (publication-quality controls)
# ----------------------------------------------------------------------------
# The two figures in the physics tab that previously had hardcoded layout —
# the "6-Config Normalized Physics Comparison" radar and the three-panel
# similarity heatmap — were audited (illegible radial ticks, muddy over-
# plotting, cramped cell annotations, low-contrast text on light cells).
# This block gives each a dedicated customization panel and shared export.
# ============================================================================

# Okabe & Ito colorblind-safe qualitative palette.  Used by the radar so the
# six overlapping filled polygons stay distinguishable in print and for all
# common color-vision deficiencies.  8 colors; we use the first 6 for models.
_OKABE_ITO_PALETTE = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#000000",  # black
]


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert a #RRGGBB hex color to an `rgba(r,g,b,a)` string."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _heatmap_cell_annotations(z, x_labels, y_labels, fontsize, precision):
    """Build per-cell text annotations with auto-contrast color.

    `px.imshow`'s built-in `text_auto` uses a single text color, which is
    unreadable on either the dark or the light end of any sequential cmap.
    This returns one annotation dict per cell, picking white text when the
    cell value is below the midpoint of the visible range and black above.
    """
    z = np.asarray(z, dtype=float)
    fmt = f".{precision}f"
    annots = []
    zmin, zmax = float(np.nanmin(z)), float(np.nanmax(z))
    mid = (zmin + zmax) / 2.0 if zmax > zmin else 0.5
    n_rows, n_cols = z.shape
    for i in range(n_rows):
        for j in range(n_cols):
            v = float(z[i, j])
            color = "white" if v < mid else "black"
            annots.append(dict(
                x=x_labels[j], y=y_labels[i],
                text=f"{v:{fmt}}",
                showarrow=False,
                font=dict(size=fontsize, color=color),
                xref="x", yref="y",
            ))
    return annots


def _render_rh_export(fig: go.Figure, name: str, rh_cfg: Dict[str, Any],
                      height: int = 560) -> None:
    """Adapter feeding the radar/heatmap style config into the shared
    `render_export_buttons` helper (which expects width/height/dpi keys)."""
    render_export_buttons(fig, name, {
        "width": 900,
        "height": height,
        "dpi": rh_cfg["dpi"],
    })


def render_radar_heatmap_style_panel(models: List[str]) -> Dict[str, Any]:
    """Customization panel for the physics-tab radar + three-panel heatmap.

    Returns a config dict consumed by both render blocks below.  Controls
    were chosen from the legibility audit of the default output.
    """
    with st.expander("🎨 Radar & Heatmap Customization (Publication Quality)",
                     expanded=True):
        st.markdown("##### Radar Chart — Normalized Physics per Configuration")
        rc1, rc2, rc3, rc4 = st.columns(4)
        with rc1:
            r_axis = st.slider("Category label size", 8, 20, 13,
                               key="rh_radar_axis_size")
        with rc2:
            r_radial = st.slider("Radial tick size", 6, 16, 11,
                                 key="rh_radar_radial_size")
        with rc3:
            r_legend = st.slider("Legend size", 8, 18, 12,
                                 key="rh_radar_legend_size")
        with rc4:
            r_title = st.slider("Title size", 12, 28, 16,
                                key="rh_radar_title_size")
        rc5, rc6, rc7 = st.columns(3)
        with rc5:
            r_fill = st.slider("Fill opacity", 0.05, 0.50, 0.20, 0.05,
                               key="rh_radar_fill_opacity",
                               help="Lower opacity reduces the muddy central "
                                    "overplot where 6 polygons overlap.")
        with rc6:
            r_line = st.slider("Line width", 1, 5, 2,
                               key="rh_radar_line_width")
        with rc7:
            r_height = st.slider("Figure height (px)", 400, 900, 560,
                                 key="rh_radar_height")
        rc8, rc9 = st.columns(2)
        with rc8:
            r_cb = st.checkbox("Colorblind-safe palette (Okabe-Ito)",
                               value=True, key="rh_radar_colorblind",
                               help="Replaces Plotly's default qualitative "
                                    "colors with the Okabe-Ito set, "
                                    "distinguishable for all common CVD types.")
        with rc9:
            r_grid = st.checkbox("Show radial gridlines", value=True,
                                 key="rh_radar_grid")
        r_models = st.multiselect(
            "Configurations to display (untick to declutter):",
            options=[get_config_display_name(m) for m in models],
            default=[get_config_display_name(m) for m in models],
            key="rh_radar_models",
        )

        st.markdown("##### Three-Panel Configuration Similarity Heatmap")
        hc1, hc2, hc3, hc4 = st.columns(4)
        with hc1:
            h_annot = st.slider("Cell annotation size", 6, 18, 11,
                                key="rh_heat_annot_size",
                                help="The single biggest legibility win — "
                                     "the default ~6pt values were unreadable.")
        with hc2:
            h_height = st.slider("Panel height (px)", 240, 600, 360,
                                 key="rh_heat_panel_height")
        with hc3:
            h_prec = st.slider("Decimal places", 0, 3, 2,
                               key="rh_heat_precision")
        with hc4:
            h_xtick = st.slider("X-tick angle (°)", 0, 90, 0,
                                key="rh_heat_xtick_angle",
                                help="0 = horizontal (less clutter than the "
                                     "previous 90° vertical labels).")
        hc5, hc6, hc7 = st.columns(3)
        with hc5:
            h_cmap = st.selectbox(
                "Colormap",
                ["Viridis", "Cividis", "Magma", "Inferno", "Plasma", "Turbo"],
                key="rh_heat_cmap",
                help="Cividis is colorblind-safe and prints well in grayscale.",
            )
        with hc6:
            h_cbar = st.checkbox("Show per-panel colorbar", value=True,
                                 key="rh_heat_colorbar")
        with hc7:
            h_contrast = st.checkbox("Auto-contrast cell text", value=True,
                                     key="rh_heat_autocontrast",
                                     help="White text on dark cells, black on "
                                          "light cells — fixes low-contrast "
                                          "annotations on teal/yellow cells.")

        # ================================================================
        # v6.4 — PUBLICATION-PERFECT HEATMAP CONTROLS
        # ------------------------------------------------------------
        # Forces exact pixel dimensions for the squares so fonts never
        # overlap; allows editable X/Y axis labels; adds controls for cell
        # borders, annotation fonts, and weights.
        # ================================================================
        st.markdown("##### Cell Size & Layout (Publication Fit)")
        hc8, hc9 = st.columns(2)
        with hc8:
            h_cell_size = st.slider("Target cell size (px)", 30, 150, 70,
                                    key="rh_heat_cell_size",
                                    help="Sets the absolute width/height of each square to ensure fonts fit perfectly.")
        with hc9:
            h_fig_margin = st.slider("Figure margin (px)", 10, 100, 40,
                                     key="rh_heat_fig_margin")

        st.markdown("##### Annotation Typography")
        hc10, hc11 = st.columns(2)
        with hc10:
            h_annot_font = st.selectbox("Annotation font family",
                                        ["Arial", "Helvetica", "Times New Roman", "Courier New", "Inter", "Segoe UI"],
                                        key="rh_heat_annot_font")
        with hc11:
            h_annot_weight = st.selectbox("Annotation font weight",
                                          ["normal", "bold", "lighter", "bolder"],
                                          key="rh_heat_annot_weight")

        st.markdown("##### Cell Borders")
        hc12, hc13 = st.columns(2)
        with hc12:
            h_border_color = st.color_picker("Cell border color", "#FFFFFF", key="rh_heat_border_color")
        with hc13:
            h_border_width = st.slider("Cell border width", 0, 5, 1, key="rh_heat_border_width")

        st.markdown("##### Editable Axis Labels")
        h_custom_labels = st.text_area(
            "Custom X/Y Labels (comma-separated, one name per configuration)",
            value="Config. A,Config. B,Config. C,Config. D,Config. E,Config. F",
            key="rh_heat_custom_labels",
            help="Override the default configuration labels for publication. Leave blank to use defaults."
        )

        st.markdown("##### Export")
        ec1, ec2 = st.columns(2)
        with ec1:
            e_dpi = st.slider("Export DPI", 150, 600, 300,
                              key="rh_export_dpi")
        with ec2:
            e_ff = st.selectbox(
                "Export font family",
                ["Arial", "Helvetica", "Times New Roman", "DejaVu Sans"],
                key="rh_export_font",
            )

    return {
        "radar_axis_size": r_axis,
        "radar_radial_size": r_radial,
        "radar_legend_size": r_legend,
        "radar_title_size": r_title,
        "radar_fill_opacity": r_fill,
        "radar_line_width": r_line,
        "radar_height": r_height,
        "radar_colorblind": r_cb,
        "radar_grid": r_grid,
        "radar_models": r_models,
        "heat_annot_size": h_annot,
        "heat_panel_height": h_height,
        "heat_precision": h_prec,
        "heat_xtick_angle": h_xtick,
        "heat_cmap": h_cmap,
        "heat_colorbar": h_cbar,
        "heat_autocontrast": h_contrast,
        # v6.4 NEW KEYS — publication-perfect cell sizing, editable labels,
        # typography adjustments, and cell borders.
        "heat_cell_size": h_cell_size,
        "heat_fig_margin": h_fig_margin,
        "heat_annot_font": h_annot_font,
        "heat_annot_weight": h_annot_weight,
        "heat_border_color": h_border_color,
        "heat_border_width": h_border_width,
        "heat_custom_labels": h_custom_labels,
        "dpi": e_dpi,
        "font_family": e_ff,
    }


# ============================================================================
# v6.3.4 — FIVE PUBLICATION-QUALITY VISUALIZATIONS
# ============================================================================
def render_pub_radar_chart(df_physics: pd.DataFrame,
                           cfg: Dict[str, Any]) -> go.Figure:
    """Radar chart comparing the normalized physics profile of each model."""
    # Laser-AM metrics instead of battery metrics
    metrics = ["Laser Power (W)", "Scan Speed (mm/s)",
               "Melt Pool Depth (µm)", "IMC Thickness (µm)"]
    # Tolerate both column conventions: physics_csv_df (built by
    # build_physics_csv_dataframe) uses "Configuration", while the raw
    # assoc/similarity frames use "Model".
    name_col = ("Configuration" if "Configuration" in df_physics.columns
                else "Model")

    df_norm = df_physics.copy()
    for m in metrics:
        vmin, vmax = float(df_physics[m].min()), float(df_physics[m].max())
        df_norm[m] = ((df_physics[m].astype(float) - vmin) / (vmax - vmin)
                      if vmax > vmin else 0.0)

    fig = go.Figure()
    for _, row in df_norm.iterrows():
        r_vals = [float(row[m]) for m in metrics] + [float(row[metrics[0]])]
        fig.add_trace(go.Scatterpolar(
            r=r_vals, theta=metrics + [metrics[0]], fill="toself",
            name=get_config_display_name(str(row[name_col])),
            opacity=0.6, line=dict(width=cfg["line_width"]),
        ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1.1],
                                   tickfont=dict(size=max(8, cfg["font_size"] - 1))),
                   angularaxis=dict(tickfont=dict(family=cfg["font_family"], size=cfg["font_size"]))),
        showlegend=True,
    )
    return fig


def render_pub_grouped_bar(df_physics: pd.DataFrame,
                           cfg: Dict[str, Any]) -> go.Figure:
    """Grouped bar chart comparing absolute physics metrics across models."""
    metrics_to_plot = ["Laser Power (W)", "Scan Speed (mm/s)",
                       "Melt Pool Depth (µm)", "IMC Thickness (µm)"]
    fig = go.Figure()
    for metric in metrics_to_plot:
        fig.add_trace(go.Bar(
            x=df_physics["Configuration"].map(get_config_display_name), y=df_physics[metric].astype(float),
            name=metric, text=df_physics[metric].astype(float).round(1), textposition="auto",
        ))
    fig.update_layout(barmode="group", yaxis_title="Value")
    return fig


def render_pub_similarity_network(df_sim: pd.DataFrame,
                                 cfg: Dict[str, Any]) -> go.Figure:
    """Relational network diagram showing each model's top similarity match.

    Uses a circular layout with networkx for proper 2D positioning. Edges are
    drawn between each model and its most similar counterpart, with edge width
    proportional to the similarity score.
    """
    # Get top match per model
    top_sim = (
        df_sim.sort_values("Physics Similarity", ascending=False)
        .groupby("Model")
        .first()
        .reset_index()
    )
    models = sorted(df_sim["Model"].unique().tolist())
    n = len(models)
    # Circular layout
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = {m: (np.cos(a), np.sin(a)) for m, a in zip(models, angles)}
    fig = go.Figure()
    # Draw edges
    for _, row in top_sim.iterrows():
        src, tgt = row["Model"], row["Similar To"]
        sim = float(row["Physics Similarity"])
        x0, y0 = pos[src]
        x1, y1 = pos.get(tgt, (0, 0))
        fig.add_trace(go.Scatter(
            x=[x0, x1], y=[y0, y1],
            mode="lines",
            line=dict(color="rgba(100,100,100,0.5)",
                      width=1 + sim * 4),
            hoverinfo="text",
            text=f"{get_config_display_name(src)} → {get_config_display_name(tgt)}<br>Similarity: {sim:.3f}",
            showlegend=False,
        ))
    # Draw nodes
    fig.add_trace(go.Scatter(
        x=[pos[m][0] for m in models],
        y=[pos[m][1] for m in models],
        mode="markers+text",
        marker=dict(size=cfg["marker_size"] * 2,
                    color="rgba(59,130,246,0.7)",
                    line=dict(width=2, color="white")),
        text=[get_config_display_name(m) for m in models],
        textposition="middle center",
        textfont=dict(family=cfg["font_family"], size=cfg["font_size"], color="white"),
        showlegend=False,
    ))
    fig.update_layout(
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                   range=[-1.5, 1.5]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                   range=[-1.5, 1.5], scaleanchor="x", scaleratio=1),
    )
    return fig


def render_pub_sunburst(df_physics: pd.DataFrame,
                        cfg: Dict[str, Any]) -> go.Figure:
    """Sunburst hierarchy: Root → Beam Profile → Configuration, sized by Melt Pool Depth."""
    beam_profiles = df_physics["Beam Profile"].tolist()
    models = [get_config_display_name(m) for m in df_physics["Configuration"].tolist()]
    pool_depth = df_physics["Melt Pool Depth (µm)"].astype(float).tolist()

    labels = ["Root"] + list(dict.fromkeys(beam_profiles)) + models
    parents = [""] + ["Root"] * len(dict.fromkeys(beam_profiles)) + beam_profiles
    values = [0.0] + [0.0] * len(dict.fromkeys(beam_profiles)) + pool_depth

    fig = go.Figure(go.Sunburst(
        labels=labels, parents=parents, values=values, branchvalues="total",
        textfont=dict(family=cfg["font_family"], size=cfg["font_size"]),
    ))
    fig.update_layout(font=dict(family=cfg["font_family"], size=cfg["font_size"]),
                      width=cfg["width"], height=cfg["height"])
    return fig


def render_pub_sankey(df_physics: pd.DataFrame,
                      cfg: Dict[str, Any]) -> go.Figure:
    """Sankey diagram: Configuration → Defect Risk Level."""
    models = [get_config_display_name(m) for m in df_physics["Configuration"].tolist()]
    risk_levels = df_physics["Defect Risk Level"].tolist()
    pool_depth = df_physics["Melt Pool Depth (µm)"].astype(float).tolist()

    risk_unique = sorted(set(risk_levels))
    labels = models + risk_unique
    source, target, value = [], [], []
    for i, (m, s) in enumerate(zip(models, risk_levels)):
        source.append(i)
        target.append(len(models) + risk_unique.index(s))
        value.append(pool_depth[i])  # weight by Melt Pool Depth

    fig = go.Figure(go.Sankey(
        node=dict(label=labels, pad=15, thickness=20, line=dict(color="black", width=0.5)),
        link=dict(source=source, target=target, value=value),
    ))
    fig.update_layout(font=dict(family=cfg["font_family"], size=cfg["font_size"]),
                      width=cfg["width"], height=cfg["height"])
    return fig


# ============================================================================
# v6.3 — NUMERICAL MODELS PHYSICS TAB RENDERER
# ============================================================================
def render_numerical_models_physics_tab(theme: Optional[Dict[str, Any]] = None) -> None:
    """Render the 6 configurations' physics as an editable table + radar chart.

    v6.3.7 (Laser-AM aligned):
      * Radar chart uses 4 laser-AM metrics (Irradiance, Scan Speed,
        Melt Pool Depth, IMC Thickness) — all fields that exist in
        NUMERICAL_CONFIGS_PHYSICS.
      * Defect risk level derived from spatter_risk + porosity_risk
        (3-level ordinal: High / Medium / Low).
      * Toggle to merge VLM-extracted observations from the sidebar analysis
        into the physics dict.  When enabled, the table and similarity
        matrices reflect what the VLM saw in the uploaded figures (e.g.
        beam profile, material system, melt pool depth, IMC thickness,
        defect risk), so a 7B vs 30B VLM will produce measurably
        different similarity scores.  Falls back to hardcoded physics
        when no VLM analysis has run.
    """
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]

    st.header("Computational Physics of Laser-Processing Configurations")
    st.caption(
        "Generic n-component, m-phase multiphysics phase-field framework for "
        "laser-material interaction. Configurations A–F are pre-configured "
        "instances; additional configurations are discovered dynamically from "
        "the sidebar JSON "
        "uploader. The conceptual configurator below renders the governing "
        "PDE set for any user-chosen n and m.")

    # =====================================================================
    # v6.5: CONCEPTUAL PHASE-FIELD PHYSICS CONFIGURATOR
    # ---------------------------------------------------------------------
    # Renders the generic multiphase-field governing equations (Cahn-Hilliard,
    # Allen-Cahn, heat, Navier-Stokes, free energy) for user-chosen n and m.
    # This is the conceptual layer that sits above the specific Configs. A-F
    # instances — it shows the framework, not particular instantiations.
    # =====================================================================
    with st.expander("Conceptual Phase-Field Physics: m Phases & n Components",
                     expanded=False):
        col1, col2, col3 = st.columns(3)
        with col1:
            n_components = st.number_input(
                "Number of components (n)", min_value=1, max_value=10,
                value=4, key="pf_n_components")
        with col2:
            m_phases = st.number_input(
                "Number of phases (m)", min_value=1, max_value=10,
                value=2, key="pf_m_phases")
        with col3:
            st.markdown("**System size**")
            n_indep = max(1, n_components - 1)
            st.markdown(
                f"- Cahn-Hilliard: **{n_indep}**\n"
                f"- Allen-Cahn: **{m_phases}**\n"
                f"- Heat + NS: **2**\n"
                f"- **Total PDEs: {n_indep + m_phases + 2}**")
        render_equations_panel(int(n_components), int(m_phases))

    # =====================================================================
    # v6.5: FFT MECHANICAL SOLVER RESULTS PANEL
    # ---------------------------------------------------------------------
    # If the user has run the FFT solver (sidebar toggle + "Run FFT Inference"
    # button), display the elastic energy, stress, eigenstrain, and stiffness
    # heatmaps here, above the per-configuration instance table.
    # =====================================================================
    fft_results = st.session_state.get("fft_results")
    fft_params = st.session_state.get("fft_params")
    if (fft_results and fft_params
            and st.session_state.get("enable_fft_solver", False)):
        st.markdown("---")
        st.markdown("### FFT Mechanical Solver Results")
        st.caption(
            f"Elastic energy computed via FFT (Numba JIT) for "
            f"{fft_params['n_components']}-component, "
            f"{fft_params['m_phases']}-phase system. "
            f"Grid: {fft_results['elastic_energy'].shape}")
        with st.expander("Extracted FFT Parameters", expanded=False):
            st.json(fft_params)
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Elastic Energy Density E_mech(x)**")
            E_mech = fft_results["elastic_energy"]
            fig_energy = px.imshow(
                E_mech, color_continuous_scale="Viridis",
                title="Elastic Energy Density (J/m^3)", aspect="auto")
            fig_energy.update_layout(height=400)
            st.plotly_chart(fig_energy, width="stretch")
        with col2:
            st.markdown("**Stress Component sigma_xx**")
            stress_xx = fft_results["stress"][0, 0]
            fig_stress = px.imshow(
                stress_xx, color_continuous_scale="RdBu_r",
                title="Normal Stress sigma_xx (Pa)", aspect="auto")
            fig_stress.update_layout(height=400)
            st.plotly_chart(fig_stress, width="stretch")
        col3, col4 = st.columns(2)
        with col3:
            st.markdown("**Eigenstrain trace**")
            eigen_trace = (fft_results["eigenstrain"][0, 0]
                           + fft_results["eigenstrain"][1, 1])
            fig_eigen = px.imshow(
                eigen_trace, color_continuous_scale="Plasma",
                title="Eigenstrain Trace", aspect="auto")
            fig_eigen.update_layout(height=400)
            st.plotly_chart(fig_eigen, width="stretch")
        with col4:
            st.markdown("**Stiffness C_1111(x)**")
            stiff_1111 = fft_results["stiffness_field"][0, 0, 0, 0]
            fig_stiff = px.imshow(
                stiff_1111, color_continuous_scale="Cividis",
                title="Stiffness Component (Pa)", aspect="auto")
            fig_stiff.update_layout(height=400)
            st.plotly_chart(fig_stiff, width="stretch")
        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Peak Elastic Energy", f"{E_mech.max():.2e} J/m^3")
        sc2.metric("Mean Elastic Energy", f"{E_mech.mean():.2e} J/m^3")
        sc3.metric("Peak Stress sigma_xx", f"{stress_xx.max():.2e} Pa")
        sc4.metric("Grid Resolution", f"{E_mech.shape[0]}x{E_mech.shape[1]}")
        exp_col1, exp_col2 = st.columns(2)
        with exp_col1:
            energy_df = pd.DataFrame(E_mech)
            st.download_button(
                "Download Elastic Energy (CSV)",
                data=energy_df.to_csv().encode("utf-8"),
                file_name="fft_elastic_energy.csv", mime="text/csv",
                key="dl_fft_energy_csv")
        with exp_col2:
            st.download_button(
                "Download FFT Parameters (JSON)",
                data=json.dumps(fft_params, indent=2).encode("utf-8"),
                file_name="fft_parameters.json", mime="application/json",
                key="dl_fft_params_json")

    st.markdown("---")
    st.subheader(f"Laser-Processing Configurations ({len(get_dynamic_config_names())})")
    st.caption(
        "Each configuration is an instantiation of the generic m-phase, "
        "n-component framework above. Hardcoded values come from "
        "`NUMERICAL_CONFIGS_PHYSICS`; the sidebar uploader "
        "(`model_physics_overrides.json`) overrides them at runtime and can "
        "add entirely new configurations (Config. G, H, ...).")

    # --- v6.3.7/9: VLM-enrichment toggle -----------------------------------
    use_vlm = st.checkbox(
        "🔍 Include VLM-extracted observations from uploaded images",
        value=False,
        help=(
            "Merge physics observations extracted from uploaded figures "
            "into the analysis.  The sidebar VLM (Multi-image or Ollama-VL) "
            "produces config_descriptions like 'Config. A: boundary layer, "
            "S/L=4:1, ~59 MPa stress'; this toggle parses them and feeds "
            "them into the similarity matrices so a better VLM produces "
            "measurably different scores."
        ),
    )
    if use_vlm:
        # v6.3.9: Build the physics dict via `merge_vlm_with_defaults`,
        # which overlays VLM observations on top of the hardcoded
        # NUMERICAL_CONFIGS_PHYSICS and tags each row with `_vlm_source`
        # so the table can show which rows came from the VLM vs. the
        # hardcoded manuscript values.  Falls back to hardcoded physics
        # when the VLM omitted `config_descriptions`.
        sidebar_analysis = st.session_state.get("last_query_analysis")
        vlm_descs = getattr(sidebar_analysis, "config_descriptions", {}) if sidebar_analysis else {}
        if vlm_descs:
            all_physics = merge_vlm_with_defaults(vlm_descs)
            # Merge with any user-uploaded JSON overrides too (these take
            # priority over both hardcoded and VLM observations for the
            # fields they specify, consistent with v6.3 design).
            user_overrides = st.session_state.get("model_physics_overrides", {}) or {}
            for m, ov in user_overrides.items():
                if m in all_physics and isinstance(ov, dict):
                    for k, v in ov.items():
                        if k == "vlm_description":
                            continue  # already merged via VLM path
                        all_physics[m][k] = v
            _has_vlm = any(
                p.get("_vlm_source") == "vlm+hardcoded"
                for p in all_physics.values()
            )
            if _has_vlm:
                _vlm_count = sum(
                    1 for p in all_physics.values()
                    if p.get("_vlm_source") == "vlm+hardcoded"
                )
                st.info(
                    f"✅ Using VLM-enriched physics: {_vlm_count} of 6 configurations "
                    f"carry VLM observations (tagged `_vlm_source = vlm+hardcoded`)."
                )
            else:
                st.warning(
                    "VLM enrichment is ON, but the sidebar VLM returned no "
                    "per-configuration descriptions.  Falling back to hardcoded "
                    "physics.  See the sidebar diagnostic ('🖼️ VLM described "
                    "N configuration(s)' or '⚠️ VLM returned NO per-configuration "
                    "descriptions') for the root cause."
                )
        else:
            # No VLM analysis has run yet — use the unmodified hardcoded
            # physics so the tab is never empty.
            all_physics = get_all_config_physics()
            st.warning(
                "VLM enrichment is ON, but no VLM analysis has been run yet. "
                "Run the sidebar VLM analysis on uploaded figures first "
                "(Upload manuscript figures → Analyze & Expand Ontology), "
                "then come back and re-toggle.  Showing hardcoded physics."
            )
    else:
        all_physics = get_all_config_physics()
        st.caption("Using hardcoded physics values only.")

    # --- Helper: side branch suppression level ---
    def _defect_risk_level(physics: Dict[str, Any]) -> str:
        # Derive a 3-level ordinal defect-risk label from spatter/porosity risk.
        _rank = {"high": 2, "medium": 1, "low": 0}
        spatter = _rank.get(str(physics.get("spatter_risk", "Low")).lower(), 0)
        porosity = _rank.get(str(physics.get("porosity_risk", "Low")).lower(), 0)
        score = spatter + porosity
        if score >= 3:
            return "High"
        if score <= 1:
            return "Low"
        return "Medium"

    # --- Helper: S/L ratio display string ---
    def _sl_ratio_str(ratio: float) -> str:
        """Convert a float s_l_ratio back to a readable 'S:L' string."""
        # Handle the known ratios exactly
        ratio_map = {4.0: "4:1", 0.667: "2:3", 1.5: "3:2", 0.25: "1:4"}
        for key, label in ratio_map.items():
            if abs(ratio - key) < 0.01:
                return label
        # Fallback: show as fraction
        if ratio > 0:
            return f"{ratio:.3f}:1"
        return "?:1"

    # --- Compact table ---
    table_rows = []
    for name in get_dynamic_config_names():
        p = all_physics[name]
        risk_level = _defect_risk_level(p)
        table_rows.append({
            "Configuration": name,
            "Beam Profile": p.get("beam_profile", "?"),
            "Material System": p.get("material_system", "?"),
            "State": p.get("state", "?"),
            "Laser Power (W)": f"{float(p.get('laser_power_w', 0)):.1f}",
            "Scan Speed (mm/s)": f"{float(p.get('scan_speed_mm_s', 0)):.1f}",
            "Melt Pool Depth (µm)": f"{float(p.get('melt_pool_depth_um', 0)):.1f}",
            "IMC Thickness (µm)": f"{float(p.get('imc_thickness_um', 0)):.1f}",
            "Spatter Risk": p.get("spatter_risk", "?"),
            "Porosity Risk": p.get("porosity_risk", "?"),
            "Defect Risk Level": risk_level,
        })
    table_df = pd.DataFrame(table_rows)
    st.dataframe(display_config_dataframe(table_df),
                 width="stretch", hide_index=True)

    # --- Full physics as expandable per-configuration cards ---
    st.markdown("### Detailed Physics per Configuration")
    for name in get_dynamic_config_names():
        p = all_physics[name]
        with st.expander(
            f"{get_config_display_name(name)} — "
            f"{display_config_description(name, p.get('description', ''))}",
            expanded=False,
        ):
            detail_rows = [
                {"Field": k, "Value": display_config_text(str(v))}
                for k, v in p.items() if k != "description"
            ]
            st.dataframe(pd.DataFrame(detail_rows), width="stretch", hide_index=True)
            if p.get("vlm_field_evidence"):
                st.markdown("**VLM evidence audit**")
                audit_rows = []
                for field_name, evidence in p["vlm_field_evidence"].items():
                    if isinstance(evidence, dict) and evidence.get("evidence_id") != "not_found":
                        audit_rows.append({
                            "Assigned field": field_name,
                            "Evidence ID": evidence.get("evidence_id", ""),
                            "Confidence": evidence.get("confidence", ""),
                            "Source quote": evidence.get("quote", ""),
                        })
                if audit_rows:
                    st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)
                else:
                    st.caption("No field-level VLM assignments passed the evidence checks.")

    # --- v6.3.6: shared customization panel for the radar + heatmap below ---
    rh_cfg = render_radar_heatmap_style_panel(list(NUMERICAL_CONFIG_NAMES))

    # --- Radar chart comparing the 6 configurations on normalized key metrics ---
    st.markdown("### Normalized Configuration Comparison (Radar)")
    # Laser-AM metrics: Laser Power, Scan Speed, Melt Pool Depth, IMC Thickness
    radar_metrics = [
        ("laser_power_w", "Irradiance"),
        ("scan_speed_mm_s", "Scan Speed"),
        ("melt_pool_depth_um", "Melt Pool Depth"),
        ("imc_thickness_um", "IMC Thickness"),
    ]
    # Normalize each metric to [0, 1] across the 6 configurations
    raw_values = {label: [] for _, label in radar_metrics}
    for name in get_dynamic_config_names():
        p = all_physics[name]
        for field, label in radar_metrics:
            raw_values[label].append(float(p.get(field, 0.0)))
    norm_values = {}
    for label, vals in raw_values.items():
        vmax = max(vals) if vals and max(vals) > 0 else 1.0
        vmin = min(vals) if vals else 0.0
        rng = max(vmax - vmin, 1e-9)
        norm_values[label] = [(v - vmin) / rng for v in vals]

    # v6.3.6: model toggle (declutter), colorblind-safe palette, and
    # semi-transparent fills with crisp full-opacity outlines.
    sel_models = rh_cfg["radar_models"] or [
        get_config_display_name(m) for m in NUMERICAL_CONFIG_NAMES]
    palette = _OKABE_ITO_PALETTE if rh_cfg["radar_colorblind"] else None
    grid_col = "rgba(120,120,120,0.35)" if rh_cfg["radar_grid"] else "rgba(0,0,0,0)"
    fig = go.Figure()
    for i, name in enumerate(NUMERICAL_CONFIG_NAMES):
        if get_config_display_name(name) not in sel_models:
            continue
        r_vals = [norm_values[label][i] for _, label in radar_metrics]
        r_vals_closed = r_vals + [r_vals[0]]
        theta = [label for _, label in radar_metrics] + [radar_metrics[0][1]]
        if palette:
            trace_color = palette[i % len(palette)]
            fig.add_trace(go.Scatterpolar(
                r=r_vals_closed,
                theta=theta,
                fill="toself",
                name=get_config_display_name(name),
                fillcolor=_hex_to_rgba(trace_color, rh_cfg["radar_fill_opacity"]),
                line=dict(width=rh_cfg["radar_line_width"], color=trace_color),
                marker=dict(size=5),
            ))
        else:
            fig.add_trace(go.Scatterpolar(
                r=r_vals_closed,
                theta=theta,
                fill="toself",
                name=get_config_display_name(name),
                opacity=rh_cfg["radar_fill_opacity"],
                line=dict(width=rh_cfg["radar_line_width"]),
                marker=dict(size=5),
            ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True, range=[0, 1.05],
                showgrid=rh_cfg["radar_grid"], gridcolor=grid_col, gridwidth=1,
                tickfont=dict(size=rh_cfg["radar_radial_size"]),
            ),
            angularaxis=dict(
                showgrid=rh_cfg["radar_grid"], gridcolor=grid_col, gridwidth=1,
                tickfont=dict(size=rh_cfg["radar_axis_size"]),
            ),
        ),
        showlegend=True,
        legend=dict(
            font=dict(size=rh_cfg["radar_legend_size"]),
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="rgba(120,120,120,0.5)",
            borderwidth=1,
            x=1.02, xanchor="left", y=0.95,
        ),
        title=dict(
            text="Normalized Physics Comparison Across Configurations",
            font=dict(size=rh_cfg["radar_title_size"], color="black"),
            x=0.5, xanchor="center",
        ),
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
        font=dict(family=rh_cfg["font_family"],
                  color=theme.get("font", "#000000")),
        height=rh_cfg["radar_height"],
        margin=dict(l=40, r=130, t=70, b=40),
    )
    st.plotly_chart(fig, width="stretch")
    _render_rh_export(fig, "model_radar", rh_cfg,
                      height=rh_cfg["radar_height"])

    # --- Physics-based model association (v6.3.5: hybrid block-wise) ---
    st.markdown("### Physics-Based Configuration Association (Hybrid)")
    alpha = st.session_state.get("qdwa_sim_alpha", 0.4)
    st.caption(
        f"Block-wise hybrid similarity. Numeric physics uses normalized cosine "
        f"similarity; the structural block compares beam profile and defect risk. "
        f"When VLM observations are available, the combined score also includes "
        f"a missing-data-aware VLM block (default VLM weight 0.20; categorical "
        f"weight α={alpha:.2f}). The VLM evidence-coverage panel shows how many "
        f"of seven observation fields are jointly available for each pair."
    )
    assoc_df = compute_physics_based_model_association(all_physics)
    st.dataframe(display_config_dataframe(assoc_df),
                 width="stretch", hide_index=True)

    # --- v6.3.5/v6.3.7: Three- or four-panel similarity heatmap ---
    st.markdown("#### Similarity Heatmap")
    # v6.3.7: When VLM observations are present (the use_vlm toggle is on
    # AND the sidebar VLM actually produced config_descriptions), we render
    # a 4-panel grid (numeric / categorical / vlm / combined).  Otherwise
    # we fall back to the original 3-panel layout so non-VLM users see the
    # same view as before.
    _VLM_SIM_FIELDS = (
        "vlm_beam_profile", "vlm_material_system", "vlm_state",
        "vlm_laser_power_w", "vlm_scan_speed_mm_s",
        "vlm_melt_pool_depth_um", "vlm_imc_thickness_um",
        "vlm_spatter_risk", "vlm_porosity_risk",
    )
    _has_vlm_obs = any(
        any(
            p.get(k) is not None
            and not (isinstance(p.get(k), str) and
                     p.get(k).strip().lower() in
                     {"", "none", "null", "unknown", "not_visible",
                      "not visible", "n/a", "na"})
            for k in _VLM_SIM_FIELDS
        )
        for p in all_physics.values()
    )
    # v6.6: computed here (once) so the caption can describe the categorical
    # block from the data instead of hard-coded pair names.
    blocks = physics_similarity_hybrid(all_physics, alpha)
    if _has_vlm_obs:
        st.caption(
            "Block-wise hybrid similarity. **Left**: numeric physics. "
            "**Center-left**: structural similarity from the baseline beam "
            "profile and defect-risk fields. **Center-right**: pairwise "
            "similarity from explicitly extracted VLM observations. The next "
            "panel reports the fraction of nine VLM fields jointly available "
            "for each pair, and the next reports their joint evidence confidence; "
            "missing fields are excluded rather than treated as "
            "zero. The final panel is the weighted convex blend. Scores reflect "
            "extracted evidence, not model size or an assumed VLM accuracy ranking."
        )
    else:
        st.caption(
            "Left: numeric physics similarity (Irradiance, Scan Speed, Melt Pool Depth, "
            "IMC Thickness). Center: structural (categorical) similarity "
            "— 1.0 if same beam profile + defect-risk level, 0.0 otherwise. "
            "Right: combined score. "
            f"{describe_categorical_blocks(blocks['categorical'])} "
            "Enable the VLM toggle above (after running the sidebar VLM "
            "analysis on uploaded figures) to add a 4th VLM-derived panel."
        )
    if _has_vlm_obs:
        heat_specs = [
            ("numeric", "Numeric physics similarity"),
            ("categorical", "Structural (categorical) similarity"),
            ("vlm", "VLM observation similarity"),
            ("vlm_coverage", "VLM evidence coverage"),
            ("vlm_confidence", "VLM evidence confidence"),
            ("combined", f"Combined (α={alpha:.2f}, VLM-weighted)"),
        ]
    else:
        heat_specs = [
            ("numeric", "Numeric physics similarity"),
            ("categorical", "Structural (categorical) similarity"),
            ("combined", f"Combined (α={alpha:.2f})"),
        ]
    _heat_cmaps = {
        "Viridis": "Viridis", "Cividis": "Cividis", "Magma": "Magma",
        "Inferno": "Inferno", "Plasma": "Plasma", "Turbo": "Turbo",
    }
    heat_figs: Dict[str, go.Figure] = {}
    n_panels = len(heat_specs)
    heat_cols = st.columns(n_panels)
    for idx, (key, title) in enumerate(heat_specs):
        with heat_cols[idx]:
            mat = blocks[key]
            z = mat.values

            # 1. Handle Editable Labels
            custom_labels_str = rh_cfg.get("heat_custom_labels", "")
            if custom_labels_str:
                parsed_labels = [l.strip() for l in custom_labels_str.split(",") if l.strip()]
                # v6.6: must match the matrix, not a hard-coded 6 — with a
                # user-added configuration (Config. G) the default six labels
                # made px.imshow raise "length of the y vector must match".
                if len(parsed_labels) == len(mat.columns):
                    xl = parsed_labels
                    yl = parsed_labels
                else:
                    xl = mat.columns.tolist()
                    yl = mat.index.tolist()
            else:
                xl = mat.columns.tolist()
                yl = mat.index.tolist()
            # v6.6: render-only labels — the matrix keeps its internal keys
            xl = [get_config_display_name(str(c)) for c in xl]
            yl = [get_config_display_name(str(c)) for c in yl]

            # 2. Calculate dynamic figure size to force exact square cell dimensions
            cell_px = rh_cfg.get("heat_cell_size", 70)
            margin_px = rh_cfg.get("heat_fig_margin", 40)
            dyn_width = cell_px * len(xl) + margin_px * 2 + 50
            dyn_height = cell_px * len(yl) + margin_px * 2 + 50

            fig_h = px.imshow(
                z, x=xl, y=yl, zmin=0.0, zmax=1.0,
                color_continuous_scale=_heat_cmaps[rh_cfg["heat_cmap"]],
                title=title,
            )

            # 3. Apply auto-contrast annotations with new font settings
            if rh_cfg["heat_autocontrast"]:
                annots = _heatmap_cell_annotations(z, xl, yl, rh_cfg["heat_annot_size"], rh_cfg["heat_precision"])
                for a in annots:
                    a["font"]["family"] = rh_cfg.get("heat_annot_font", "Arial")
                    a["font"]["weight"] = rh_cfg.get("heat_annot_weight", "normal")
                fig_h.update_layout(annotations=annots)
            else:
                fig_h.update_traces(
                    text=[[f"{v:.{rh_cfg['heat_precision']}f}" for v in row] for row in np.asarray(z, dtype=float)],
                    texttemplate="%{text}",
                    textfont=dict(
                        size=rh_cfg["heat_annot_size"], color="black",
                        family=rh_cfg.get("heat_annot_font", "Arial"),
                    )
                )

            # 4. Apply cell borders and dynamic sizing
            border_col = rh_cfg.get("heat_border_color", "#FFFFFF")
            border_w = rh_cfg.get("heat_border_width", 1)

            fig_h.update_layout(
                height=dyn_height,
                width=dyn_width,
                margin=dict(l=margin_px, r=margin_px + (70 if rh_cfg["heat_colorbar"] else 15),
                            t=margin_px + 10, b=margin_px + 30),
                font=dict(family=rh_cfg["font_family"], size=11, color="black"),
                title=dict(font=dict(size=13, color="black"), x=0.5, xanchor="center"),
                xaxis=dict(
                    tickangle=rh_cfg["heat_xtick_angle"],
                    tickfont=dict(size=max(8, rh_cfg["heat_annot_size"] - 1), family=rh_cfg.get("heat_annot_font", "Arial")),
                    showgrid=True, gridcolor=border_col, gridwidth=border_w
                ),
                yaxis=dict(
                    tickfont=dict(size=max(8, rh_cfg["heat_annot_size"] - 1), family=rh_cfg.get("heat_annot_font", "Arial")),
                    showgrid=True, gridcolor=border_col, gridwidth=border_w
                ),
                coloraxis=dict(showscale=rh_cfg["heat_colorbar"]),
            )

            # 5. Render with use_container_width=False to respect our exact pixel calculations
            st.plotly_chart(fig_h, width=dyn_width, use_container_width=False)
            heat_figs[title] = fig_h

    # Export the chosen panel at high DPI (SVG vector + PNG).
    st.markdown("##### Export Heatmap Panel")
    exp_c1, exp_c2 = st.columns([1, 3])
    with exp_c1:
        heat_panel_sel = st.selectbox("Panel to export:", list(heat_figs.keys()),
                                      key="rh_heat_export_sel")
    with exp_c2:
        _render_rh_export(heat_figs[heat_panel_sel], "similarity_heatmap",
                          rh_cfg, height=rh_cfg["heat_panel_height"])

    # --- v6.3.5: Diverging difference heatmap (combined − numeric) ---
    st.markdown("#### Diverging Difference: Combined − Numeric")
    st.caption(
        "Red cells: categorical features **increase** similarity (structurally-"
        "alike pairs that the numeric block missed). Blue cells: categorical "
        "features **decrease** similarity (structurally-different pairs that "
        "happen to be numerically close). This is the scientifically "
        "informative plot — it's where 'same physics, different beam profile' "
        "and 'same beam profile, different physics' become visible."
    )
    diff_matrix = (blocks["combined"] - blocks["numeric"]).values
    fig_diff = px.imshow(
        diff_matrix,
        x=[get_config_display_name(str(c)) for c in blocks["combined"].columns.tolist()],
        y=[get_config_display_name(str(c)) for c in blocks["combined"].index.tolist()],
        zmin=-0.5, zmax=0.5,
        color_continuous_scale="RdBu_r",
        text_auto=".2f",
        title=f"Δ = S_combined − S_numeric (α={alpha:.2f})",
    )
    fig_diff.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=40, b=10),
        font=dict(size=11),
    )
    st.plotly_chart(fig_diff, width="stretch")

    # --- v6.3.4: CSV exports (physics.csv + similarity.csv) ---
    st.markdown("### Export Data as CSV")
    physics_csv_df = build_physics_csv_dataframe(all_physics)
    similarity_csv_df = assoc_df.copy()
    csv_col1, csv_col2, csv_col3 = st.columns(3)
    with csv_col1:
        st.download_button(
            "⬇️ Download physics.csv",
            data=display_config_dataframe(physics_csv_df).to_csv(index=False).encode("utf-8"),
            file_name="physics.csv",
            mime="text/csv",
        )
    with csv_col2:
        st.download_button(
            "⬇️ Download similarity.csv",
            data=display_config_dataframe(similarity_csv_df).to_csv(index=False).encode("utf-8"),
            file_name="similarity.csv",
            mime="text/csv",
        )
    with csv_col3:
        physics_json = json.dumps(all_physics, indent=2, default=str)
        st.download_button(
            "⬇️ Download physics.json",
            data=physics_json.encode("utf-8"),
            file_name="numerical_models_physics_current.json",
            mime="application/json",
        )

    # --- v6.3.4: Publication-Quality Visualization Suite ---
    st.markdown("### Publication-Quality Visualization Suite")
    st.caption(
        "All charts below share a centralized style configuration. Adjust the "
        "panel above to match your target journal (Nature, Elsevier, ACS, etc.) "
        "and every chart updates instantly. SVG (vector) and high-DPI PNG "
        "exports are available for each figure."
    )
    pub_cfg = render_publication_style_panel()
    viz_choice = st.selectbox(
        "Select visualization:",
        ["Radar Chart (Normalized Profile)",
         "Grouped Bar Chart (Absolute Values)",
         "Similarity Network (Top Match)",
         "Sunburst Hierarchy (Beam Profile → Configuration)",  # Updated
         "Sankey Diagram (Configuration → Defect Risk)"],     # Updated
        key="pub_viz_select",
    )
    if viz_choice.startswith("Radar"):
        fig = render_pub_radar_chart(physics_csv_df, pub_cfg)
        fig = apply_publication_style(fig, pub_cfg, "Normalized Physics Profile (Radar)")
        st.plotly_chart(fig, width="stretch")
        render_export_buttons(fig, "radar_chart", pub_cfg)
    elif viz_choice.startswith("Grouped Bar"):
        fig = render_pub_grouped_bar(physics_csv_df, pub_cfg)
        fig = apply_publication_style(fig, pub_cfg, "Absolute Physics Metrics Comparison")
        st.plotly_chart(fig, width="stretch")
        render_export_buttons(fig, "grouped_bar", pub_cfg)
    elif viz_choice.startswith("Similarity Network"):
        fig = render_pub_similarity_network(similarity_csv_df, pub_cfg)
        fig = apply_publication_style(fig, pub_cfg, "Configuration Similarity Network (Top Match)")
        st.plotly_chart(fig, width="stretch")
        render_export_buttons(fig, "similarity_network", pub_cfg)
    elif viz_choice.startswith("Sunburst"):
        fig = render_pub_sunburst(physics_csv_df, pub_cfg)
        st.plotly_chart(fig, width="stretch")
        render_export_buttons(fig, "sunburst", pub_cfg)
    elif viz_choice.startswith("Sankey"):
        fig = render_pub_sankey(physics_csv_df, pub_cfg)
        st.plotly_chart(fig, width="stretch")
        render_export_buttons(fig, "sankey", pub_cfg)


# ============================================================================
# v6.3.3 — PHYSICS-BASED MODEL ASSOCIATION
# ----------------------------------------------------------------------------
# Computes similarity between models based on their numerical physics
# parameters (laser irradiance, scan speed, melt pool depth, IMC thickness)
# rather than abstract text embeddings.
# ============================================================================
# ============================================================================
# v6.3.5 — HYBRID PHYSICS SIMILARITY (block-wise numeric + categorical)
# ----------------------------------------------------------------------------
# Strategy A from the design brief: compute numeric cosine and categorical
# cosine as SEPARATE blocks, then combine via a convex blend:
#   S_combined = (1-α)·S_numeric + α·S_categorical
# This avoids the scale-coupling problem of naive one-hot concatenation
# (where 7 numeric dims dominate 4 categorical dims) and gives three
# interpretable matrices for free.
# ============================================================================

# Numeric features used for the numeric similarity block.
# Constant numeric features are dropped automatically
# automatically by `keep = Xnum_raw.std(axis=0) > 0`.
_HYBRID_NUMERIC_FEATURES: List[str] = [
    "laser_power_w",
    "scan_speed_mm_s",
    "melt_pool_depth_um",
    "imc_thickness_um",
]
# NOTE: categorical features (beam_profile, defect_risk_level) are NOT in
# the numeric block — they're captured via one-hot + ordinal encoding in the
# categorical block to avoid double-counting.

# 3-level ordinal collapse of spatter_risk + porosity_risk → defect_risk_level
_RISK_ORDINAL = {"High": 1.0, "Medium": 0.5, "Low": 0.0}


def _derive_defect_risk_level(physics: Dict[str, Any]) -> str:
    """Derive a 3-level ordinal defect-risk label from spatter/porosity risk."""
    _rank = {"high": 2, "medium": 1, "low": 0}
    spatter = _rank.get(str(physics.get("spatter_risk", "Low")).lower(), 0)
    porosity = _rank.get(str(physics.get("porosity_risk", "Low")).lower(), 0)
    score = spatter + porosity
    if score >= 3:
        return "High"
    if score <= 1:
        return "Low"
    return "Medium"


def _minmax_normalize_cols(X: np.ndarray) -> np.ndarray:
    """Column-wise Min-Max to [0, 1]; zero-variance columns → 0 (safe)."""
    if X.size == 0:
        return X
    lo = X.min(axis=0)
    hi = X.max(axis=0)
    rng = hi - lo
    rng[rng == 0] = 1.0
    return (X - lo) / rng


def _cosine_matrix(X: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity for a non-negative feature matrix."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    Xu = X / norms
    return np.clip(Xu @ Xu.T, 0.0, 1.0)


def physics_similarity_hybrid(
    model_physics: Dict[str, Dict[str, Any]],
    categorical_weight: float = 0.4,
    vlm_weight: float = 0.2,
) -> Dict[str, pd.DataFrame]:
    """Compute numeric, categorical, VLM-observation and combined similarities.

    The VLM block uses pairwise, missing-data-aware comparisons:
      * categorical observations: exact agreement (1) / disagreement (0);
      * process/numeric fields: exponential distance with field-specific scales;
      * each field's contribution is weighted by the lower confidence of its
        two provenance records.

    A feature contributes only when BOTH configurations have an explicit VLM
    observation for it. Missing values are never converted to zero and never
    replaced with hardcoded physics. ``vlm_coverage`` reports the fraction of
    nine possible fields jointly compared; ``vlm_confidence`` reports the mean
    joint provenance confidence.
    """
    names = list(model_physics.keys())
    n = len(names)
    if n == 0:
        empty = pd.DataFrame(index=names, columns=names, dtype=float)
        return {k: empty.copy() for k in
                ("numeric", "categorical", "vlm", "vlm_coverage", "vlm_confidence", "combined")}

    # --- Numeric physics block ---
    def _safe_float(value: Any) -> float:
        try:
            result = float(value)
            return result if np.isfinite(result) else 0.0
        except (TypeError, ValueError):
            return 0.0

    Xnum_raw = np.array(
        [[_safe_float(model_physics[m].get(f, 0.0))
          for f in _HYBRID_NUMERIC_FEATURES] for m in names],
        dtype=float,
    )
    keep = Xnum_raw.std(axis=0) > 1e-12
    Xnum = _minmax_normalize_cols(Xnum_raw[:, keep])
    Snum = _cosine_matrix(Xnum) if Xnum.shape[1] else np.ones((n, n), dtype=float)

    # --- Categorical baseline block ---
    beams = sorted({
        str(model_physics[m].get("beam_profile", "Unknown"))
        for m in names
    })
    geom_onehot = np.array(
        [[1.0 if str(model_physics[m].get("beam_profile", "Unknown")) == b
          else 0.0 for b in beams] for m in names], dtype=float
    )
    risk_values = []
    for m in names:
        risk = _derive_defect_risk_level(model_physics[m])
        risk_values.append([float(_RISK_ORDINAL.get(risk, 0.0))])
    Xcat = np.hstack([geom_onehot, np.asarray(risk_values, dtype=float)])
    Scat = _cosine_matrix(Xcat)

    # --- VLM block: pairwise mixed-type comparison with explicit missingness ---
    categorical_fields = (
        ("vlm_beam_profile", "beam"),
        ("vlm_material_system", "material"),
        ("vlm_state", "state"),
        ("vlm_spatter_risk", "risk"),
        ("vlm_porosity_risk", "risk"),
    )
    numeric_fields = (
        ("vlm_laser_power_w", 100.0),
        ("vlm_scan_speed_mm_s", 500.0),
        ("vlm_melt_pool_depth_um", 75.0),
        ("vlm_imc_thickness_um", 3.0),
    )
    total_vlm_fields = len(categorical_fields) + len(numeric_fields)

    def _present(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, str):
            return value.strip().lower() not in {
                "", "none", "null", "unknown", "not_visible",
                "not visible", "n/a", "na"
            }
        try:
            return bool(np.isfinite(float(value)))
        except (TypeError, ValueError):
            return False

    def _cat_norm(value: Any, kind: str) -> str:
        value = str(value).strip().lower()
        value = re.sub(r"[_\s]+", " ", value)
        if kind == "beam":
            if "flat" in value and "top" in value:
                return "flat-top"
        if kind == "material":
            compact = value.replace(" ", "").replace("_", "")
            if compact in ("alsimg", "al-si-mg"):
                return "al-si-mg"
            if compact in ("snagcu", "sn-ag-cu"):
                return "sn-ag-cu"
            if "highentropy" in compact or compact == "hea":
                return "high entropy alloy"
        return value

    Svlm = np.zeros((n, n), dtype=float)
    Cvlm = np.zeros((n, n), dtype=float)
    Qvlm = np.zeros((n, n), dtype=float)

    def _field_confidence(physics: Dict[str, Any], field: str) -> float:
        field_name = field.removeprefix("vlm_")
        evidence = physics.get("vlm_field_evidence", {})
        if isinstance(evidence, dict):
            item = evidence.get(field_name, {})
            if isinstance(item, dict):
                try:
                    return float(np.clip(float(item.get("confidence", 0.0)), 0.0, 1.0))
                except (TypeError, ValueError):
                    return 0.0
        try:
            return float(np.clip(float(physics.get("vlm_confidence", 0.0)), 0.0, 1.0))
        except (TypeError, ValueError):
            return 0.0

    for i in range(n):
        pi = model_physics[names[i]]
        row_has_obs = any(_present(pi.get(field)) for field, _ in categorical_fields)
        row_has_obs = row_has_obs or any(
            _present(pi.get(field)) for field, _ in numeric_fields
        )
        if row_has_obs:
            Svlm[i, i] = 1.0
            observed_fields = [
                field for field, _ in categorical_fields + numeric_fields
                if _present(pi.get(field))
            ]
            Cvlm[i, i] = len(observed_fields) / float(total_vlm_fields)
            Qvlm[i, i] = (
                float(np.mean([_field_confidence(pi, f) for f in observed_fields]))
                if observed_fields else 0.0
            )

        for j in range(i + 1, n):
            pj = model_physics[names[j]]
            feature_scores: List[float] = []
            feature_weights: List[float] = []
            compared = 0

            for field, kind in categorical_fields:
                vi, vj = pi.get(field), pj.get(field)
                if _present(vi) and _present(vj):
                    feature_scores.append(
                        1.0 if _cat_norm(vi, kind) == _cat_norm(vj, kind)
                        else 0.0
                    )
                    feature_weights.append(min(
                        _field_confidence(pi, field), _field_confidence(pj, field)
                    ))
                    compared += 1

            for field, scale in numeric_fields:
                vi, vj = pi.get(field), pj.get(field)
                if _present(vi) and _present(vj):
                    delta = abs(float(vi) - float(vj))
                    feature_scores.append(float(np.exp(-delta / scale)))
                    feature_weights.append(min(
                        _field_confidence(pi, field), _field_confidence(pj, field)
                    ))
                    compared += 1

            coverage = compared / float(total_vlm_fields)
            weight_sum = float(np.sum(feature_weights))
            raw_score = (
                float(np.average(feature_scores, weights=feature_weights))
                if feature_scores and weight_sum > 0 else 0.0
            )
            confidence = float(np.mean(feature_weights)) if feature_weights else 0.0
            # Lower-confidence evidence should contribute less to the pair score.
            score = raw_score * confidence
            Svlm[i, j] = Svlm[j, i] = score
            Cvlm[i, j] = Cvlm[j, i] = coverage
            Qvlm[i, j] = Qvlm[j, i] = confidence

    has_vlm_signal = any(
        _present(p.get(field))
        for p in model_physics.values()
        for field, _ in categorical_fields + numeric_fields
    )

    # --- Convex blend. Keep all weights non-negative and sum to one. ---
    a = float(np.clip(categorical_weight, 0.0, 1.0))
    v = float(np.clip(vlm_weight, 0.0, 1.0 - a)) if has_vlm_signal else 0.0
    numeric_w = max(0.0, 1.0 - a - v)
    total = numeric_w + a + v
    if total <= 0:
        numeric_w, a, v, total = 1.0, 0.0, 0.0, 1.0
    numeric_w, cat_w, vlm_w = numeric_w / total, a / total, v / total
    Scomb = numeric_w * Snum + cat_w * Scat + vlm_w * Svlm

    def _df(matrix: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            np.round(np.clip(matrix, 0.0, 1.0), 4),
            index=names, columns=names,
        )

    return {
        "numeric": _df(Snum),
        "categorical": _df(Scat),
        "vlm": _df(Svlm),
        "vlm_coverage": _df(Cvlm),
        "vlm_confidence": _df(Qvlm),
        "combined": _df(Scomb),
    }


def physics_similarity_gower(
    model_physics: Dict[str, Dict[str, Any]],
    numeric_weight: float = 0.6,
) -> pd.DataFrame:
    """Gower mixed-type similarity (Strategy B).

    Per-feature normalized L1 for numeric, 0/1 match for categorical, then
    weighted average. Returns a single DataFrame indexed by model name.

    Parameters
    ----------
    numeric_weight : float
        w ∈ [0, 1]. w=0.6 → numeric gets 60% weight, categorical gets 40%.
    """
    names = list(model_physics.keys())
    n = len(names)
    if n < 2:
        return pd.DataFrame(index=names, columns=names, dtype=float)

    # Numeric block
    Xnum_raw = np.array(
        [[float(model_physics[m].get(f, 0.0)) for f in _HYBRID_NUMERIC_FEATURES]
         for m in names],
        dtype=float,
    )
    keep = Xnum_raw.std(axis=0) > 0
    Xnum = _minmax_normalize_cols(Xnum_raw[:, keep])

    # Numeric distance: mean over features of |x_i − x_j|
    Dnum = np.zeros((n, n))
    if Xnum.shape[1] > 0:
        for j in range(Xnum.shape[1]):
            col = Xnum[:, j:j + 1]
            Dnum += np.abs(col - col.T)
        Dnum /= Xnum.shape[1]

    # Categorical distance: 0 if same, 1 if different (mean over 2 cats)
    beam_vals = [model_physics[m].get("beam_profile", "") for m in names]
    risk_vals = [_derive_defect_risk_level(model_physics[m]) for m in names]
    Dcat = np.zeros((n, n))
    for vals in (beam_vals, risk_vals):
        for i in range(n):
            for k in range(n):
                if vals[i] != vals[k]:
                    Dcat[i, k] += 1.0
    Dcat /= 2.0

    w = float(np.clip(numeric_weight, 0.0, 1.0))
    D = w * Dnum + (1.0 - w) * Dcat
    S = np.clip(1.0 - D, 0.0, 1.0)
    return pd.DataFrame(np.round(S, 4), index=names, columns=names)


def compute_physics_based_model_association(
    models_data: Dict[str, Dict[str, Any]],
    categorical_weight: Optional[float] = None,
) -> pd.DataFrame:
    """Compute pairwise hybrid physics similarity between models.

    v6.3.5: Now uses block-wise hybrid similarity (numeric cosine ⊕
    categorical cosine) instead of numeric-only cosine. The returned
    DataFrame includes three similarity columns so the reviewer can see
    exactly *why* two models are close:
      - Physics Similarity:     the combined score (1-α)·num + α·cat
      - Numeric Similarity:     cosine on normalized numeric features
      - Categorical Similarity: cosine on one-hot beam profile ⊕ ordinal SB level

    Parameters
    ----------
    categorical_weight : float, optional
        α ∈ [0, 1]. If None, reads from ``st.session_state["qdwa_sim_alpha"]``
        (default 0.4, set by the QDWA customization panel slider).
    """
    model_names = list(models_data.keys())
    n_models = len(model_names)
    if n_models < 2:
        return pd.DataFrame(
            columns=["Model", "Similar To", "Physics Similarity",
                     "Numeric Similarity", "Categorical Similarity",
                     "Melt Pool Depth Diff (nm)", "IMC Thickness Diff (nm)"]
        )

    # Determine α: explicit arg → session_state → default 0.4
    if categorical_weight is None:
        categorical_weight = st.session_state.get("qdwa_sim_alpha", 0.4)

    # Compute the three similarity matrices
    blocks = physics_similarity_hybrid(models_data, categorical_weight)
    Scomb = blocks["combined"].values
    Snum = blocks["numeric"].values
    Scat = blocks["categorical"].values

    # Build the pairwise association table
    assoc_data = []
    for i, model_i in enumerate(model_names):
        for j, model_j in enumerate(model_names):
            if i != j:
                depth_i = float(models_data[model_i].get("melt_pool_depth_um", 0))
                depth_j = float(models_data[model_j].get("melt_pool_depth_um", 0))
                imc_i = float(models_data[model_i].get("imc_thickness_um", 0))
                imc_j = float(models_data[model_j].get("imc_thickness_um", 0))
                assoc_data.append({
                    "Model": model_i,
                    "Similar To": model_j,
                    "Physics Similarity": round(float(Scomb[i, j]), 4),
                    "Numeric Similarity": round(float(Snum[i, j]), 4),
                    "Categorical Similarity": round(float(Scat[i, j]), 4),
                    "Melt Pool Depth Diff (nm)": round(abs(depth_i - depth_j), 1),
                    "IMC Thickness Diff (nm)": round(abs(imc_i - imc_j), 1),
                })
    df = pd.DataFrame(assoc_data)
    return df.sort_values(["Model", "Physics Similarity"], ascending=[True, False]).reset_index(drop=True)


# ============================================================================
# v6.3.3 — NUMERICAL MODEL MoE ANALYZER (Qwen3-30B-A3B)
# ----------------------------------------------------------------------------
# Uses the Qwen3-30B-A3B MoE model (30B total params, ~3B active per token)
# for physics-grounded analysis of the 6 numerical models. The MoE
# architecture gives 30B-class quality with sub-7B inference latency.
# ============================================================================
class NumericalModelMoEAnalyzer:
    """Uses Qwen3-30B-A3B MoE for physics-grounded analysis of numerical models.

    The MoE architecture activates ~3B params per token, giving 30B-class
    quality with sub-7B latency — ideal for iterative physics reasoning.
    Loaded in 4-bit NF4 quantization (~18 GB VRAM).
    """

    def __init__(self, model_name: str = "Qwen/Qwen3-30B-A3B-Instruct"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self._loaded = False

    def _load_model(self) -> None:
        if self._loaded:
            return
        try:
            if AutoTokenizer is None or AutoModelForCausalLM is None:
                st.warning(
                    "transformers not installed. Install with: "
                    "pip install transformers accelerate bitsandbytes"
                )
                return
            st.info(f"⏳ Loading MoE model: `{self.model_name}`… (~18 GB VRAM at 4-bit NF4)")
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                device_map="auto",
                quantization_config=quantization_config,
                torch_dtype=torch.float16,
                trust_remote_code=True,
            )
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, trust_remote_code=True
            )
            self._loaded = True
            st.success(f"✅ MoE `{self.model_name}` loaded! (30B/3B active, 4-bit NF4)")
        except Exception as e:
            st.warning(f"⚠️ Failed to load MoE `{self.model_name}`: {e}")
            self._loaded = False
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def is_available(self) -> bool:
        self._load_model()
        return self._loaded

    def _format_models_data(self, models_data: Dict[str, Dict[str, Any]]) -> str:
        """Format numerical data for MoE model input as a readable text table."""
        lines = []
        for name in models_data:
            p = models_data[name]
            lines.append(f"{name}:")
            lines.append(f"  Beam Profile: {p.get('beam_profile', '?')}")
            lines.append(f"  Material System: {p.get('material_system', '?')}")
            lines.append(f"  State: {p.get('state', '?')}")
            lines.append(f"  Laser Power: {p.get('laser_power_w', '?')} W")
            lines.append(f"  Scan Speed: {p.get('scan_speed_mm_s', '?')} mm/s")
            lines.append(f"  Melt Pool Depth: {p.get('melt_pool_depth_um', '?')} µm")
            lines.append(f"  IMC Thickness: {p.get('imc_thickness_um', '?')} µm")
            lines.append(f"  Spatter Risk: {p.get('spatter_risk', '?')}")
            lines.append(f"  Porosity Risk: {p.get('porosity_risk', '?')}")
            lines.append("")
        return "\n".join(lines)

    def analyze_laser_process_effects(self, models_data: Dict) -> str:
        """Generate a physics-grounded answer about laser beam profile and material
        system effects on melt pool depth, IMC thickness, and defect risk."""
        if not self.is_available():
            return self._generate_fallback_answer(models_data)

        data_summary = self._format_models_data(models_data)
        prompt = f"""You are an expert in phase-field modeling of laser-microstructure interaction in multicomponent alloys.
Given the numerical simulation data for 6 configurations (Config. A–F) with different beam profiles, material systems and states:

{data_summary}

Answer this central research question:
"Within the context of laser additive manufacturing for multicomponent alloys microstructure, how can uncertainty be minimized across melt pool dynamics, defect formation (porosity and spatter), and residual stress?"

Requirements:
1. Explain uncertainty sources across laser power, scan speed, spot size/profile, absorptivity, powder characteristics, alloy thermophysical properties, melt flow, solidification and boundary conditions.
2. Connect process parameters to melt-pool geometry/thermal gradients, Marangoni flow, keyhole or conduction mode, lack-of-fusion, gas/keyhole porosity, spatter and residual-stress evolution.
3. Recommend a calibrated multi-physics workflow: validated heat-source model; CFD/free-surface or reduced melt-pool model; phase-field/microstructure model; thermo-mechanical residual-stress model; uncertainty propagation/sensitivity analysis.
4. Distinguish measured literature values, illustrative hardcoded examples, model predictions and qualitative risk labels. Do not treat the six configurations as universal operating windows or claim validation without evidence.
5. Explain uncertainty reduction through matched experiments, in-situ monitoring (melt-pool imaging, coaxial pyrometry, plume/spatter monitoring), post-build CT/metallography, thermography, diffraction or contour/hole-drilling stress validation, and closed-loop parameter updating.
6. Explicitly state that this configuration table has no residual-stress measurements or uncertainty intervals; do not invent numerical stress values or confidence bounds.

Provide a structured answer with:
- Main answer to the research question
- Uncertainty sources and mitigation strategy
- Physics chain from process → melt pool → defects/microstructure → residual stress
- Practical validation and calibration plan
- Limitations and confidence statement"""

        try:
            inputs = self.tokenizer(
                prompt, return_tensors="pt"
            ).to(self.model.device)
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=1024,
                    temperature=0.3,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            response = self.tokenizer.decode(
                outputs[0][inputs.input_ids.shape[1]:],
                skip_special_tokens=True,
            )
            return response
        except Exception as e:
            st.warning(f"MoE generation failed: {e}")
            return self._generate_fallback_answer(models_data)
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _generate_fallback_answer(self, models_data: Dict) -> str:
        """Rule-based fallback when the MoE model is unavailable.
        Produces the same structured answer using hardcoded physics reasoning."""
        nl = "\n"
        answer = "### Physics-Grounded Answer (Fallback — MoE model unavailable)" + nl + nl
        answer += "**Key Findings:**" + nl
        answer += (
            "- **Beam profile dominates melt pool geometry**: Gaussian beams "
            "produce deeper, narrower melt pools (Config. A: 104 µm depth) while "
            "Flat-Top beams yield wider, shallower pools (Config. B: 158 nm depth)." + nl
        )
        answer += (
            "- **Material system controls IMC growth**: Sn-Ag-Cu under high "
            "power, speed, beam size and thermal history promote interfacial reaction (Config. C: 4.55 µm IMC), "
            "reduced by a Ring beam (Config. D: 290 nm IMC)." + nl
        )
        answer += (
            "- **Powder beds amplify defect risk**: HEA powder under a Gaussian "
            "beam (Config. E) shows the highest spatter and porosity risk; a "
            "Flat-Top beam (Config. F) mitigates both." + nl + nl
        )
        answer += "**Physical Mechanism:**" + nl + nl
        answer += (
            "The laser beam profile sets the spatial irradiance distribution, "
            "which determines the thermal gradients and Marangoni convection "
            "in the melt pool. Peaky Gaussian profiles focus energy into a "
            "narrow zone, deepening the melt pool and intensifying recoil "
            "pressure that drives spatter. Flat-Top profiles distribute energy "
            "uniformly, widening the melt pool and reducing keyhole-driven "
            "porosity. In Sn-based systems, high irradiance accelerates Sn/Cu "
            "interdiffusion, growing a brittle Cu6Sn5 IMC layer whose thickness "
            "dictates joint reliability. Powder-bed processing (SLM/LPBF) adds "
            "discrete-particle effects that raise spatter and lack-of-fusion "
            "porosity unless the energy distribution is uniformized." + nl + nl
        )
        answer += "**Design Implications for laser-AM engineers:**" + nl
        answer += (
            "- For minimal spatter on powder beds: Flat-Top beam (Config. F: Medium/Low risk)" + nl
        )
        answer += (
            "- To limit IMC in Sn-Ag-Cu: Ring beam (Config. D: 2.0 µm vs Config. C: 4.55 µm IMC (different conditions))" + nl
        )
        answer += (
            "- Avoid: Gaussian beam on HEA powder (Config. E: High spatter, Medium porosity)" + nl
        )
        return answer

    def unload_model(self) -> None:
        if self.model is not None:
            del self.model
        if self.tokenizer is not None:
            del self.tokenizer
        self.model = None
        self.tokenizer = None
        self._loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================================
# v6.3.3 — NUMERICAL MODEL PHYSICS Q&A TAB (MoE-powered)
# ----------------------------------------------------------------------------
# v6.3.7 PATCH (Tab 10 Ollama integration):
#   * Adds a dynamic dropdown that auto-populates with every model pulled
#     on the local Ollama server (via `_check_ollama_available`).
#   * Routes Ollama-selected queries directly to the local Ollama REST API
#     via `ollama.Client`, completely bypassing the heavy HuggingFace
#     `transformers` VRAM-loading path.  Fixes the
#     `Qwen3-30B-A3B-Instruct is not a valid model identifier` crash that
#     happened when the HF path was the only entry point.
#   * ACTUALLY uses the query typed into the `st.text_area` — the previous
#     implementation hardcoded the prompt string to a single fixed question
#     (`"How does the solid-liquid ratio..."`) so the user's typed text
#     was silently ignored.  Now `query` is interpolated into the LLM prompt.
# ============================================================================
def _build_physics_qa_prompt(data_summary: str, query: str) -> str:
    """Builds the system/user prompt for the Physics Q&A tab."""
    return f"""You are an expert in phase-field modeling of laser-microstructure interaction in multicomponent alloys.
Given the numerical simulation data for 6 configurations (Config. A–F) with different laser beam profiles, material systems, and states:

{data_summary}

Answer the following user query with physics-grounded reasoning:
"{query}"

Requirements:
1. Quantify correlations where possible based on the provided data.
2. Explain the physical mechanisms (e.g., how beam profile and material system affect melt pool depth and defect risk).
3. Reference specific values with units (e.g., Config. C: 200 µm depth, 4.55 µm IMC; Config. E: 150 µm depth, High spatter).
4. Provide a structured answer with:
   - Key Findings (bullet points)
   - Physical Mechanism (1-2 paragraphs)
   - Design Implications for laser-AM engineers
"""


def _generate_ollama_physics_answer(model_tag: str, prompt: str) -> Optional[str]:
    """Calls the local Ollama server to generate the physics answer."""
    try:
        client = ollama.Client(host=OLLAMA_BASE_URL)
        response = client.chat(
            model=model_tag,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.3, "num_predict": 1024},
        )
        return _ollama_content(response)
    except Exception as e:
        st.warning(f"Ollama generation failed: {e}")
        return None


def render_numerical_model_physics_qa(theme: Optional[Dict[str, Any]] = None) -> None:
    """Render the LLM-powered physics Q&A tab for numerical model analysis.

    v6.3.7: Dynamic Ollama model dropdown + actual query routing. Selecting
    an Ollama-pulled model bypasses the heavy HuggingFace VRAM-loading path
    entirely and sends the prompt directly to the local Ollama server via
    `ollama.Client`. The query the user types in the text_area is now
    actually injected into the LLM prompt (the original implementation
    hardcoded the question and ignored the widget).
    """
    if theme is None:
        theme = THEME_PRESETS["Bright (Default)"]
    st.header("Numerical Config Physics Q&A")
    st.caption(
        "Uses a local LLM (Ollama or Hugging Face) for physics-grounded "
        "analysis of the 6 numerical configurations. Falls back to a rule-based "
        "answer if the model is unavailable."
    )

    # --- 1. Dynamic Config Selection Dropdown ---
    ollama_info = _check_ollama_available()
    model_options: Dict[str, Tuple[str, str]] = {}

    # Add Ollama models dynamically (auto-populated from local Ollama server)
    if ollama_info["running"]:
        for tag, size in ollama_info["models"].items():
            model_options[f"🟢 [Ollama] {tag} ({size:.1f} GB)"] = ("ollama", tag)

    # Add HF models as fallback options
    model_options["🔵 [HF] Qwen2.5-7B-Instruct (7.6B, high quality)"] = ("hf", "Qwen/Qwen2.5-7B-Instruct")
    model_options["🟠 [HF] Qwen3-30B-A3B-Instruct (MoE 30B/3B active, ~18 GB 4-bit)"] = ("hf", "Qwen/Qwen3-30B-A3B-Instruct")

    if not model_options:
        st.error("No models available. Please start Ollama and pull a model.")
        return

    selected_display = st.selectbox(
        "Select LLM for Physics Q&A:",
        options=list(model_options.keys()),
        index=0,
    )
    backend, model_tag = model_options[selected_display]

    # Show availability badge
    if backend == "ollama":
        st.success(f"✅ Using Ollama model `{model_tag}` locally.")
    else:
        st.info(f"🔵 Will attempt to load Hugging Face model `{model_tag}` (requires VRAM).")

    # --- 2. Query Input ---
    default_query = (
        "How do the laser beam profile and material system in models A, B, C, D, E and F "
        "affect melt pool depth, IMC thickness, and defect risk?"
    )
    query = st.text_area(
        "Enter your physics query:",
        value=default_query,
        height=100,
        key="moe_physics_query_input",
    )

    if st.button("🧠 Analyze with LLM", type="primary", key="moe_analyze_btn"):
        if not query.strip():
            st.warning("Please enter a query.")
            return

        all_physics = get_all_config_physics()

        # Initialize analyzer (used for HF loading, formatting data, and
        # rule-based fallback).  Re-instantiate when the user picks a
        # different model so the HF model object is replaced.
        if (
            "moe_analyzer" not in st.session_state
            or st.session_state.get("moe_model_name") != model_tag
        ):
            st.session_state.moe_analyzer = NumericalModelMoEAnalyzer(model_name=model_tag)
            st.session_state["moe_model_name"] = model_tag
        analyzer = st.session_state.moe_analyzer

        with st.spinner(f"Generating physics-grounded answer via {backend}..."):
            answer: Optional[str] = None

            # Format the data table using the analyzer's built-in formatter.
            # NOTE: the existing class method is named `_format_models_data`
            # (plural) — the user-supplied snippet referenced the singular
            # `_format_model_data`, which does not exist; corrected here.
            data_summary = analyzer._format_models_data(all_physics)
            prompt = _build_physics_qa_prompt(data_summary, query)

            if backend == "ollama":
                answer = _generate_ollama_physics_answer(model_tag, prompt)

            if backend == "hf" or answer is None:
                # Fallback to HF analyzer
                if analyzer.is_available():
                    try:
                        inputs = analyzer.tokenizer(
                            prompt, return_tensors="pt"
                        ).to(analyzer.model.device)
                        with torch.no_grad():
                            outputs = analyzer.model.generate(
                                **inputs,
                                max_new_tokens=1024,
                                temperature=0.3,
                                do_sample=True,
                                pad_token_id=analyzer.tokenizer.eos_token_id,
                            )
                        answer = analyzer.tokenizer.decode(
                            outputs[0][inputs.input_ids.shape[1]:],
                            skip_special_tokens=True,
                        )
                    except Exception as e:
                        st.warning(f"HF generation failed: {e}")
                        answer = None

                # If HF failed or wasn't available, use the rule-based fallback.
                if answer is None:
                    answer = analyzer._generate_fallback_answer(all_physics)

            st.markdown("### 💡 Physics-Grounded Answer")
            st.markdown(display_config_text(answer))

        # Show physics-based model association table
        st.markdown("### 🔗 Physics-Based Configuration Association")
        st.caption(
            "Cosine similarity between configurations based on normalized numerical "
            "physics features. Higher = more similar in growth behavior and "
            "mechanical response."
        )
        assoc_df = compute_physics_based_model_association(all_physics)
        st.dataframe(display_config_dataframe(assoc_df),
                     width="stretch", hide_index=True)

        # Show corrected radar chart
        st.markdown("### 📊 Configuration Comparison Radar (Laser-AM Physics)")
        _render_corrected_radar_chart(all_physics, theme)

        # Unload button (frees VRAM for HF models; Ollama manages its own
        # memory so the button is only relevant when backend == "hf").
        if backend == "hf" and analyzer._loaded:
            if st.button("🗑️ Unload HF Model (free VRAM)", key="moe_unload_btn"):
                analyzer.unload_model()
                st.success("HF model unloaded. VRAM freed.")
                st.rerun()


def _render_corrected_radar_chart(
    all_physics: Dict[str, Dict[str, Any]], theme: Dict[str, Any]
) -> None:
    """Render the corrected radar chart with VM stress in GPa (not the
    non-existent MPa field)."""
    radar_metrics = [
        ("laser_power_w", "Irradiance"),
        ("scan_speed_mm_s", "Scan Speed"),
        ("melt_pool_depth_um", "Melt Pool Depth"),
        ("imc_thickness_um", "IMC Thickness"),
    ]
    raw_values = {label: [] for _, label in radar_metrics}
    for name in get_dynamic_config_names():
        p = all_physics[name]
        for field, label in radar_metrics:
            raw_values[label].append(float(p.get(field, 0.0)))
    norm_values = {}
    for label, vals in raw_values.items():
        vmax = max(vals) if vals and max(vals) > 0 else 1.0
        vmin = min(vals) if vals else 0.0
        rng = max(vmax - vmin, 1e-9)
        norm_values[label] = [(v - vmin) / rng for v in vals]

    fig = go.Figure()
    for i, name in enumerate(NUMERICAL_CONFIG_NAMES):
        r_vals = [norm_values[label][i] for _, label in radar_metrics]
        r_vals_closed = r_vals + [r_vals[0]]
        theta = [label for _, label in radar_metrics] + [radar_metrics[0][1]]
        fig.add_trace(go.Scatterpolar(
            r=r_vals_closed,
            theta=theta,
            fill="toself",
            name=get_config_display_name(name),
            opacity=0.6,
            line=dict(width=2),
        ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1.05]),
            angularaxis=dict(tickfont=dict(size=11)),
        ),
        showlegend=True,
        title="Normalized Laser-AM Physics Across Configurations",  # Removed "VM Stress corrected"
        paper_bgcolor=theme.get("plotly_paper", "#ffffff"),
        font_color=theme.get("font", "#000000"),
        height=480,
    )
    st.plotly_chart(fig, width="stretch")


class LLMQueryAnalyzerFactory:
    def __init__(self):
        self._openai_cache: Optional[OpenAIQueryAnalyzer] = None
        self._local_cache: Dict[str, LocalLLMQueryAnalyzer] = {}
        self._ollama_cache: Dict[str, OllamaQueryAnalyzer] = {}
        self._fallback = FallbackAnalyzer()

    def get_analyzer(
        self,
        mode: str = "auto",
        api_key: str = None,
        local_model: str = None,
        backend: str = None,
    ) -> LLMQueryAnalyzer:
        # v6.4: explicit Ollama backend shortcut.
        if backend == "ollama" and local_model:
            if local_model not in self._ollama_cache:
                self._ollama_cache[local_model] = OllamaQueryAnalyzer(
                    model_tag=local_model
                )
            return self._ollama_cache[local_model]

        if mode == "openai":
            if self._openai_cache is None:
                self._openai_cache = OpenAIQueryAnalyzer(api_key=api_key)
            return self._openai_cache
        elif mode == "local":
            model = local_model
            if model is None:
                return self._fallback
            # Auto-detect if this is an Ollama tag (no slash, looks like "name:tag")
            if (
                backend is None
                and OLLAMA_AVAILABLE
                and "/" not in model
                and ":" in model
                and _ollama_has_model(model)
            ):
                if model not in self._ollama_cache:
                    self._ollama_cache[model] = OllamaQueryAnalyzer(model_tag=model)
                return self._ollama_cache[model]
            if model not in self._local_cache:
                self._local_cache[model] = LocalLLMQueryAnalyzer(model)
            return self._local_cache[model]
        elif mode == "fallback":
            return self._fallback
        else:  # auto
            # Prefer Ollama if running and a model is selected
            if (
                OLLAMA_AVAILABLE
                and _check_ollama_available()["running"]
                and local_model
            ):
                if _ollama_has_model(local_model):
                    if local_model not in self._ollama_cache:
                        self._ollama_cache[local_model] = OllamaQueryAnalyzer(
                            model_tag=local_model
                        )
                    return self._ollama_cache[local_model]
            if self._openai_cache is None:
                self._openai_cache = OpenAIQueryAnalyzer(api_key=api_key)
            if self._openai_cache.is_available():
                return self._openai_cache
            model = local_model
            if model is None:
                return self._fallback
            if model not in self._local_cache:
                self._local_cache[model] = LocalLLMQueryAnalyzer(model)
            if self._local_cache[model].is_available():
                return self._local_cache[model]
            return self._fallback

# -----------------------------------------------------------------------------
# DYNAMIC ONTOLOGY EXPANDER
# -----------------------------------------------------------------------------
class DynamicOntologyExpander:
    REL_STR_TO_ENUM = {r.value: r for r in RelationshipType}
    for _k, _v in list(REL_STR_TO_ENUM.items()):
        REL_STR_TO_ENUM[_k.upper()] = _v
    TYPE_STR_TO_ENUM = {t.value: t for t in ConceptType}

    def __init__(self, ontology: Any):
        self.ontology = ontology
        self.mutation_log: List[Dict[str, Any]] = []
        self.session_concepts_added: Set[str] = set()
        self.session_relationships_added: List[Tuple[str, str, RelationshipType, float]] = []
        self.query_bridge_concepts: Dict[str, str] = {}
        self.priority_overrides: Dict[str, float] = {}
        self._base_concept_count = len(ontology.concepts)
        self._base_rel_count = len(ontology.relationships)

    @property
    def stats(self) -> Dict[str, int]:
        return {"base_concepts": self._base_concept_count, "base_relationships": self._base_rel_count,
                "concepts_added": len(self.session_concepts_added), "relationships_added": len(self.session_relationships_added),
                "bridge_concepts": len(self.query_bridge_concepts), "total_mutations": len(self.mutation_log)}

    def apply_query_analysis(self, analysis: QueryAnalysisResult, analyzer: LLMQueryAnalyzer = None) -> Dict[str, Any]:
        changes = {"concepts_added": [], "relationships_added": [], "bridges_created": []}
        for concept_name, priority in analysis.concept_priorities.items():
            if concept_name in self.ontology.concepts:
                self.priority_overrides[concept_name] = priority.composite_score

        new_concepts_raw = getattr(analyzer, '_pending_new_concepts', []) if hasattr(analyzer, '_pending_new_concepts') else []
        new_rels_raw = getattr(analyzer, '_pending_new_relationships', []) if hasattr(analyzer, '_pending_new_relationships') else []

        for concept_data in new_concepts_raw:
            result = self._add_concept_from_llm(concept_data, analysis.original_query)
            if result:
                changes["concepts_added"].append(result)
        for rel_data in new_rels_raw:
            result = self._add_relationship_from_llm(rel_data, analysis.original_query)
            if result:
                changes["relationships_added"].append(result)

        for concept in analysis.inferred_concepts:
            if concept not in self.ontology.concepts:
                bridge_result = self._create_bridge_concept(concept, analysis.original_query, analysis.primary_problem)
                if bridge_result:
                    changes["bridges_created"].append(bridge_result)

        self.ontology._build_synonym_index()
        return changes

    def _add_concept_from_llm(self, concept_data: Dict, source_query: str) -> Optional[Dict]:
        name = concept_data.get("name", "").strip().lower().replace(" ", "_")
        if not name or name in self.ontology.concepts or name in self.session_concepts_added:
            return None
        concept_type = self.TYPE_STR_TO_ENUM.get(concept_data.get("type", "general"), ConceptType.GENERAL)
        synonyms = set(s.lower().strip() for s in concept_data.get("synonyms", []) if isinstance(s, str))
        definition = concept_data.get("definition", f"LLM-inferred concept from query: {source_query}")

        self.ontology._add_concept(name, concept_type, synonyms=synonyms, definition=definition)
        self.ontology.synonym_to_canonical[name.lower()] = name
        for syn in synonyms:
            self.ontology.synonym_to_canonical[syn] = name
        self.session_concepts_added.add(name)

        for rel_tuple in concept_data.get("relate_to", []):
            if len(rel_tuple) >= 2:
                target, rel_type_str = rel_tuple[0], rel_tuple[1] if len(rel_tuple) > 1 else "influences"
                conf = float(rel_tuple[2]) if len(rel_tuple) > 2 else 0.7
                rel_enum = self.REL_STR_TO_ENUM.get(rel_type_str, RelationshipType.INFLUENCES)
                if target in self.ontology.concepts:
                    self.ontology.relationships.append(Relationship(name, target, rel_enum, conf))
                    self.session_relationships_added.append((name, target, rel_enum, conf))

        self.mutation_log.append({"type": "add_concept", "concept": name, "concept_type": concept_type.value, "source_query": source_query})
        return {"name": name, "type": concept_type.value, "synonyms": list(synonyms)}

    def _add_relationship_from_llm(self, rel_data: List, source_query: str) -> Optional[Dict]:
        if len(rel_data) < 3:
            return None
        source, rel_type_str, target = str(rel_data[0]).strip().lower().replace(" ", "_"), str(rel_data[1]).upper(), str(rel_data[2]).strip().lower().replace(" ", "_")
        confidence = float(rel_data[3]) if len(rel_data) > 3 else 0.7
        if source not in self.ontology.concepts or target not in self.ontology.concepts:
            return None
        rel_enum = self.REL_STR_TO_ENUM.get(rel_type_str, RelationshipType.INFLUENCES)
        self.ontology.relationships.append(Relationship(source, target, rel_enum, confidence))
        self.session_relationships_added.append((source, target, rel_enum, confidence))
        self.mutation_log.append({"type": "add_relationship", "source": source, "target": target, "rel_type": rel_enum.value, "source_query": source_query})
        return {"source": source, "target": target, "rel_type": rel_enum.value, "confidence": confidence}

    def _create_bridge_concept(self, missing_concept: str, source_query: str, problem: LaserProblem) -> Optional[Dict]:
        bridge_name = f"query_bridge_{missing_concept.replace(' ', '_').lower()}"
        if bridge_name in self.ontology.concepts:
            return None
        pdef = LASER_RESEARCH_PROBLEMS.get(problem, LASER_RESEARCH_PROBLEMS[LaserProblem.GENERAL])
        self.ontology._add_concept(bridge_name, ConceptType.GENERAL, synonyms={missing_concept.lower()}, definition=f"Query-inferred bridge: '{missing_concept}'")
        self.ontology.synonym_to_canonical[bridge_name] = bridge_name
        self.ontology.synonym_to_canonical[missing_concept.lower()] = bridge_name

        connected = []
        for key_concept in pdef.key_concepts[:3]:
            if key_concept in self.ontology.concepts:
                self.ontology.relationships.append(Relationship(bridge_name, key_concept, RelationshipType.BRIDGE, 0.5))
                self.session_relationships_added.append((bridge_name, key_concept, RelationshipType.BRIDGE, 0.5))
                connected.append(key_concept)
        self.session_concepts_added.add(bridge_name)
        self.query_bridge_concepts[bridge_name] = source_query
        self.mutation_log.append({"type": "create_bridge", "bridge_name": bridge_name, "original_term": missing_concept, "connected_to": connected})
        return {"bridge": bridge_name, "for": missing_concept, "connected_to": connected}

    def get_priority_boosted_scores(self, base_priorities: Dict[str, ConceptPriority]) -> Dict[str, ConceptPriority]:
        boosted = {}
        for name, priority in base_priorities.items():
            boost = self.priority_overrides.get(name, 0.0)
            if boost > 0:
                bp = copy.deepcopy(priority)
                bp.composite_score = min(bp.composite_score + boost * 0.2, 1.0)
                bp.causal_path_score = boost * 0.2
                boosted[name] = bp
            else:
                boosted[name] = priority
        return boosted

    def undo_last_mutation(self) -> Optional[Dict]:
        if not self.mutation_log:
            return None
        mutation = self.mutation_log.pop()
        if mutation["type"] == "add_concept":
            name = mutation["concept"]
            if name in self.ontology.concepts:
                del self.ontology.concepts[name]
                self.session_concepts_added.discard(name)
                self.ontology.relationships = [r for r in self.ontology.relationships if r.source != name and r.target != name]
        elif mutation["type"] == "add_relationship":
            self.ontology.relationships = [r for r in self.ontology.relationships if not (r.source == mutation["source"] and r.target == mutation["target"] and r.rel_type.value == mutation["rel_type"])]
        elif mutation["type"] == "create_bridge":
            bridge_name = mutation["bridge_name"]
            if bridge_name in self.ontology.concepts:
                del self.ontology.concepts[bridge_name]
                self.session_concepts_added.discard(bridge_name)
                self.query_bridge_concepts.pop(bridge_name, None)
        self.ontology._build_synonym_index()
        return mutation

    def reset_to_base(self) -> Dict[str, int]:
        for name in list(self.session_concepts_added):
            if name in self.ontology.concepts:
                del self.ontology.concepts[name]
        self.ontology.relationships = self.ontology.relationships[:self._base_rel_count]
        self.session_concepts_added.clear()
        self.session_relationships_added.clear()
        self.query_bridge_concepts.clear()
        self.priority_overrides.clear()
        self.mutation_log.clear()
        self.ontology._build_synonym_index()
        return {"concepts_removed": len(self.session_concepts_added), "relationships_removed": len(self.ontology.relationships) - self._base_rel_count}


# ============================================================================
# PRIORITY-GUIDED SUBGRAPH EXTRACTOR (QDWA Enhanced)
# ============================================================================
class PriorityGuidedSubgraphExtractor:
    def __init__(self, full_graph: nx.Graph, ontology: Any, expander: DynamicOntologyExpander):
        self.full_graph = full_graph
        self.ontology = ontology
        self.expander = expander

    def extract(self, analysis: QueryAnalysisResult, query_embedding: np.ndarray = None) -> nx.Graph:
        raw_seed_nodes = set(analysis.focus_nodes + analysis.get_concepts_above_threshold())
        seed_nodes = {n for n in raw_seed_nodes if n in self.full_graph}
        if not seed_nodes:
            seed_nodes = {n for n, d in self.full_graph.nodes(data=True) if d.get("priority_score", 0) >= 0.3}

        W = getattr(analysis, "category_weights", None) or {k: 0.25 for k in FOUR_CATEGORIES}
        k_star = max(W, key=W.get)
        rho, eta, kappa = 0.15, 0.5, 0.5

        G2 = self.full_graph.copy()
        for u, v, d in G2.edges(data=True):
            cu, cv = categorize_laser_concept(u), categorize_laser_concept(v)
            boost = 1.0 + eta * W.get(cu, 0.0) * (1 if cu == cv else 0)
            if d.get("edge_type", "") in ("causes", "depends_on", "influences"):
                boost += kappa * W.get(cv, 0.0)
            d["weight"] = d.get("weight", 1.0) * boost

        personalization = {
            n: (1.0 if n in seed_nodes else 0.0)
            + rho * W.get(categorize_laser_concept(n), 0.0)
            for n in G2.nodes()
        }
        try:
            ppr_scores = nx.pagerank(G2, personalization=personalization, alpha=0.85)
        except Exception:
            ppr_scores = {n: 1.0 / len(G2) for n in G2}

        for node in self.full_graph.nodes():
            ppr = ppr_scores.get(node, 0.0)
            srs = self._compute_semantic_resonance(node, query_embedding) if query_embedding is not None else 0.5
            combined = 0.6 * ppr + 0.4 * srs
            self.full_graph.nodes[node]["priority_score"] = combined
            self.full_graph.nodes[node]["ppr_score"] = ppr
            self.full_graph.nodes[node]["semantic_resonance"] = srs

            if node in analysis.concept_priorities:
                cp = analysis.concept_priorities[node]
                self.full_graph.nodes[node]["is_explicit"] = cp.is_explicitly_mentioned
                self.full_graph.nodes[node]["is_inferred"] = cp.is_inferred
            elif node in self.expander.session_concepts_added:
                self.full_graph.nodes[node]["is_explicit"] = False
                self.full_graph.nodes[node]["is_inferred"] = True
                self.full_graph.nodes[node]["is_llm_added"] = True
            else:
                self.full_graph.nodes[node]["is_explicit"] = False
                self.full_graph.nodes[node]["is_inferred"] = False

        threshold = 0.1
        selected_nodes = {n for n, d in self.full_graph.nodes(data=True) if d.get("priority_score", 0) >= threshold}
        selected_nodes.update(seed_nodes)

        K = max(1, getattr(analysis, "subgraph_depth", 2))
        frontier = set(selected_nodes)
        for _ in range(K - 1):
            nxt = set()
            for n in frontier:
                for nb in self.full_graph.neighbors(n):
                    if nb in selected_nodes:
                        continue
                    ncat = {categorize_laser_concept(x) for x in self.full_graph.neighbors(nb)}
                    if categorize_laser_concept(nb) == k_star or (len(ncat) >= 2 and self.full_graph.degree(nb) > 2):
                        nxt.add(nb)
            selected_nodes |= nxt
            frontier = nxt

        subgraph = self.full_graph.subgraph(selected_nodes).copy()
        return subgraph

    def _compute_semantic_resonance(self, concept: str, query_emb: np.ndarray) -> float:
        embed_model = st.session_state.get('embed_model')
        if embed_model is None:
            return 0.5
        try:
            concept_emb = embed_model.encode(concept, convert_to_numpy=True)
            sim = np.dot(query_emb, concept_emb) / (np.linalg.norm(query_emb) * np.linalg.norm(concept_emb) + 1e-8)
            return float(np.clip(sim, 0, 1))
        except Exception:
            return 0.5


# ============================================================================
# GRAPH‑RAG ANSWER GENERATOR
# ============================================================================
class GraphRAGAnswerGenerator:
    def __init__(self, analyzer: LLMQueryAnalyzer):
        self.analyzer = analyzer

    def generate_ground_response(self, query: str, analysis: QueryAnalysisResult, subgraph: nx.Graph,
                                 concept_abstract_map: Dict[str, List[int]], all_texts: Union[List[str], Dict[int, str]],
                                 max_docs_per_concept: int = 2, latex_context: str = "",
                                 config_descriptions: Optional[Dict[str, str]] = None) -> str:
        top_nodes = sorted(subgraph.nodes(data=True), key=lambda x: x[1].get("priority_score", 0.0), reverse=True)[:5]
        evidence_snippets = []
        for node, attrs in top_nodes:
            doc_indices = concept_abstract_map.get(node, [])[:max_docs_per_concept]
            for idx in doc_indices:
                if isinstance(all_texts, dict):
                    text = all_texts.get(idx, "")
                else:
                    text = all_texts[idx] if 0 <= idx < len(all_texts) else ""
                if text:
                    clean_text = re.sub(r'\s+', ' ', text).strip()[:400]
                    evidence_snippets.append("- **" + node + "**: " + clean_text + "...")
        nl = chr(10)
        prompt = "You are an expert in laser-microstructure interaction in multicomponent alloys (additive manufacturing, melt pool dynamics, and phase-field modeling). Answer the user's query based *strictly* on the provided graph context, evidence snippets, and VLM figure analysis." + nl
        prompt += "User Query: " + repr(query) + nl
        if latex_context.strip():
            # Include the user-provided LaTeX/text notes so the grounded answer
            # can reference symbols, equations, or definitions the user attached.
            prompt += "User-Provided LaTeX/Text Context:" + nl + latex_context[:1500] + nl

        # --- v6.3.7: Inject the VLM's per-configuration figure observations so the
        # text-only Tab-11 LLM can ground its answer in what the VLM saw.
        # This is the bridge that closes the "VLM output is a dead-end" gap:
        # the sidebar VLM extracts config_descriptions; we now feed them
        # into the Tab-11 prompt so they actually influence the answer.
        if config_descriptions:
            prompt += "VLM Figure Analysis (Configs. A-F):" + nl
            for model, desc in config_descriptions.items():
                if desc and isinstance(desc, str):
                    prompt += f"- **{model}**: {desc}" + nl
            prompt += nl

        prompt += "Identified Core Problem: " + analysis.primary_problem.value.replace("_", " ").title() + nl
        if getattr(analysis, "category_weights", None):
            prompt += "Category focus weights (W): " + ", ".join(f"{k}={v:.2f}" for k, v in analysis.category_weights.items()) + nl
        prompt += "Key Graph Concepts: " + ", ".join([n for n, _ in top_nodes]) + nl
        prompt += "Evidence Snippets from Literature:" + nl
        if evidence_snippets:
            prompt += nl.join(evidence_snippets) + nl
        else:
            prompt += "No direct text snippets found. Rely on your general knowledge of laser-microstructure interaction in multicomponent alloys but note the lack of specific retrieved context." + nl
        prompt += "Instructions:" + nl
        prompt += "1. Provide a direct, scientifically accurate answer (2-3 paragraphs)." + nl
        prompt += "2. Explicitly mention how the key concepts interact (e.g., causal chains like 'higher Young's modulus raises von Mises stress, which suppresses microstructure length')." + nl
        # v6.3.7: only ask the model to cite VLM values when VLM data was
        # actually injected, so we don't send contradictory instructions.
        if config_descriptions:
            prompt += "3. Reference specific values from the VLM Figure Analysis above when discussing Configs. A-F (e.g., geometry type, S/L ratio, stress, microstructure length)." + nl
            prompt += "4. If the retrieved evidence is insufficient, state what specific data is missing." + nl
        else:
            prompt += "3. If the retrieved evidence is insufficient, state what specific data is missing."

        if isinstance(self.analyzer, OpenAIQueryAnalyzer) and self.analyzer.is_available():
            return self._call_llm_for_answer(prompt, self.analyzer, query, analysis, top_nodes, evidence_snippets,
                                              config_descriptions=config_descriptions)
        return self._generate_fallback_answer(query, analysis, top_nodes, evidence_snippets,
                                               config_descriptions=config_descriptions)

    def _call_llm_for_answer(self, prompt: str, analyzer: LLMQueryAnalyzer, query: str, analysis: QueryAnalysisResult, top_nodes, evidence_snippets,
                             config_descriptions: Optional[Dict[str, str]] = None) -> str:
        client = analyzer._get_client()
        if client:
            try:
                response = client.chat.completions.create(
                    model=analyzer.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                    max_tokens=800
                )
                return response.choices[0].message.content
            except Exception as e:
                fallback_text = self._generate_fallback_answer(query, analysis, top_nodes, evidence_snippets,
                                                                config_descriptions=config_descriptions)
                return "⚠️ LLM API Error: " + str(e) + chr(10) + chr(10) + fallback_text
        return self._generate_fallback_answer(query, analysis, top_nodes, evidence_snippets,
                                                config_descriptions=config_descriptions)

    def _generate_fallback_answer(self, query: str, analysis: Optional[QueryAnalysisResult], top_nodes, snippets: List[str],
                                  config_descriptions: Optional[Dict[str, str]] = None) -> str:
        nl = chr(10)
        fallback_text = "### Analysis of: '" + query + "'" + nl + nl
        if analysis is not None:
            primary = getattr(analysis, 'primary_problem', None)
            fallback_text += "**Core Problem Identified:** " + (primary.value.replace('_', ' ').title() if primary else 'Unknown') + nl + nl
        else:
            fallback_text += "**Core Problem Identified:** (analysis unavailable)" + nl + nl
        fallback_text += "**Key Concepts in Focus:**" + nl
        fallback_text += nl.join(["- **" + node + "** (" + attrs.get("concept_type", "general") + "): Priority Score " + str(round(attrs.get("priority_score", 0), 2)) for node, attrs in top_nodes])
        if snippets:
            fallback_text += nl + "**Retrieved Evidence Context:**" + nl + nl.join(snippets[:3]) + nl
        else:
            fallback_text += nl + "*Note: No direct text snippets were linked to these concepts in the current dataset.*" + nl
        # v6.3.7: surface the VLM's per-configuration figure observations in the
        # fallback so they're visible even when no LLM backend is available.
        if config_descriptions:
            fallback_text += nl + "**VLM Figure Analysis (Configurations A–F):**" + nl
            for model, desc in config_descriptions.items():
                if desc and isinstance(desc, str):
                    fallback_text += (
                        f"- **{get_config_display_name(model)}**: "
                        f"{display_config_text(desc)}" + nl
                    )
        fallback_text += nl + "**System Reasoning Chain:**" + nl
        if analysis is not None:
            reasoning_chain = getattr(analysis, 'reasoning_chain', [])
            fallback_text += nl.join(["- " + step for step in reasoning_chain])
        else:
            fallback_text += "- No reasoning chain available (analysis was None)." + nl
        return fallback_text


# ============================================================================
# QUERY SESSION MANAGER
# ============================================================================
class QuerySessionManager:
    SESSION_KEY = "microstructure_query_session"
    @classmethod
    def init_session(cls) -> Dict[str, Any]:
        if cls.SESSION_KEY not in st.session_state:
            st.session_state[cls.SESSION_KEY] = {"query_history": [], "analysis_history": [], "mutation_history": [], "analyzer_mode": "auto", "total_concepts_added": 0, "total_relationships_added": 0}
        return st.session_state[cls.SESSION_KEY]

    @classmethod
    def record_query(cls, query: str, analysis: QueryAnalysisResult, mutations: Dict[str, Any]) -> None:
        session = cls.init_session()
        session["query_history"].append(query)
        session["analysis_history"].append({"query": query, "primary_problem": analysis.primary_problem.value, "query_type": analysis.query_type, "concepts_found": len(analysis.all_relevant_concepts), "explicit": len(analysis.explicitly_mentioned), "inferred": len(analysis.inferred_concepts), "confidence": analysis.confidence, "timestamp": datetime.now().isoformat()})
        session["mutation_history"].append({"query": query, "concepts_added": len(mutations.get("concepts_added", [])), "relationships_added": len(mutations.get("relationships_added", [])), "bridges_created": len(mutations.get("bridges_created", [])), "timestamp": datetime.now().isoformat()})
        session["total_concepts_added"] += len(mutations.get("concepts_added", []))
        session["total_relationships_added"] += len(mutations.get("relationships_added", []))

    @classmethod
    def get_session(cls) -> Dict[str, Any]:
        return cls.init_session()
    @classmethod
    def clear_session(cls) -> None:
        if cls.SESSION_KEY in st.session_state:
            del st.session_state[cls.SESSION_KEY]


# ============================================================================
# QDWA — Query Distillation & Weighted Allocation (FULL IMPLEMENTATION)
# ============================================================================
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import hashlib

QDWA_CATEGORIES = {
    "Laser_Beam_Geometry": [
        "laser_beam_profile", "beam_profile_configuration",
    ],
    "Thermophysical_Properties": [
        "thermal_conductivity", "absorptivity", "gibbs_free_energy",
        "interfacial_energy", "temperature_field", "phase_field_order_parameter",
        "phase_transformation", "alloy_composition",
    ],
    "Melt_Pool_Dynamics": [
        "multicomponent_alloy", "high_entropy_alloy", "melt_pool",
        "solid_substrate", "melt_pool_geometry", "marangoni_convection",
        "heat_mass_transfer",
    ],
    "Defect_Formation": [
        "powder_bed", "powder_packing_density", "spatter_formation",
        "porosity_formation", "defect_suppression", "residual_stress",
    ],
    # v6.3 — 5th pillar: the 6 laser-processing configurations themselves
    # (internal ontology keys config_a … config_f; shown as "Config. A–F" in the GUI).
    "Configurations": [
        "phase_field_method", "multiphysics_coupling", "finite_element_analysis",
        "physics_informed_digital_twins",
        "config_a", "config_b", "config_c", "config_d", "config_e", "config_f",
    ],
    # v6.4 — 6th pillar: microstructure evolution phenomena.
    "Materials_Microstructure": [
        "grain_growth", "precipitate_distribution", "texture_development",
        "recrystallization", "dendritic_growth", "solidification_structure",
        "microstructure_evolution",
    ],
    # v6.4 — 7th pillar: alloy design and solute management.
    # NOTE: multicomponent_alloy and high_entropy_alloy also appear under
    # Melt_Pool_Dynamics (where they physically belong as the substrate
    # being melted). They are intentionally cross-listed here so that
    # queries about *alloy design* (rather than *melt pool behavior*) can
    # route weight to this pillar via the soft_category_membership()
    # cosine against the centroid. The centroid is the mean of all seed
    # embeddings, so the cross-listing shifts the centroid toward
    # alloy-design vocabulary without changing the per-concept ownership
    # in the ontology.
    "Multicomponent_Alloy_Systems": [
        "alloy_design", "element_partitioning", "intermetallic_compounds_multicomponent",
        "solid_solution_strengthening", "composition_optimization",
        "multicomponent_alloy", "high_entropy_alloy",
    ],
    # v6.4 — 8th pillar: process robustness and statistical reliability.
    "Uncertainty_Minimization": [
        "process_stability", "parameter_sensitivity", "error_propagation",
        "model_validation", "statistical_confidence", "robustness_optimization",
    ],
}

CATEGORY_SHORT_NAMES = {
    "Laser_Beam_Geometry": "Beam Geom",
    "Thermophysical_Properties": "Thermophys",
    "Melt_Pool_Dynamics": "Melt Pool",
    "Defect_Formation": "Defects",
    "Configurations": "Config. A–F",
    "Materials_Microstructure": "Microstruct",       # v6.4 NEW
    "Multicomponent_Alloy_Systems": "Alloy Sys",     # v6.4 NEW
    "Uncertainty_Minimization": "Uncertainty",       # v6.4 NEW
}

CATEGORY_COLORS = {
    "Laser_Beam_Geometry":          "#3B82F6",
    "Thermophysical_Properties":    "#F59E0B",
    "Melt_Pool_Dynamics":           "#10B981",
    "Defect_Formation":             "#EF4444",
    "Configurations":         "#8B5CF6",
    "Materials_Microstructure":     "#EC4899",   # Pink   — v6.4 NEW
    "Multicomponent_Alloy_Systems": "#06B6D4",   # Cyan   — v6.4 NEW
    "Uncertainty_Minimization":     "#84CC16",   # Lime   — v6.4 NEW
}


class QDWAWeightAllocator:
    """
    Query Distillation & Weighted Allocation engine.

    Given a user query and a pre-built DomainOntology with embeddings,
    computes an 8-pillar weight vector (α₁…α₈) that sums to 1.

    v6.6: The 8 pillars are laser_beam_geometry, phase_properties,
    melt_pool_dynamics, defect_formation, computational_models
    (displayed as "Configurations A–F"), materials_microstructure,
    multicomponent_alloy_systems, and uncertainty_minimization.  The
    `computational_models` pillar is seeded by the 6 manuscript
    configuration concepts (config_a … config_f); queries mentioning
    "Config. A", "Gaussian beam", etc. route weight to this pillar.
    """

    def __init__(
        self,
        ontology: "DomainOntology",
        encoder: "SentenceTransformer",
        temperature: float = 0.15,
        keyword_boost: float = 0.30,
    ):
        self.ontology = ontology
        self.encoder = encoder
        self.temperature = temperature
        self.keyword_boost = keyword_boost
        self._centroids: Optional[Dict[str, np.ndarray]] = None
        self._last_query: str = ""
        self._last_weights: Dict[str, float] = {}
        self._last_raw_scores: Dict[str, float] = {}
        self._last_keyword_hits: Dict[str, int] = {}
        self._last_query_embedding: Optional[np.ndarray] = None

    def build_centroids(self) -> None:
        """Pre-compute category centroid embeddings."""
        self._centroids = {}
        for cat_name, concept_keys in QDWA_CATEGORIES.items():
            embeddings = []
            for key in concept_keys:
                node = self.ontology.concepts.get(key)
                if node is not None and node.embedding is not None:
                    embeddings.append(node.embedding)
                else:
                    emb = self.encoder.encode(
                        key.replace("_", " "), normalize_embeddings=True
                    )
                    embeddings.append(emb)
            if embeddings:
                centroid = np.mean(embeddings, axis=0)
                centroid = centroid / (np.linalg.norm(centroid) + 1e-9)
                self._centroids[cat_name] = centroid

    @property
    def centroids(self) -> Dict[str, np.ndarray]:
        if self._centroids is None:
            self.build_centroids()
        return self._centroids

    def compute_weights(self, query: str) -> Dict[str, float]:
        """
        Full QDWA pipeline: embed query → score → softmax → boost → normalize.
        Returns dict  {category_full_name: weight_float}.
        """
        self._last_query = query
        query_emb = self.encoder.encode(query, normalize_embeddings=True)
        self._last_query_embedding = query_emb

        raw_scores = {}
        for cat_name, centroid in self.centroids.items():
            sim = float(np.dot(query_emb, centroid))
            raw_scores[cat_name] = sim
        self._last_raw_scores = raw_scores

        temp_scaled = {k: v / self.temperature for k, v in raw_scores.items()}
        max_val = max(temp_scaled.values())
        exp_vals = {k: np.exp(v - max_val) for k, v in temp_scaled.items()}
        total_exp = sum(exp_vals.values())
        weights = {k: v / total_exp for k, v in exp_vals.items()}

        query_lower = query.lower()
        keyword_hits = {}
        for cat_name, concept_keys in QDWA_CATEGORIES.items():
            hits = 0
            for key in concept_keys:
                node = self.ontology.concepts.get(key)
                if key.replace("_", " ") in query_lower:
                    hits += 1
                if node:
                    for syn in node.synonyms:
                        if syn in query_lower:
                            hits += 1
            keyword_hits[cat_name] = hits
        self._last_keyword_hits = keyword_hits

        beta = self.keyword_boost
        boosted = {
            k: weights[k] * (1.0 + beta * keyword_hits[k])
            for k in weights
        }
        total_boosted = sum(boosted.values())
        final_weights = {k: v / total_boosted for k, v in boosted.items()}
        self._last_weights = final_weights
        return final_weights

    @property
    def weights(self) -> Dict[str, float]:
        return self._last_weights

    @property
    def raw_scores(self) -> Dict[str, float]:
        return self._last_raw_scores

    @property
    def keyword_hits(self) -> Dict[str, int]:
        return self._last_keyword_hits

    @property
    def query_embedding(self) -> Optional[np.ndarray]:
        return self._last_query_embedding

    def get_major_category(self) -> Tuple[str, float]:
        """Return (category_name, weight) of the highest-weight category."""
        if not self._last_weights:
            return ("N/A", 0.0)
        return max(self._last_weights.items(), key=lambda x: x[1])

    def get_ranked_categories(self) -> List[Tuple[str, float]]:
        """Return categories sorted by weight descending."""
        return sorted(self._last_weights.items(), key=lambda x: x[1], reverse=True)

    def weights_dataframe(self) -> pd.DataFrame:
        """Return a tidy DataFrame for display / plotting."""
        rows = []
        for cat, w in self._last_weights.items():
            rows.append({
                "Category": cat,
                "Short Name": CATEGORY_SHORT_NAMES[cat],
                "Weight": w,
                "Raw Similarity": self._last_raw_scores.get(cat, 0.0),
                "Keyword Hits": self._last_keyword_hits.get(cat, 0),
                "Color": CATEGORY_COLORS[cat],
                "Is Major": cat == self.get_major_category()[0],
            })
        return pd.DataFrame(rows)


@st.cache_resource(show_spinner="Building QDWA weight allocator…")
def init_qdwa_allocator(
    _ontology: "DomainOntology",
    _encoder: "SentenceTransformer",
    temperature: float = 0.15,
    keyword_boost: float = 0.30,
) -> QDWAWeightAllocator:
    allocator = QDWAWeightAllocator(
        ontology=_ontology,
        encoder=_encoder,
        temperature=temperature,
        keyword_boost=keyword_boost,
    )
    allocator.build_centroids()
    return allocator


def run_qdwa_and_show_weights(qdwa: QDWAWeightAllocator, query: str):
    """Compute weights and render the numeric weight table."""
    weights = qdwa.compute_weights(query)
    df = qdwa.weights_dataframe()
    major_cat, major_w = qdwa.get_major_category()

    st.markdown("### 🎯 QDWA Category Weights")
    # v6.3.2 FIX: was `st.columns(4)` + `cols[i]` which crashed with IndexError
    # when the QDWA weight DataFrame grew to 5 rows (5th pillar: numerical_models).
    # Now uses a chunked, index-agnostic layout that handles any number of
    # categories and never relies on the DataFrame index being 0..n-1.
    N_PER_ROW = 4  # visual: max 4 cards per row for readability
    if df.empty:
        st.info("No QDWA categories to display.")
    else:
        for chunk_start in range(0, len(df), N_PER_ROW):
            chunk = df.iloc[chunk_start:chunk_start + N_PER_ROW]
            cols = st.columns(len(chunk))
            for col, (_, row) in zip(cols, chunk.iterrows()):
                with col:
                    is_major = row["Is Major"]
                    border = "3px solid #FFD700" if is_major else "1px solid #333"
                    st.markdown(
                        f"""
                        <div style="border:{border}; border-radius:8px; padding:12px;
                                    background:{row['Color']}22; text-align:center;">
                            <div style="font-size:12px; color:{row['Color']}; font-weight:600;">
                                {row['Short Name']}
                            </div>
                            <div style="font-size:28px; font-weight:700; color:{row['Color']};
                                        margin:4px 0;">
                                {row['Weight']:.1%}
                            </div>
                            <div style="font-size:10px; color:#888;">
                                raw={row['Raw Similarity']:.3f} · hits={int(row['Keyword Hits'])}
                            </div>
                            {"⭐ MAJOR" if is_major else ""}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    with st.expander("📊 Weight detail table", expanded=False):
        show_df = df.drop(columns=["Color"]).copy()
        show_df["Category"] = show_df["Category"].map(display_qdwa_category)
        show_df["Weight"] = show_df["Weight"].map("{:.4f}".format)
        show_df["Raw Similarity"] = show_df["Raw Similarity"].map("{:.4f}".format)
        st.dataframe(show_df, width="stretch", hide_index=True)

    return df, major_cat, major_w


# ============================================================================
# ENHANCED render_qdwa_tab (Methodology + Math + Customization)
# ----------------------------------------------------------------------------
# v6.2 FIX: consume the panel's returned dict instead of reading a widget key.
# ============================================================================

def render_qdwa_tab(qdwa: QDWAWeightAllocator, query: str, metrics: RunMetricsLogger):
    """Full tab: compute weights → methodology highlight → charts → math."""
    metrics.start_step("QDWA weight computation")
    df, major_cat, major_w = run_qdwa_and_show_weights(qdwa, query)
    metrics.end_step(extra={"major": major_cat, "major_weight": major_w})
    # v6.6: the highlight names the major category the way the cards do
    major_disp = display_qdwa_category(major_cat)

    # --- Customization Panel ---
    post_params = render_qdwa_customization_panel()

    # --- Methodology & Category Dominance Highlight ---
    st.markdown("### 🧠 Methodology & Category Dominance")
    W = qdwa.weights
    H = -sum(w * math.log(w) for w in W.values() if w > 1e-12)
    # v6.3.2 FIX: was `math.log(4)` (hardcoded for 4 pillars). Now uses
    # `math.log(len(W))` so it generalizes to the 5-pillar case.
    c = float(np.clip(1.0 - H / math.log(len(W)), 0.0, 1.0))

    col_m1, col_m2 = st.columns([2, 1])
    with col_m1:
        if c > 0.6:
            st.markdown(f"""
            <div style="padding: 15px; border-radius: 8px; background: rgba(16, 185, 129, 0.1); border-left: 5px solid #10B981;">
                <h4 style="margin:0; color:#065F46;">🎯 Major Category Focus (Specialized)</h4>
                <p style="margin:5px 0 0 0; color:#047857;">
                    The query is heavily dominated by <b>{major_disp}</b> ({major_w:.1%}).
                    The system will prioritize deep-dive experts and causal chains in this domain.
                </p>
            </div>
            """, unsafe_allow_html=True)
        elif c < 0.4:
            st.markdown(f"""
            <div style="padding: 15px; border-radius: 8px; background: rgba(59, 130, 246, 0.1); border-left: 5px solid #3B82F6;">
                <h4 style="margin:0; color:#1E3A8A;">🌐 Plural / Multi-Disciplinary</h4>
                <p style="margin:5px 0 0 0; color:#1E40AF;">
                    The query spans multiple domains relatively equally. The system will activate cross-domain bridge concepts and broad routing.
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="padding: 15px; border-radius: 8px; background: rgba(245, 158, 11, 0.1); border-left: 5px solid #F59E0B;">
                <h4 style="margin:0; color:#78350F;">⚖️ Balanced Distribution</h4>
                <p style="margin:5px 0 0 0; color:#92400E;">
                    The query has a primary focus on <b>{major_disp}</b> but maintains strong relevance to secondary categories.
                </p>
            </div>
            """, unsafe_allow_html=True)
    with col_m2:
        st.metric("Concentration Index ($c$)", f"{c:.3f}")
        st.caption("1.0 = Single Category\n0.0 = Uniform Plural")

    st.markdown("---")

    chart_options = ["📊 Bar Chart", "🍩 Donut Chart", "🕸️ Radar / Spider",
                     "🔄 Sankey Flow (Simple)", "🌊 Two-Way Sankey (Terms→Cats)",
                     "🎛️ Chord (Radial)", "🔥 Heatmap", "📈 All Charts (Gallery)"]
    chosen = st.selectbox("Select visualization", chart_options, index=0)
    metrics.start_step(f"QDWA chart: {chosen}")

    # Use panel's returned colormap, never the raw widget-backed key.
    scale = plotly_continuous_scale(post_params.get("cmap", "viridis"))

    if "Bar" in chosen:
        render_qdwa_bar(df, scale, post_params)
    elif "Donut" in chosen:
        render_qdwa_donut(df, scale, post_params)
    elif "Radar" in chosen:
        render_qdwa_radar(df, scale, post_params)
    elif "Sankey" in chosen and "Two-Way" not in chosen:
        render_qdwa_sankey(df, query, scale, post_params)
    elif "Two-Way" in chosen:
        render_qdwa_sankey_twoway(query, df, scale, post_params)
    elif "Chord" in chosen:
        render_qdwa_chord(df, scale, post_params)
    elif "Heatmap" in chosen:
        render_qdwa_heatmap(df, scale, post_params)
    elif "Gallery" in chosen:
        c1, c2 = st.columns(2)
        with c1:
            render_qdwa_bar(df, scale, post_params)
        with c2:
            render_qdwa_donut(df, scale, post_params)
        render_qdwa_radar(df, scale, post_params)
        c3, c4 = st.columns(2)
        with c3:
            render_qdwa_sankey(df, query, scale, post_params)
        with c4:
            render_qdwa_heatmap(df, scale, post_params)
    metrics.end_step()

    # v6.6: name the categories the way the cards do (keys stay internal)
    hits_disp = {display_qdwa_category(k): v for k, v in qdwa.keyword_hits.items()}
    with st.expander("🧮 QDWA Mathematical Framework (Robust Explanation)", expanded=False):
        st.markdown(r"""
        #### 🧮 QDWA Mathematical Framework
        The Query Distillation & Weighted Allocation (QDWA) strategy maps a natural language query $\mathbf{q}$ to an $N$-dimensional weight vector $\mathbf{W} = [\alpha_1, \alpha_2, \ldots, \alpha_N]$ (currently $N=8$) representing relevance to Laser Beam Geometry, Thermophysical Properties, Melt Pool Dynamics, Defect Formation, Configurations A–F, Microstructure, Alloy Systems, and Uncertainty domains.

        **Stage 1: Query Embedding**
        $$ \mathbf{e}_q = f_{\text{enc}}(\mathbf{q}) \in \mathbb{R}^d $$
        *Intuition:* The query is mapped to a dense semantic vector using a SentenceTransformer.

        **Stage 2: Category Centroids**
        $$ \mathbf{e}_{c_i} = \frac{1}{|S_i|} \sum_{j \in S_i} \mathbf{e}_j, \quad \hat{\mathbf{e}}_{c_i} = \frac{\mathbf{e}_{c_i}}{\|\mathbf{e}_{c_i}\|_2} $$
        *Intuition:* Each category is represented by the normalized mean of its seed concept embeddings.

        **Stage 3: Cosine Similarity & Temperature Softmax**
        $$ s_i = \hat{\mathbf{e}}_q \cdot \hat{\mathbf{e}}_{c_i}, \quad \alpha_i = \frac{\exp(s_i / \tau)}{\sum_{j=1}^{N} \exp(s_j / \tau)} $$
        *Intuition:* $\tau$ (temperature) controls the "sharpness" of the distribution. Low $\tau$ yields a one-hot-like distribution (strong major category), while high $\tau$ yields a uniform distribution (plural).

        **Stage 4: Keyword Evidence Boost**
        $$ \alpha_i^{\text{final}} = \frac{\alpha_i (1 + \beta \cdot k_i)}{\sum_j \alpha_j (1 + \beta \cdot k_j)} $$
        *Intuition:* $\beta$ (boost) amplifies categories where exact domain keywords $k_i$ are found in the query, grounding the semantic similarity in explicit terminology.

        **Stage 5: Concentration & Routing Depth**
        $$ H(\mathbf{W}) = -\sum_{i=1}^{N} \alpha_i^{\text{final}} \log(\alpha_i^{\text{final}}), \quad c = 1 - \frac{H(\mathbf{W})}{\log N} $$
        *Intuition:* $c \in [0, 1]$ measures category dominance. $c \to 1$ implies a single major category (specialized routing, depth $K=4$). $c \to 0$ implies a plural query (broad routing, depth $K=2$). Here $N$ is the number of active QDWA pillars (currently 8).
        """)
        st.markdown(f"""
        | Parameter | Current Value | Meaning |
        |-----------|-------|---------|
        | τ (temperature) | {qdwa.temperature} | Low → sharper distribution |
        | β (boost) | {qdwa.keyword_boost} | Per-keyword-hit multiplier |
        | $k_i$ (keyword hits) | {hits_disp} | Exact matches in category $i$ |
        | $c$ (concentration) | {c:.3f} | Dominance index |
        """)

    csv = df.drop(columns=["Color"]).to_csv(index=False)
    st.download_button("⬇️ Download weights CSV", csv.encode("utf-8"),
                       file_name=f"qdwa_weights_{hashlib.md5(query.encode()).hexdigest()[:8]}.csv",
                       mime="text/csv")


# ============================================================================
# LLM QUERY PANEL (Sidebar)
# ============================================================================
def render_llm_query_panel(ontology: Any, expander: DynamicOntologyExpander, full_graph: nx.Graph) -> Optional[QueryAnalysisResult]:
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🔍 LLM-Guided Query")
    st.sidebar.caption("Ask a question to dynamically expand the ontology and focus the graph")

    session = QuerySessionManager.get_session()
    mode = st.sidebar.selectbox("Analysis Engine", ["auto", "fallback", "openai", "local"], index=["auto", "fallback", "openai", "local"].index(session.get("analyzer_mode", "auto")), key="llm_mode_select")
    session["analyzer_mode"] = mode

    api_key = None
    if mode in ("auto", "openai"):
        api_key = st.sidebar.text_input("OpenAI API Key (optional)", type="password", value=os.environ.get("OPENAI_API_KEY", ""), key="openai_key_input")

    local_model = None
    # ---------- Check Ollama status ONCE per render ----------
    ollama_info = _check_ollama_available()
    if ollama_info["running"]:
        st.sidebar.success(
            f"✅ Ollama server running — {len(ollama_info['models'])} model(s) available"
        )
    else:
        st.sidebar.warning(
            f"⚠️ Ollama unavailable: {ollama_info.get('error', 'unknown')}"
        )

    st.sidebar.markdown("#### 🖥️ Local LLM Model")
    st.sidebar.caption(
        "🟢/🟡 Ollama models auto-detected from local server. 🔵 HuggingFace direct-load models require ~4-bit NF4 VRAM. "
        "When images are uploaded, the VLM Model selector below controls pixel reading; this Local LLM selector does not."
    )

    # ---------- LLM REGISTRY (text-only) ----------
    LOCAL_LLM_REGISTRY = {
        # ---- Rule-based (no GPU) ----
        "Fallback (Rule-based, no LLM)":
            {"backend": "fallback", "tag": None, "size_gb": 0},

        # ---- Ollama: Sub-1B ----
        "🟢 [Ollama] qwen2.5:0.5b (397 MB)":
            {"backend": "ollama", "tag": "qwen2.5:0.5b", "size_gb": 0.39},

        # ---- Ollama: 1–3B ----
        "🟢 [Ollama] qwen2.5:1.5b (986 MB)":
            {"backend": "ollama", "tag": "qwen2.5:1.5b", "size_gb": 0.96},
        "🟢 [Ollama] qwen2.5:3b (1.9 GB)":
            {"backend": "ollama", "tag": "qwen2.5:3b", "size_gb": 1.9},

        # ---- Ollama: 4–8B ----
        "🟢 [Ollama] qwen2.5:7b (4.7 GB)":
            {"backend": "ollama", "tag": "qwen2.5:7b", "size_gb": 4.7},
        "🟢 [Ollama] llama3:latest (4.7 GB)":
            {"backend": "ollama", "tag": "llama3:latest", "size_gb": 4.7},

        # ---- Ollama: 9–15B ----
        "🟡 [Ollama] qwen2.5:14b (9.0 GB)":
            {"backend": "ollama", "tag": "qwen2.5:14b", "size_gb": 9.0},

        # ---- Ollama: 16B+ (NEW — larger Qwen3 models, integrated per user request) ----
        "🟡 [Ollama] qwen3:30b-a3b (18 GB)":
            {"backend": "ollama", "tag": "qwen3:30b-a3b", "size_gb": 18.0},
        "🟡 [Ollama] qwen3:32b (20 GB)":
            {"backend": "ollama", "tag": "qwen3:32b", "size_gb": 20.0},
        # v6.5.1 NEW — Qwen4 35B-A3B MoE (3B active params), integrated per user request
        "🟠 [Ollama Multimodal] qwen4:35b-a3b (37 GB)":
            {"backend": "ollama", "tag": "qwen4:35b-a3b", "size_gb": 37.0, "vision": True},

        # ---- Ollama: Mistral family (NEW — integrated per user request) ----
        "🟢 [Ollama] ministral-3:8b (6.0 GB)":
            {"backend": "ollama", "tag": "ministral-3:8b", "size_gb": 6.0},
        "🟡 [Ollama] ministral-3:14b (9.1 GB)":
            {"backend": "ollama", "tag": "ministral-3:14b", "size_gb": 9.1},
        "🟡 [Ollama] mistral-small3.2:latest (15 GB)":
            {"backend": "ollama", "tag": "mistral-small3.2:latest", "size_gb": 15.0},

        # ---- HuggingFace direct-load (existing) ----
        "🔵 [HF] DistilGPT-2 (82M, fastest)":
            {"backend": "hf", "tag": "distilgpt2", "size_gb": 0.3},
        "🔵 [HF] Qwen2.5-0.5B-Instruct (500M, best JSON)":
            {"backend": "hf", "tag": "Qwen/Qwen2.5-0.5B-Instruct", "size_gb": 1.0},
        "🔵 [HF] Qwen2.5-7B-Instruct (7.6B, high quality)":
            {"backend": "hf", "tag": "Qwen/Qwen2.5-7B-Instruct", "size_gb": 5.0},
        "🔵 [HF] Qwen2.5-14B-Instruct (15B, balanced)":
            {"backend": "hf", "tag": "Qwen/Qwen2.5-14B-Instruct", "size_gb": 9.0},
        "🟠 [HF] Qwen3-30B-A3B-Instruct (MoE 30B/3B active, ~18 GB 4-bit)":
            {"backend": "hf", "tag": "Qwen/Qwen3-30B-A3B-Instruct", "size_gb": 18.0},
        "🔴 [HF] Qwen3-32B-Instruct (dense 32B, ~20 GB 4-bit)":
            {"backend": "hf", "tag": "Qwen/Qwen3-32B-Instruct", "size_gb": 20.0},
    }

    # ---------- LLM model dropdown ----------
    llm_display_names = list(LOCAL_LLM_REGISTRY.keys())
    # Default to first Ollama model if available, else fallback
    default_idx = 0
    if ollama_info["running"]:
        for i, name in enumerate(llm_display_names):
            if "[Ollama]" in name:
                default_idx = i
                break

    selected_display = st.sidebar.selectbox(
        "Select LLM model:", options=llm_display_names, index=default_idx,
        key="local_model_select",
    )
    selected_entry = LOCAL_LLM_REGISTRY[selected_display]
    backend = selected_entry["backend"]
    model_tag = selected_entry["tag"]

    # Show availability badge
    if backend == "ollama":
        if _ollama_has_model(model_tag):
            st.sidebar.success(f"✅ `{model_tag}` pulled locally ({selected_entry['size_gb']:.1f} GB)")
        else:
            st.sidebar.error(f"❌ `{model_tag}` NOT pulled — run: `ollama pull {model_tag}`")
    elif backend == "hf":
        st.sidebar.caption(f"🔵 HuggingFace direct-load (~{selected_entry['size_gb']:.0f} GB VRAM at 4-bit)")
    else:
        st.sidebar.caption("🟢 Pure rule-based fallback (no model needed)")

    # Preserve backwards-compat: legacy code reads `local_model` (the HF id)
    # and `st.session_state['selected_local_model']`.  New code also stores
    # the backend so the routing block can dispatch correctly.
    local_model = model_tag
    st.session_state['selected_local_model'] = model_tag
    st.session_state['selected_local_backend'] = backend

    # ---------- VLM model dropdown ----------
    st.sidebar.markdown("#### 👁️ VLM Model (Vision-Language)")
    st.sidebar.caption(
        "Reads uploaded images directly. Generic scientific-image analysis is the default; "
        "Config A-F attribution is an optional separate workflow. "
        "No special image filenames or pre-built configuration mapping are required."
    )

    # ---------- VLM REGISTRY (vision + text) ----------
    LOCAL_VLM_REGISTRY = {
        # ---- Ollama VLMs: small ----
        "🟢 [Ollama] qwen3-vl:2b (1.9 GB)":
            {"backend": "ollama", "tag": "qwen3-vl:2b", "size_gb": 1.9},
        "🟢 [Ollama] qwen2.5vl:3b (3.2 GB)":
            {"backend": "ollama", "tag": "qwen2.5vl:3b", "size_gb": 3.2},

        # ---- Ollama VLMs: medium ----
        "🟢 [Ollama] qwen3-vl:4b (3.3 GB)":
            {"backend": "ollama", "tag": "qwen3-vl:4b", "size_gb": 3.3},
        "🟢 [Ollama] blaifa/InternVL3_5:8b (5.7 GB)":
            {"backend": "ollama", "tag": "blaifa/InternVL3_5:8b", "size_gb": 5.7},
        "🟢 [Ollama] qwen2.5vl:7b (6.0 GB)":
            {"backend": "ollama", "tag": "qwen2.5vl:7b", "size_gb": 6.0},

        # ---- Ollama VLMs: large (NEW — larger Qwen3-VL models, integrated per user request) ----
        "🟡 [Ollama] qwen3-vl:30b (19 GB)":
            {"backend": "ollama", "tag": "qwen3-vl:30b", "size_gb": 19.0},
        "🟡 [Ollama] qwen3-vl:32b (20 GB)":
            {"backend": "ollama", "tag": "qwen3-vl:32b", "size_gb": 20.0},
        # Qwen4-35B-A3B is natively multimodal: it can serve as the Pass 0
        # schematic reader and the Pass 1/2 reasoning model in one pipeline.
        # Ollama currently lists the standard tag at approximately 37 GB.
        "🟠 [Ollama Vision] qwen4:35b-a3b (37 GB)":
            {"backend": "ollama", "tag": "qwen4:35b-a3b", "size_gb": 37.0, "vision": True},

        # ---- HuggingFace direct-load VLMs (existing) ----
        "🔵 [HF] Qwen2.5-VL-7B-Instruct (~6 GB 4-bit)":
            {"backend": "hf", "tag": "Qwen/Qwen2.5-VL-7B-Instruct", "size_gb": 6.0},
        "🟠 [HF] Qwen3-VL-30B-Instruct (~19 GB 4-bit)":
            {"backend": "hf", "tag": "Qwen/Qwen3-VL-30B-Instruct", "size_gb": 19.0},
        "🔴 [HF] Qwen3-VL-32B-Instruct (~20 GB 4-bit)":
            {"backend": "hf", "tag": "Qwen/Qwen3-VL-32B-Instruct", "size_gb": 20.0},
    }

    vlm_display_names = list(LOCAL_VLM_REGISTRY.keys())
    default_vlm_idx = 0
    if ollama_info["running"]:
        # Prefer Qwen4 as the default end-to-end multimodal model when it is
        # already installed. Otherwise retain the first Ollama entry as before.
        qwen4_idx = next((
            i for i, name in enumerate(vlm_display_names)
            if LOCAL_VLM_REGISTRY[name].get("tag", "").lower() == "qwen4:35b-a3b"
            and _ollama_has_model("qwen4:35b-a3b")
        ), None)
        if qwen4_idx is not None:
            default_vlm_idx = qwen4_idx
            if not st.session_state.get("_vlm_qwen4_primary_default_migrated_v71"):
                # v7.0's persisted selectbox state can otherwise mask the new
                # multimodal default; migrate once, then preserve user choices.
                st.session_state["vlm_model_select"] = vlm_display_names[qwen4_idx]
                st.session_state["_vlm_qwen4_primary_default_migrated_v71"] = True
        else:
            for i, name in enumerate(vlm_display_names):
                if "[Ollama" in name:
                    default_vlm_idx = i
                    break

    selected_vlm_display = st.sidebar.selectbox(
        "Select VLM model:", options=vlm_display_names, index=default_vlm_idx,
        key="vlm_model_select",
    )
    vlm_entry = LOCAL_VLM_REGISTRY[selected_vlm_display]
    vlm_backend = vlm_entry["backend"]
    vlm_tag = vlm_entry["tag"]

    if vlm_backend == "ollama" and not _model_has_vision(vlm_tag):
        st.sidebar.warning(
            f"`{vlm_tag}` is not recognised as a vision-capable model. "
            "Pass 0 will use the separately selected installed vision reader, "
            "while the selected model performs text-only reasoning. To use one "
            "model for both vision and reasoning, select Qwen4:35b-A3B."
        )
    elif vlm_backend == "ollama" and "qwen4" in vlm_tag.lower():
        st.sidebar.success(
            "Qwen4 is natively multimodal: this selected model can read images in "
            "Pass 0 and retain the same images in Passes 1 and 2."
        )

    if vlm_backend == "ollama":
        if _ollama_has_model(vlm_tag):
            _local_size_gb = _ollama_size_gb(vlm_tag) or vlm_entry['size_gb']
            st.sidebar.success(f"✅ `{vlm_tag}` pulled locally ({_local_size_gb:.1f} GB)")
        else:
            st.sidebar.error(f"❌ `{vlm_tag}` NOT pulled — run: `ollama pull {vlm_tag}`")
    else:
        st.sidebar.caption(f"🔵 HuggingFace direct-load (~{vlm_entry['size_gb']:.0f} GB VRAM at 4-bit)")

    # Preserve legacy session-state key for downstream code; also store backend.
    selected_vlm_model = vlm_tag
    st.session_state['selected_vlm_model'] = vlm_tag
    st.session_state['selected_vlm_backend'] = vlm_backend

    if vlm_backend == "ollama":
        st.sidebar.markdown("#### 🖼️ Image-analysis workflow")
        _image_workflow_options = [
            "Generic scientific-image analysis (default)",
            "Config A-F attribution (optional)",
        ]
        # One-time migration: do not let an older saved Config A-F choice
        # silently force generic conceptual figures into configuration mode.
        # Users remain free to choose Config A-F explicitly after this migration.
        if not st.session_state.get("_vlm_generic_image_workflow_default_migrated_v74"):
            st.session_state["vlm_image_analysis_workflow"] = _image_workflow_options[0]
            st.session_state["_vlm_generic_image_workflow_default_migrated_v74"] = True
        image_workflow_label = st.sidebar.radio(
            "How should uploaded images be analysed?",
            options=_image_workflow_options,
            index=0,
            key="vlm_image_analysis_workflow",
            help=(
                "Generic mode reads arbitrary figures, plots, diagrams, micrographs and photographs directly. "
                "It does not expect Config_A-F filenames, a fixed number of images, or a figure-to-configuration map. "
                "Choose Config A-F only when the uploaded images really represent those six configurations."
            ),
        )
        image_analysis_mode = "config" if image_workflow_label.startswith("Config") else "generic"
        st.session_state["vlm_image_analysis_mode"] = image_analysis_mode
    else:
        image_analysis_mode = "legacy_hf"
        st.sidebar.caption(
            "The generic/config workflow selector currently applies to the Ollama VLM pipeline. "
            "For standalone arbitrary-image reading with the native multimodal single-model path, "
            "select the Ollama Qwen4 model above."
        )

    # Pass 0 is the pixel-only generic image reader. Qwen4 appears in the
    # installed-reader list because _model_has_vision recognises its native
    # multimodal capability. The override selector is Ollama-specific; the
    # image-resolution controls below are created exactly once for either
    # backend so Streamlit widget identities cannot collide.
    _pulled_vision = []
    if vlm_backend == "ollama":
        _pulled_vision_map = {
            str(tag).lower(): str(tag)
            for tag in (ollama_info.get("models", {}) or {}).keys()
            if _model_has_vision(tag)
        }
        _vision_priority = [
            "qwen4:35b-a3b", "qwen3-vl:32b", "qwen3-vl:30b",
            "qwen2.5vl:7b", "qwen3-vl:4b", "qwen2.5vl:3b", "qwen3-vl:2b",
            "blaifa/internvl3_5:8b", "llava:latest", "minicpm-v:latest", "gemma3:latest",
        ]
        for _candidate in _vision_priority:
            _match = _pulled_vision_map.get(_candidate.lower())
            if _match and _match not in _pulled_vision:
                _pulled_vision.append(_match)
        for _tag in sorted(_pulled_vision_map.values(), key=str.lower):
            if _tag not in _pulled_vision:
                _pulled_vision.append(_tag)

        _vision_opts = ["Automatic"] + _pulled_vision
        _default_pass0 = _pulled_vision_map.get("qwen4:35b-a3b", "Automatic")
        # One-time migration to Qwen4 as the initial Pass 0 reader if installed.
        # Do not rewrite the selection on subsequent Streamlit reruns.
        if ("qwen4:35b-a3b" in _pulled_vision_map
                and not st.session_state.get("_vlm_pass0_qwen4_default_migrated_v73")):
            if st.session_state.get("vlm_pass0_model", "Automatic") == "Automatic":
                st.session_state["vlm_pass0_model"] = _default_pass0
            st.session_state["_vlm_pass0_qwen4_default_migrated_v73"] = True

        _saved_vision = st.session_state.get("vlm_pass0_model", _default_pass0)
        if _saved_vision not in _vision_opts:
            _saved_vision = _default_pass0
            st.session_state["vlm_pass0_model"] = _saved_vision
        st.sidebar.selectbox(
            "Pass 0 schematic-reader model:", options=_vision_opts,
            index=_vision_opts.index(_saved_vision), key="vlm_pass0_model",
            help=(
                "Qwen4:35b-a3b is preferred when installed. Automatic uses the "
                "selected primary model when it is vision-capable; otherwise it "
                "routes to the first installed vision model. The selected reader "
                "is used for the pixel-only schematic pass."
            ),
        )
        if not _pulled_vision:
            st.sidebar.warning(
                "No Ollama vision model detected. Install Qwen4 with "
                "`ollama pull qwen4:35b-a3b`, or use another supported vision model."
            )

    # Shared Pass 0 image controls — instantiated once regardless of backend.
    st.sidebar.checkbox(
        "Read full figures with overlapping 2×2 high-resolution tiles",
        value=True, key="vlm_pass0_use_tiles",
        help=(
            "The full image preserves overall layout and feedback-loop topology; "
            "overlapping crops improve reading of small panel labels, axis bins, "
            "element symbols, numbers and units. Applies to Qwen4 and other readers."
        ),
    )
    st.sidebar.slider(
        "Pass 0 maximum image side (pixels)", min_value=1024, max_value=3072,
        value=2048, step=256, key="vlm_pass0_max_side",
    )
    st.sidebar.slider(
        "Pass 0 minimum evidence confidence", min_value=0.0, max_value=0.9,
        value=0.35, step=0.05, key="vlm_pass0_min_confidence",
        help=(
            "Lower values retain more candidate detections for human review. "
            "VLM-reported confidence is not a calibrated probability. "
            "The debugging default is 0.35; inspect the evidence before lowering it further."
        ),
    )
    st.sidebar.checkbox(
        "Show Pass 0 extraction diagnostics and raw JSON",
        value=False, key="vlm_pass0_debug",
        help=(
            "Shows per-image summaries, extracted entities, relationships, and raw VLM output "
            "after analysis. Raw responses are stored only in the current Streamlit session."
        ),
    )

    # Ollama's default context is too small for multi-figure visual analysis.
    # Use 65,536 as the starting budget whenever Qwen4 is active (primary
    # model or Pass 0 override), while allowing users to tune it up to the
    # model's documented native 1M context window. Keep a separate saved
    # value for each primary/Pass-0 model pairing.
    if vlm_backend == "ollama":
        _pass0_for_context = str(st.session_state.get("vlm_pass0_model", "Automatic"))
        _qwen4_context_active = (
            "qwen4" in str(vlm_tag).lower()
            or "qwen4" in _pass0_for_context.lower()
        )
        _ctx_profile = f"{vlm_backend}:{vlm_tag}|pass0:{_pass0_for_context}"
        _ctx_profiles = st.session_state.setdefault("vlm_num_ctx_profiles", {})
        if _ctx_profile not in _ctx_profiles:
            _ctx_profiles[_ctx_profile] = 65536 if _qwen4_context_active else 16384
        _ctx_max = 1000000 if _qwen4_context_active else 1500000
        _ctx_current = int(_ctx_profiles[_ctx_profile])
        _ctx_current = min(max(_ctx_current, 4096), _ctx_max)
        # Seed only when the primary/Pass-0 model pairing changes. Otherwise
        # preserve the current widget value so user edits survive reruns.
        if st.session_state.get("_vlm_num_ctx_profile_active") != _ctx_profile:
            st.session_state["vlm_num_ctx"] = _ctx_current
            st.session_state["_vlm_num_ctx_profile_active"] = _ctx_profile
        elif "vlm_num_ctx" not in st.session_state:
            st.session_state["vlm_num_ctx"] = _ctx_current
        st.sidebar.number_input(
            "VLM context window (tokens):",
            min_value=4096, max_value=_ctx_max, step=4096,
            key="vlm_num_ctx",
            help=(
                "Qwen4 supports up to a 1M-token native context; 65,536 is the "
                "default starting budget for dense multi-figure analysis. Larger "
                "contexts can substantially increase RAM/VRAM use. Other models "
                "may have lower practical or architecture-specific limits."
                if _qwen4_context_active else
                "The default is 16,384 tokens for this model pairing. Increase it "
                "if multi-figure prompts exceed the context window; higher values "
                "use more RAM/VRAM and may exceed the model's supported context."
            ),
        )
        _ctx_profiles[_ctx_profile] = int(st.session_state["vlm_num_ctx"])

    # === v6.5: FFT MECHANICAL SOLVER TOGGLE ================================
    st.sidebar.markdown("---")
    st.sidebar.markdown("#### FFT Mechanical Solver (Numba JIT)")
    st.sidebar.caption(
        "Solve div(sigma)=0 via FFT for elastic energy feedback into "
        "phase-field driving force. Uses Qwen to extract mechanical "
        "parameters from your query / JSON / figures.")
    enable_fft = st.sidebar.checkbox(
        "Enable FFT Mechanical Solver", value=False,
        key="enable_fft_solver",
        help=("When enabled, the physics tab will show elastic energy, "
              "stress, eigenstrain, and stiffness visualizations after "
              "you click 'Run FFT Inference' below."))
    if enable_fft:
        if not NUMBA_AVAILABLE:
            st.sidebar.warning("Numba not installed. Install with: pip install numba")
        fft_model_options = ["qwen3:30b-a3b", "qwen4:35b-a3b", "qwen3:32b", "qwen2.5:14b"]
        available_fft_models = [m for m in fft_model_options
                                if _ollama_has_model(m)]
        if not available_fft_models:
            st.sidebar.error(
                "No Qwen models pulled. Run: ollama pull qwen3:30b-a3b")
        else:
            fft_model = st.sidebar.selectbox(
                "Qwen model for parameter extraction:",
                options=available_fft_models, index=0, key="fft_qwen_model")
            fft_grid = st.sidebar.slider(
                "FFT grid resolution:", min_value=64, max_value=512,
                value=256, step=64, key="fft_grid_size")
            with st.sidebar.expander("Manual FFT Parameters (Optional)"):
                st.caption("Leave blank to let Qwen auto-extract.")
                manual_vegard = st.text_input(
                    "Vegard coefficients (JSON):", value="",
                    key="fft_manual_vegard",
                    placeholder='{"Co": 0.012, "Cr": 0.008, ...}')
                manual_stiffness = st.text_input(
                    "Phase stiffness (GPa, JSON):", value="",
                    key="fft_manual_stiffness",
                    placeholder='{"FCC": 200, "LIQUID": 0, ...}')
            if st.sidebar.button("Run FFT Inference", type="primary",
                                 key="fft_run_btn"):
                _run_fft_inference_pipeline(
                    fft_model=fft_model,
                    grid_size=(fft_grid, fft_grid),
                    manual_vegard=manual_vegard,
                    manual_stiffness=manual_stiffness)

    # === v6.3: Multi-image + LaTeX/text + physics-JSON uploaders =========
    st.sidebar.markdown("#### 📎 Attach Context (Optional)")
    st.sidebar.caption(
        "Upload up to 6 arbitrary images. Generic mode analyses each image directly from its pixels; "
        "filenames such as Config_A.png, manuscript captions and LaTeX figure mappings are optional "
        "and are used only if you explicitly select Config A-F attribution."
    )
    # Sequential slots keep each figure's user-defined label tied to its own image.
    n_figure_slots = int(st.sidebar.number_input(
        "Number of figure slots", min_value=1, max_value=6, value=2, step=1,
        key="med_n_figures_v77",
        help="Each slot is read independently and retains its own figure provenance."
    ))
    uploaded_images: List[Any] = []
    uploaded_figure_labels: List[str] = []
    for figure_slot in range(n_figure_slots):
        st.sidebar.markdown(f"**Figure slot {figure_slot + 1}**")
        slot_cols = st.sidebar.columns([3, 2])
        with slot_cols[0]:
            slot_image = st.file_uploader(
                f"Upload Figure {figure_slot + 1}",
                type=["png", "jpg", "jpeg", "webp", "tif", "tiff", "bmp", "gif"],
                key=f"med_fig_upload_v77_{figure_slot}",
                label_visibility="collapsed",
            )
        with slot_cols[1]:
            slot_label = st.text_input(
                "Figure label", value=f"Figure {figure_slot + 1}",
                key=f"med_fig_label_v77_{figure_slot}",
                label_visibility="collapsed",
                help="This label is preserved in visual evidence and Sankey provenance.",
            )
        if slot_image is not None:
            uploaded_images.append(slot_image)
            uploaded_figure_labels.append(slot_label.strip() or f"Figure {figure_slot + 1}")
    st.sidebar.caption(
        "Generic mode reads pixels only; filenames and labels identify provenance but are not visual evidence. "
        "Choose Config A-F attribution only when an explicit mapping exists."
    )
    uploaded_text = st.sidebar.file_uploader(
        "📄 LaTeX / Text Notes",
        type=["tex", "txt", "md"],
        key="vlm_text_upload",
    )
    uploaded_physics = None
    if image_analysis_mode == "config":
        st.sidebar.markdown("##### 🧬 Configuration Physics Overrides (optional)")
        st.sidebar.caption(
            "Optional JSON overrides for Config. A-F. These values are not used as visual evidence "
            "and are not consulted in Generic scientific-image analysis mode."
        )
        uploaded_physics = st.sidebar.file_uploader(
            "Upload model_physics_overrides.json",
            type=["json"],
            key="vlm_physics_override_upload",
        )

    # Load LaTeX / text context --------------------------------------------
    latex_context = ""
    if uploaded_text is not None:
        try:
            latex_context = uploaded_text.read().decode("utf-8", errors="replace")
            st.sidebar.success(f"✅ Loaded {len(latex_context)} chars of text/LaTeX.")
        except Exception as e:
            st.sidebar.error(f"Failed to read text file: {e}")

    # Load multi-image list with per-figure captions -----------------------
    image_inputs: List[Any] = []
    image_captions: List[str] = []
    if uploaded_images:
        for i, uploaded in enumerate(uploaded_images):
            try:
                uploaded.seek(0)
                with Image.open(uploaded) as opened_image:
                    # For animated formats, analyse the first frame; ordinary
                    # static images (including TIFF/BMP) are preserved as RGB.
                    try:
                        opened_image.seek(0)
                    except Exception:
                        pass
                    img = opened_image.convert("RGB")
                image_inputs.append(img)
                user_label = uploaded_figure_labels[i] if i < len(uploaded_figure_labels) else f"Figure {i+1}"
                image_captions.append(f"{user_label}: {uploaded.name}")
            except Exception as e:
                st.sidebar.error(f"Failed to load image {uploaded.name}: {e}")
        if image_inputs:
            st.sidebar.image(
                image_inputs,
                caption=image_captions,
                width="stretch",
            )

    # Load model-physics overrides JSON ------------------------------------
    if uploaded_physics is not None:
        try:
            overrides_raw = uploaded_physics.read().decode("utf-8", errors="replace")
            overrides = json.loads(overrides_raw)
            if isinstance(overrides, dict):
                st.session_state["model_physics_overrides"] = overrides
                st.sidebar.success(
                    f"✅ Loaded physics overrides for {len(overrides)} configuration(s)."
                )
            else:
                st.sidebar.error("Physics overrides JSON must be a dict at the top level.")
        except Exception as e:
            st.sidebar.error(f"Failed to parse physics overrides JSON: {e}")
    else:
        # Keep any previously loaded overrides; do not wipe them on rerun.
        st.session_state.setdefault("model_physics_overrides", {})

    example_queries = [q for pdef in LASER_RESEARCH_PROBLEMS.values() for q in pdef.example_queries[:1]]
    selected_example = st.sidebar.selectbox("Or select an example:", [""] + example_queries, key="example_query_select")

    query = st.sidebar.text_area(
        "Question or analysis instruction (optional when images are uploaded):",
        value=st.session_state.get('synced_query', ""),
        height=100, key="llm_query_input",
        placeholder="e.g., Describe the figure, extract its labels and values, and explain the visible relationships."
    )

    submitted = st.sidebar.button("🚀 Analyze & Expand Ontology", type="primary", key="llm_submit")
    if not submitted:
        return None
    if not query.strip():
        if image_inputs:
            query = (
                "Analyse the uploaded image(s) as standalone scientific/technical figures. "
                "Describe the visible content, transcribe legible labels and values, identify concepts, "
                "and report only relationships supported by visible visual cues. Do not assume Config A-F."
            )
            st.sidebar.info("No text question supplied; using a general image-analysis instruction.")
        else:
            st.sidebar.error("Enter a question or upload at least one image before analysing.")
            return None

    st.session_state['synced_query'] = query
    factory = LLMQueryAnalyzerFactory()

    # Route to the VLM if any multimodal context was provided; otherwise fall
    # back to the standard local/openai/fallback routing.
    # v6.3: Multi-image path uses `MultiImageVLMQueryAnalyzer` instead of the
    # single-image `VLMQueryAnalyzer`.  Single-image callers still work via
    # backwards-compatible kwargs.
    # v6.4: Ollama VLMs use `OllamaVLMQueryAnalyzer`; HF VLMs use
    # `MultiImageVLMQueryAnalyzer`.  Selection is driven by the
    # `selected_vlm_backend` session-state key set in the dropdown above.
    use_vlm = bool(image_inputs) or bool(latex_context.strip())
    if use_vlm:
        vlm_backend_sel = st.session_state.get('selected_vlm_backend', 'hf')
        vlm_tag_sel = st.session_state.get(
            'selected_vlm_model', "Qwen/Qwen2.5-VL-7B-Instruct"
        )
        # Find the human-readable label for the sidebar info box.
        vlm_display_label = vlm_tag_sel
        for _lbl, _entry in LOCAL_VLM_REGISTRY.items():
            if _entry.get("tag") == vlm_tag_sel:
                vlm_display_label = _lbl
                break
        n_imgs = len(image_inputs)
        if vlm_backend_sel == "ollama":
            st.sidebar.info(
                f"👁️ Using **Ollama VLM** for multimodal analysis:\n\n"
                f"{vlm_display_label}\n"
                f"Images attached: **{n_imgs}** (cap 6) · "
                f"Workflow: **{st.session_state.get('vlm_image_analysis_mode', 'generic')}**"
            )
            analyzer = OllamaVLMQueryAnalyzer(
                model_tag=vlm_tag_sel,
                max_images=6,
                num_ctx=int(st.session_state.get("vlm_num_ctx", 65536)),
                analysis_mode=st.session_state.get("vlm_image_analysis_mode", "generic"),
            )
        else:
            st.sidebar.info(
                f"👁️ Using **HF VLM** for multimodal analysis:\n\n"
                f"{vlm_display_label}\n"
                f"Figures attached: **{n_imgs}** (cap 6)"
            )
            analyzer = MultiImageVLMQueryAnalyzer(model_name=vlm_tag_sel, max_images=6)
    else:
        llm_backend_sel = st.session_state.get('selected_local_backend', 'fallback')
        llm_tag_sel = st.session_state.get('selected_local_model')
        if llm_backend_sel == "ollama" and llm_tag_sel:
            st.sidebar.info(f"🖥️ Using **Ollama LLM**: `{llm_tag_sel}`")
            analyzer = OllamaQueryAnalyzer(model_tag=llm_tag_sel)
        elif llm_backend_sel == "hf" and llm_tag_sel:
            st.sidebar.info(f"🖥️ Using **HF LLM**: `{llm_tag_sel}`")
            analyzer = factory.get_analyzer(
                mode="local", api_key=api_key, local_model=llm_tag_sel
            )
        else:
            # Honor the explicit top-of-sidebar "Analysis Engine" mode when
            # no LLM backend is set (e.g. mode='openai' or mode='fallback').
            analyzer = factory.get_analyzer(
                mode=mode, api_key=api_key, local_model=local_model
            )

    if isinstance(analyzer, OllamaQueryAnalyzer):
        pass  # Already announced above.
    elif isinstance(analyzer, OllamaVLMQueryAnalyzer):
        pass  # Already announced above.
    elif isinstance(analyzer, OpenAIQueryAnalyzer):
        st.sidebar.info("🤖 Using **OpenAI GPT-4o-mini**")
    elif isinstance(analyzer, LocalLLMQueryAnalyzer):
        st.sidebar.info("🖥️ Using **Local LLM (HF)**")
    elif isinstance(analyzer, MultiImageVLMQueryAnalyzer):
        pass  # Already announced above.
    elif isinstance(analyzer, VLMQueryAnalyzer):
        pass  # Already announced above.
    else:
        st.sidebar.info("📋 Using **Rule-based fallback**")

    with st.sidebar.spinner("Analyzing query (VLM/LLM)..."):
        # Pass multi-image list + captions + LaTeX context through when the
        # analyzer accepts them (MultiImageVLMQueryAnalyzer /
        # OllamaVLMQueryAnalyzer); plain text-only analyzers ignore the kwargs.
        try:
            if isinstance(analyzer, (MultiImageVLMQueryAnalyzer, OllamaVLMQueryAnalyzer)):
                analysis = analyzer.analyze_query(
                    query, ontology,
                    image_inputs=image_inputs,
                    image_captions=image_captions,
                    latex_text=latex_context,
                )
            else:
                # Backwards-compat: single-image path.
                single_img = image_inputs[0] if image_inputs else None
                analysis = analyzer.analyze_query(
                    query, ontology,
                    image_input=single_img,
                    latex_text=latex_context,
                )
        except TypeError:
            # Older analyzer signatures don't accept image_input/latex_text.
            analysis = analyzer.analyze_query(query, ontology)
    with st.sidebar.spinner("Expanding ontology..."):
        mutations = expander.apply_query_analysis(analysis, analyzer)

    if hasattr(analyzer, 'unload_model'):
        analyzer.unload_model()
    del analyzer
    gc.collect()

    # Persist the multimodal context for downstream Graph-RAG generation.
    st.session_state['last_query_image'] = (
        uploaded_images[0].name if uploaded_images else None
    )
    st.session_state['last_query_images'] = [u.name for u in uploaded_images] if uploaded_images else []
    # Store display-only, compressed previews for the MED image customization panel.
    # These are not used as VLM inputs; the original image_inputs were already analysed.
    st.session_state['last_query_image_previews'] = _med_pack_image_previews(
        image_inputs, image_captions
    ) if image_inputs else []
    st.session_state['last_query_latex'] = latex_context

    whitelist = set(analysis.explicitly_mentioned)
    whitelist.update(analysis.inferred_concepts)
    whitelist.update(expander.session_concepts_added)
    whitelist.update(expander.query_bridge_concepts.keys())
    st.session_state['last_query_analysis'] = analysis
    st.session_state['last_vlm_visual_observations'] = getattr(analysis, "visual_observations", []) or []
    st.session_state['last_vlm_visual_relationships'] = getattr(analysis, "visual_relationships", []) or []
    st.session_state['last_vlm_schematic_reading'] = getattr(analysis, "schematic_reading", []) or []
    # Preserve the detailed Pass 0 diagnostic payload generated by the analyzer.
    # Do not overwrite it here: the analyzer has already stored raw responses/errors.
    st.session_state['last_vlm_image_summaries'] = [
        {"figure": x.get("figure_label", ""), "figure_type": x.get("figure_type", ""),
         "summary": x.get("image_summary", ""), "reader_model": x.get("reader_model", "")}
        for x in (st.session_state['last_vlm_schematic_reading'] or []) if isinstance(x, dict)
    ]
    st.session_state['last_vlm_visual_concepts_merged'] = len({str(x.get("name", "")) for x in st.session_state['last_vlm_visual_observations'] if isinstance(x, dict) and x.get("name")})
    st.session_state['last_query_text'] = query
    st.session_state['last_query_whitelist'] = whitelist
    st.session_state['last_query_dynamic_concepts'] = expander.session_concepts_added
    st.session_state['last_query_bridge_concepts'] = expander.query_bridge_concepts

    # === v6.3.7: Bridge VLM config_descriptions → Configurations Physics tab
    # ----------------------------------------------------------------------------
    # The sidebar VLM (MultiImageVLMQueryAnalyzer / OllamaVLMQueryAnalyzer)
    # extracts per-configuration figure observations and stores them on the analysis
    # object's `config_descriptions` attribute.  We now mirror them into
    # `st.session_state["model_physics_overrides"]` under a `vlm_description`
    # key, so the Computational Models Physics tab (which reads overrides via
    # `get_config_physics()`) automatically reflects the VLM's findings even
    # before the user toggles the new "Include VLM-extracted observations"
    # checkbox.  This closes the "VLM output is a dead-end" gap end-to-end:
    #   Figures → Sidebar VLM → config_descriptions
    #         → model_physics_overrides["Config. A"]["vlm_description"]
    #         → Computational Models Physics tab + similarity matrices
    #         → LLM-Guided Q&A (Tab 11) prompt
    # We never overwrite numeric override fields the user uploaded via the
    # JSON uploader — we only add/refresh the `vlm_description` string.
    model_desc = getattr(analysis, "config_descriptions", {}) or {}
    if model_desc:
        current_overrides = st.session_state.get("model_physics_overrides", {}) or {}
        for model_name, desc in model_desc.items():
            if not model_name or not isinstance(desc, str):
                continue
            current_overrides.setdefault(model_name, {})
            current_overrides[model_name]["vlm_description"] = desc
        st.session_state["model_physics_overrides"] = current_overrides
        st.sidebar.success(
            f"✅ VLM configuration descriptions for {len(model_desc)} configuration(s) applied "
            "to Physics tab overrides!"
        )

    QuerySessionManager.record_query(query, analysis, mutations)

    st.sidebar.success(f"✅ Analysis complete (confidence: {analysis.confidence:.0%})")
    st.sidebar.caption(f"Primary problem: **{analysis.primary_problem.value}**")
    st.sidebar.caption(f"Explicit concepts: {len(analysis.explicitly_mentioned)} | Inferred: {len(analysis.inferred_concepts)}")
    if mutations["concepts_added"]:
        st.sidebar.warning(f"🆕 {len(mutations['concepts_added'])} new concept(s) added")
        for c in mutations["concepts_added"]:
            st.sidebar.markdown(f"  - `{c['name']}` ({c['type']})")
    if mutations["bridges_created"]:
        st.sidebar.info(f"🌉 {len(mutations['bridges_created'])} bridge concept(s) created")
        for b in mutations["bridges_created"]:
            st.sidebar.markdown(f"  - `{b['bridge']}` ← `{b['for']}`")

    # === v6.3.8 DIAGNOSTIC: VLM per-configuration description audit ==============
    # Tells the user *why* the Computational Models Physics tab still shows
    # "no VLM observations were found" even after a successful sidebar
    # analysis.  Two possible causes:
    #   (1) The VLM truncated/dropped the `config_descriptions` key from its
    #       JSON response (large prompts → later keys get cut off).
    #   (2) The VLM produced config_descriptions but they could not be parsed
    #       (e.g. wrong model name format, or empty strings).
    # This block distinguishes the two and surfaces which models (if any)
    # actually received descriptions.  Together with the v6.3.7 bridge
    # that auto-mirrors config_descriptions into model_physics_overrides
    # above, this closes the "VLM output is a dead-end" gap end-to-end.
    _model_desc_diag = getattr(analysis, "config_descriptions", {}) or {}
    if _model_desc_diag:
        st.sidebar.success(
            f"🖼️ VLM described {len(_model_desc_diag)} configuration(s): "
            f"{', '.join(get_config_display_name(k) for k in _model_desc_diag)}"
        )
        # Show a one-line preview of each model's description so the user
        # can verify the VLM's output is sensible before toggling the
        # Physics-tab VLM enrichment.
        for _m, _d in _model_desc_diag.items():
            if _d and isinstance(_d, str):
                _preview = _d.strip().replace("\n", " ")
                if len(_preview) > 90:
                    _preview = _preview[:87] + "..."
                st.sidebar.caption(
                    f"  • `{get_config_display_name(_m)}`: {display_config_text(_preview)}")
    else:
        st.sidebar.warning(
            "⚠️ VLM returned NO per-configuration descriptions "
            "(config_descriptions was empty or missing)."
        )
        st.sidebar.caption(
            "The Laser-Processing Configurations tab will keep using hardcoded "
            "values.  Likely cause: the VLM dropped the "
            "`config_descriptions` JSON key under prompt-length pressure, "
            "OR your figure captions don't include 'Config. A', 'Config. B' "
            "labels so the VLM couldn't tell which panel is which.  "
            "Try renaming uploads to `Config_A.png`, `Model_B.png`, … "
            "or add a LaTeX note like 'Figure 1 = Config. A (boundary layer, "
            "S/L=4:1)' to ground the VLM."
        )

    if analysis is not None and getattr(analysis, "category_weights", None):
        render_category_weight_gauge(
            analysis.category_weights, analysis.concentration, container=st.sidebar
        )

    return analysis


def render_mutation_controls(expander: DynamicOntologyExpander) -> None:
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🧬 Ontology Mutations")
    stats = expander.stats
    col1, col2 = st.sidebar.columns(2)
    col1.metric("Concepts +", stats["concepts_added"])
    col2.metric("Relations +", stats["relationships_added"])
    if stats["total_mutations"] > 0:
        with st.sidebar.expander("📋 Mutation Log", expanded=False):
            for i, mut in enumerate(expander.mutation_log[-10:], 1):
                if mut["type"] == "add_concept":
                    st.sidebar.markdown(f"{i}. ➕ `{mut['concept']}`")
                elif mut["type"] == "add_relationship":
                    st.sidebar.markdown(f"{i}. 🔗 `{mut['source']}` → `{mut['target']}`")
                elif mut["type"] == "create_bridge":
                    st.sidebar.markdown(f"{i}. 🌉 `{mut['bridge_name']}`")
        col_undo, col_reset = st.sidebar.columns(2)
        if col_undo.button("↩️ Undo Last", key="undo_mutation"):
            undone = expander.undo_last_mutation()
            if undone:
                st.sidebar.toast(f"Undone: {undone['type']}")
                st.rerun()
        if col_reset.button("🔄 Reset All", key="reset_mutations"):
            result = expander.reset_to_base()
            st.sidebar.toast(f"Reset: {result['concepts_removed']} concepts, {result['relationships_removed']} relations removed")
            st.rerun()


def render_query_history() -> None:
    session = QuerySessionManager.get_session()
    if not session["query_history"]:
        return
    st.sidebar.markdown("---")
    with st.sidebar.expander("📜 Query History", expanded=False):
        for i, entry in enumerate(reversed(session["analysis_history"][-10:]), 1):
            st.sidebar.markdown(f"**{i}.** {entry['query'][:60]}...")
            st.sidebar.caption(f"  Problem: {entry['primary_problem']} | Type: {entry['query_type']} | Concepts: {entry['concepts_found']}")


def render_analysis_details(analysis: QueryAnalysisResult) -> None:
    if analysis is not None and getattr(analysis, "category_weights", None):
        render_category_weight_gauge(analysis.category_weights, analysis.concentration)

    st.markdown("## 📊 Query Analysis Results")
    with st.expander("🧠 Reasoning Chain", expanded=True):
        for step in analysis.reasoning_chain:
            st.markdown(f"→ {step}")
    col1, col2, col3 = st.columns(3)
    col1.metric("Primary Problem", analysis.primary_problem.value.replace("_", " "))
    col2.metric("Query Type", analysis.query_type)
    col3.metric("Confidence", f"{analysis.confidence:.0%}")

    st.markdown("### Concept Priority Rankings")
    top = analysis.get_top_concepts(15)
    if top:
        df = pd.DataFrame([cp.to_dict() for cp in top])
        def highlight_row(row):
            if row.get("explicit", False):
                return ["background-color: #d4edda"] * len(row)
            elif row.get("inferred", False):
                return ["background-color: #fff3cd"] * len(row)
            return [""] * len(row)
        st.dataframe(df.style.apply(highlight_row, axis=1), width="stretch")


def render_llm_qa_tab(analysis_data: Dict, ontology: Any):
    st.subheader("🤖 LLM-Guided Graph Q&A")
    st.markdown("Ask a specific scientific question about laser-microstructure interaction in multicomponent alloys. The system will dynamically expand the ontology, extract a relevant subgraph, and generate a grounded answer using retrieved literature snippets.")

    if "qa_factory" not in st.session_state:
        st.session_state.qa_factory = LLMQueryAnalyzerFactory()
    if "qa_expander" not in st.session_state:
        st.session_state.qa_expander = DynamicOntologyExpander(ontology)
    if "qa_generator" not in st.session_state:
        st.session_state.qa_generator = GraphRAGAnswerGenerator(st.session_state.qa_factory.get_analyzer("auto"))

    factory = st.session_state.qa_factory
    expander = st.session_state.qa_expander
    generator = st.session_state.qa_generator

    col1, col2 = st.columns([3, 1])
    with col1:
        query = st.text_input("Enter your research question:", placeholder="e.g., How does a Gaussian beam profile affect melt pool depth and spatter risk?")
    with col2:
        mode = st.selectbox("Engine", ["auto", "openai", "local", "fallback"], index=0)

    if st.button("🔍 Analyze & Answer", type="primary"):
        if not query.strip():
            st.warning("Please enter a query.")
            return

        local_model = st.session_state.get('selected_local_model')
        analyzer = factory.get_analyzer(mode=mode, local_model=local_model)
        generator.analyzer = analyzer

        # v6.3.7: Snapshot the sidebar's VLM config_descriptions BEFORE
        # the Tab-11 analysis overwrites st.session_state['last_query_analysis']
        # at line ~12488 below.  Tab-11 runs a text-only analyzer, so its
        # QueryAnalysisResult won't carry config_descriptions — we'd lose the
        # VLM's figure observations (the "dead-end" bug) without this grab.
        sidebar_analysis = st.session_state.get('last_query_analysis')
        vlm_model_desc = getattr(sidebar_analysis, 'config_descriptions', {}) if sidebar_analysis else {}

        with st.spinner("🧠 Analyzing query and expanding ontology..."):
            analysis = analyzer.analyze_query(query, ontology)
            mutations = expander.apply_query_analysis(analysis, analyzer)

            whitelist = set(analysis.explicitly_mentioned)
            whitelist.update(analysis.inferred_concepts)
            whitelist.update(expander.session_concepts_added)
            whitelist.update(expander.query_bridge_concepts.keys())
            # Preserve the sidebar's VLM observations on the new analysis
            # object so downstream consumers (physics tab, etc.) still see
            # them after the Tab-11 text-only analysis has overwritten the
            # session-state pointer.
            if vlm_model_desc and not getattr(analysis, "config_descriptions", None):
                setattr(analysis, "config_descriptions", vlm_model_desc)
            st.session_state['last_query_analysis'] = analysis
            st.session_state['last_query_text'] = query
            st.session_state['last_query_whitelist'] = whitelist
            st.session_state['last_query_dynamic_concepts'] = expander.session_concepts_added
            st.session_state['last_query_bridge_concepts'] = expander.query_bridge_concepts

            if st.session_state.get('query_focused_build'):
                st.success(f"✅ Query analysis complete. Whitelist contains {len(whitelist)} concepts.")
                if st.button("🔧 Rebuild Graph for This Query", type="primary", key="rebuild_for_query_btn"):
                    st.session_state['force_rebuild'] = True
                    st.rerun()

        with st.spinner("🕸️ Extracting priority-guided subgraph..."):
            full_graph = analysis_data["nx_graph"]
            extractor = PriorityGuidedSubgraphExtractor(full_graph, ontology, expander)
            embed_model = analysis_data.get("embed_model")
            if embed_model is not None:
                st.session_state['embed_model'] = embed_model
            query_embedding = None
            if embed_model is not None:
                try:
                    with torch.no_grad():
                        query_embedding = embed_model.encode(query, convert_to_numpy=True)
                except Exception:
                    pass
            subgraph = extractor.extract(analysis, query_embedding)

        with st.spinner("📚 Retrieving evidence and generating answer..."):
            # v6.3.7: Pass the VLM's per-configuration figure observations into the
            # ground-response prompt so the text-only Tab-11 LLM can cite
            # specific stress / S/L / geometry values the sidebar VLM saw.
            answer = generator.generate_ground_response(
                query=query, analysis=analysis, subgraph=subgraph,
                concept_abstract_map=analysis_data["concept_abstract_map"],
                all_texts=analysis_data.get("all_texts", []),
                max_docs_per_concept=2,
                latex_context=st.session_state.get('last_query_latex', ''),
                config_descriptions=vlm_model_desc or None
            )

        if hasattr(analyzer, 'unload_model'):
            analyzer.unload_model()
        del analyzer
        gc.collect()

        st.markdown("### 💡 Generated Answer")
        st.markdown(display_config_text(answer))
        st.markdown("---")
        st.markdown("### 🕸️ Focused Subgraph Visualization")
        visualizer = QueryDrivenVisualizer(ontology)
        html = visualizer.render_pyvis(subgraph, analysis)
        st.components.v1.html(html, height=600, scrolling=True)
        with st.expander("🔧 Behind the Scenes: Ontology Mutations & Reasoning"):
            st.markdown("**Reasoning Chain:**")
            for step in analysis.reasoning_chain:
                st.markdown("- " + step)
            if mutations.get("concepts_added") or mutations.get("bridges_created"):
                st.markdown("**Dynamic Ontology Updates:**")
                for c in mutations.get("concepts_added", []):
                    st.markdown("➕ Added Concept: `" + c['name'] + "` (" + c['type'] + ")")
                for b in mutations.get("bridges_created", []):
                    st.markdown("🌉 Created Bridge: `" + b['bridge'] + "` for `" + b['for'] + "`")


# ============================================================================
# QUERY‑DRIVEN VISUALIZER
# ============================================================================
class QueryDrivenVisualizer:
    def __init__(self, ontology: Any):
        self.ontology = ontology
        self.type_colors = {
            "material": "#FF6B6B", "property": "#4ECDC4", "phenomenon": "#FFE66D",
            "method": "#95E1D3", "parameter": "#F38181", "process": "#AA96DA",
            "model": "#FCBAD3", "general": "#A8D8EA"
        }

    def render_pyvis(self, subgraph: nx.Graph, analysis: QueryAnalysisResult, height: str = "700px",
                     physics_enabled: bool = True,
                     gravity: float = -800.0,
                     central_gravity: float = 0.1,
                     spring_length: float = 120,
                     spring_strength: float = 0.02,
                     damping: float = 0.95) -> str:
        from pyvis.network import Network
        net = Network(height=height, width="100%", directed=True, notebook=False, cdn_resources="remote")
        if physics_enabled:
            net.barnes_hut(
                gravity=gravity,
                central_gravity=central_gravity,
                spring_length=spring_length,
                spring_strength=spring_strength,
                damping=damping,
                overlap=0.1
            )
        else:
            net.set_options('{"physics": {"enabled": false}, "interaction": {"hover": true, "dragNodes": true, "dragView": true, "zoomView": true}}')
        for node, attrs in subgraph.nodes(data=True):
            concept_type = attrs.get("concept_type", "general")
            priority = attrs.get("priority_score", 0.2)
            is_explicit = attrs.get("is_explicit", False)
            is_llm_added = attrs.get("is_llm_added", False)
            size = 15 + priority * 35
            color = self.type_colors.get(concept_type, "#A8D8EA")
            if is_explicit:
                border_width, border_color, shape = 4, "#FF0000", "dot"
            elif is_llm_added:
                border_width, border_color, shape = 3, "#00FF00", "diamond"
            else:
                border_width, border_color, shape = 1, "#666666", "dot"
            title = "<b>" + node + "</b><br>Type: " + concept_type + "<br>Priority: " + str(round(priority, 2))
            if is_llm_added:
                title += "<br>⚠️ LLM-inferred concept"
            defn = display_config_text(attrs.get("definition", ""))
            if defn:
                title += "<br><i>" + defn[:150] + "...</i>"
            net.add_node(node, label=display_config_text(node.replace("_", " ").title()), size=size, color=color,
                         border_width=border_width, border_color=border_color, shape=shape,
                         title=title, font={"size": 10 + priority * 6})
        for u, v, attrs in subgraph.edges(data=True):
            color = attrs.get("color", "#888888")
            width = attrs.get("width", 1.0)
            highlighted = any(len(p) >= 2 and ((p[0] == u and p[1] == v) or (p[1] == u and p[0] == v)) for p in analysis.highlight_paths)
            if highlighted:
                color, width = "#FF0000", max(width, 4.0)
            net.add_edge(u, v, color=color, width=width,
                         dashes=attrs.get("style") == "dashed" or attrs.get("inferred", False),
                         title=u + " → " + v + "<br>Type: " + attrs.get('edge_type','unknown'),
                         arrows="to")
        with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False, encoding='utf-8') as f:
            net.save_graph(f.name)
            return Path(f.name).read_text(encoding='utf-8')


# ============================================================================
# SIDEBAR RENDERING
# ============================================================================
def render_sidebar() -> None:
    with st.sidebar:
        st.header("⚙️ Configuration v6.1 + QDWA")
        st.subheader("🎨 Theme")
        st.session_state['theme'] = st.selectbox(
            "Color theme:",
            options=list(THEME_PRESETS.keys()),
            index=0,
        )
        theme = THEME_PRESETS[st.session_state['theme']]
        st.subheader("🔬 Laser-Microstructure Focus Areas")
        st.markdown(r"- **Laser Beam Geometry:** Gaussian, Flat-Top, Ring, Bessel profiles, irradiance distribution")
        st.markdown(r"- **Thermophysical Properties:** Gibbs free energy, thermal conductivity, absorptivity, interfacial energy")
        st.markdown(r"- **Melt Pool Dynamics:** Marangoni convection, phase transformation, heat/mass transfer")
        st.markdown(r"- **Defect Formation:** Spatter ejection, porosity evolution, residual stress, IMC growth")
        st.subheader("🧠 NLP Reasoning Options")
        st.session_state['use_ontology'] = st.checkbox(
            "Use ontology-based resolution", value=True,
            help="Maps synonyms like 'gaussian', 'melt pool', 'IMC' to canonical concepts",
        )
        st.session_state['use_embedding_resolution'] = st.checkbox(
            "Use embedding-based semantic equivalence", value=True,
            help="Detects semantic similarity >0.85 even for unseen variants",
        )
        st.session_state['use_relationship_extraction'] = st.checkbox(
            "Extract cause-effect relationships", value=True,
            help="Identifies causal links between microstructure-evolution parameters and output metrics",
        )
        st.session_state['use_inference'] = st.checkbox(
            "Enable reasoning-based edge inference", value=True,
            help="Infers method→property chains even when not co-occurring",
        )
        st.session_state['context_window'] = st.slider(
            "Context window (chars)", 20, 200, 50,
            help="Window size for context-based disambiguation",
        )
        st.subheader("📊 Visualization")
        st.session_state['viz_backend'] = st.selectbox(
            "Engine:",
            ["PyVis (Interactive)", "Plotly 2D", "Plotly 3D", "Text Summary"],
            index=0,
        )
        st.session_state['show_edge_weights'] = st.toggle(
            "Show edge weights", value=False,
            help="Display numerical weight labels on graph edges.",
        )
        st.session_state['edge_label_mode'] = st.selectbox(
            "Edge label mode:", ["hover", "threshold", "all"], index=0,
            help="hover=tooltip only, threshold=top 20% edges, all=all edges",
        )
        st.session_state['cmap_name'] = st.selectbox(
            "Colormap:",
            options=list(SUPPORTED_COLORMAPS.keys()),
            index=0,
        )
        st.subheader("⚡ Physics & Layout")
        st.session_state['physics_preset'] = st.selectbox(
            "Physics preset:",
            options=list(PHYSICS_PRESETS.keys()),
            index=0,
        )
        preset = PHYSICS_PRESETS[st.session_state['physics_preset']]
        st.session_state['physics_enabled'] = st.checkbox(
            "Enable physics", value=(preset["gravity"] != 0),
        )
        with st.expander("Advanced Physics Overrides"):
            st.session_state['adv_damping'] = st.slider(
                "Damping", 0.05, 0.95, preset["damping"], step=0.05,
            )
            st.session_state['adv_gravity'] = st.slider(
                "Repulsion", -8000, -500, preset["gravity"], step=100,
            )
            st.session_state['adv_spring_length'] = st.slider(
                "Spring length", 40, 300, preset["spring_length"], step=10,
            )
            st.session_state['adv_spring_strength'] = st.slider(
                "Spring strength", 0.01, 0.20,
                preset["spring_strength"], step=0.01,
            )
            st.session_state['adv_central_gravity'] = st.slider(
                "Central gravity", 0.0, 0.5,
                preset["central_gravity"], step=0.05,
            )
            st.session_state['adv_stabilization'] = st.slider(
                "Stabilization iter", 0, 5000,
                preset["stabilization"], step=250,
            )
        base_preset = PHYSICS_PRESETS[
            st.session_state['physics_preset']
        ].copy()
        if st.session_state.get('adv_damping') is not None:
            base_preset["damping"] = st.session_state['adv_damping']
            base_preset["gravity"] = st.session_state['adv_gravity']
            base_preset["spring_length"] = st.session_state['adv_spring_length']
            base_preset["spring_strength"] = st.session_state['adv_spring_strength']
            base_preset["central_gravity"] = st.session_state['adv_central_gravity']
            base_preset["stabilization"] = st.session_state['adv_stabilization']
        st.session_state['effective_physics'] = base_preset
        st.subheader("📏 Display Limits")
        col_all1, col_slider1 = st.columns([0.3, 0.7])
        with col_all1:
            all_graph = st.checkbox("All", value=True, key="all_graph_chk")
        with col_slider1:
            st.session_state['top_n_graph'] = st.slider(
                "Max nodes", 10, 500, 200, step=10,
                disabled=all_graph, key="top_n_graph_slider",
            )
        if all_graph:
            st.session_state['top_n_graph'] = 0
        col_all2, col_slider2 = st.columns([0.3, 0.7])
        with col_all2:
            all_sun = st.checkbox("All", value=True, key="all_sun_chk")
        with col_slider2:
            st.session_state['top_n_sunburst'] = st.slider(
                "Max children/category", 10, 100, 40, step=10,
                disabled=all_sun, key="top_n_sunburst_slider",
            )
        if all_sun:
            st.session_state['top_n_sunburst'] = 0
        col_all3, col_slider3 = st.columns([0.3, 0.7])
        with col_all3:
            all_radar = st.checkbox("All", value=True, key="all_radar_chk")
        with col_slider3:
            st.session_state['top_n_radar'] = st.slider(
                "Top K for radar", 5, 30, 15,
                disabled=all_radar, key="top_n_radar_slider",
            )
        if all_radar:
            st.session_state['top_n_radar'] = 0
        st.subheader("🔧 Graph Parameters")
        st.session_state['min_freq'] = st.slider(
            "Min concept frequency", 1, 20, 1,
        )
        st.session_state['min_words'] = st.slider(
            "Min words per concept", 2, 5, 2,
        )
        st.session_state['sim_threshold'] = st.slider(
            "Semantic threshold", 0.6, 0.95, 0.85, step=0.05,
        )
        st.session_state['cooc_weight'] = st.slider(
            "Co-occurrence weight", 0.5, 1.0, 0.7, step=0.1,
        )
        st.session_state['sem_weight'] = st.slider(
            "Semantic weight", 0.0, 0.5, 0.2, step=0.1,
        )
        st.session_state['inf_weight'] = st.slider(
            "Inference weight", 0.0, 0.3, 0.1, step=0.05,
        )

        st.subheader("🔍 Query-Focused Graph Mode")
        st.checkbox("Build graph only for current query concepts", key="query_focused_build")
        if st.session_state.get('query_focused_build', False):
            whitelist = st.session_state.get('last_query_whitelist', set())
            if whitelist:
                st.success(f"Will extract {len(whitelist)} focused concepts")
                if st.session_state.get('batch_mode', False):
                    st.info("📦 Batch mode compatible — frequency threshold auto‑lowered.")
                with st.expander("Preview whitelisted concepts"):
                    st.write(sorted(whitelist))
            else:
                st.info("Ask a question in the 🤖 LLM-Guided Q&A tab to generate a whitelist.")

        render_batch_processing_controls()

        st.subheader("📈 Statistics")
        st.session_state['bootstrap_samples'] = st.slider(
            "Bootstrap samples", 100, 2000, 500, step=100,
        )
        st.session_state['alpha_level'] = st.selectbox(
            "Significance alpha", [0.01, 0.05, 0.10], index=1,
        )

        st.markdown("---")
        st.subheader("🎨 Visualization Customization")
        st.session_state['enable_node_highlight'] = st.checkbox(
            "🔍 Enable Node Selection Highlight & Descriptions",
            value=False,
            help=(
                "When enabled, clicking a node highlights connected nodes "
                "with gold borders and overlays edge weights/relationship descriptions."
            ),
        )
        with st.expander("Node & Label Settings"):
            st.session_state['node_label_size'] = st.slider(
                "Node label font size", 8, 24, 12, step=1,
            )
            st.session_state['node_label_position'] = st.selectbox(
                "Node label position",
                ["center", "top", "bottom", "left", "right"],
                index=0,
            )
            st.session_state['node_font_face'] = st.selectbox(
                "Node font family",
                [
                    "Inter, Segoe UI, Roboto, sans-serif",
                    "Arial, Helvetica, sans-serif",
                    "Georgia, serif",
                    "Courier New, monospace",
                    "Times New Roman, serif",
                ],
                index=0,
            )
            st.slider(
                "Node legend font size", 8, 20, 13, step=1,
                key="node_legend_font_size",
            )
        st.session_state['use_abbreviated_labels'] = st.checkbox(
            "Use short labels (N1, N2...) for long names",
            value=False,
        )
        if st.session_state['use_abbreviated_labels']:
            st.session_state['max_label_length'] = st.slider(
                "Max label length before abbreviation",
                min_value=2, max_value=50, value=15, step=1,
            )
        else:
            st.session_state['max_label_length'] = 15
        st.session_state['show_definitions'] = st.checkbox(
            "📖 Show concept definitions in tooltips",
            value=True,
        )
        st.slider(
            "Tooltip font size", 10, 20, 13, step=1,
            key="tooltip_font_size",
        )
        with st.expander("Edge Label Settings"):
            st.session_state['edge_label_size'] = st.slider(
                "Edge label font size", 6, 18, 10, step=1,
            )
            st.session_state['edge_label_color'] = st.color_picker(
                "Edge label color", value="#000000",
            )
            st.session_state['edge_label_position'] = st.selectbox(
                "Edge label position",
                ["middle", "top", "bottom", "from", "to"],
                index=0,
            )
        edge_color_value = st.session_state.get('edge_label_color')
        if not edge_color_value or edge_color_value == '':
            edge_color_value = '#000000'
        st.session_state['edge_label_color'] = edge_color_value

        with st.expander("Edge Color Customization"):
            st.selectbox(
                "Edge color mode",
                ["theme", "uniform_grey", "custom"],
                index=0,
                key="edge_color_mode",
            )
            if st.session_state['edge_color_mode'] == "custom":
                st.color_picker(
                    "Custom edge color", value="#AAAAAA",
                    key="custom_edge_color",
                )
            else:
                st.session_state['custom_edge_color'] = "#AAAAAA"
            st.slider(
                "Edge lightness (0=original, 1=white)", 0.0, 1.0, 0.6, step=0.05,
                key="edge_lightness",
            )

        st.markdown("---")
        st.subheader("✏️ Graph Editing")
        with st.expander("Remove Nodes"):
            if (
                st.session_state.get('analysis_data')
                and st.session_state['analysis_data'].get('valid_concepts')
            ):
                nodes_to_remove = st.multiselect(
                    "Select nodes to remove:",
                    options=st.session_state['analysis_data']['valid_concepts'],
                    key="remove_nodes_select",
                )
                st.session_state['nodes_to_remove'] = nodes_to_remove
            else:
                st.info("Build graph first to edit nodes.")
                st.session_state['nodes_to_remove'] = []
        with st.expander("Merge Nodes"):
            if (
                st.session_state.get('analysis_data')
                and st.session_state['analysis_data'].get('valid_concepts')
            ):
                nodes_to_merge = st.multiselect(
                    "Select nodes to merge:",
                    options=st.session_state['analysis_data']['valid_concepts'],
                    key="merge_nodes_select",
                )
                merge_name = st.text_input(
                    "New merged concept name:", key="merge_name_input",
                )
                st.session_state['nodes_to_merge'] = nodes_to_merge
                st.session_state['merge_name'] = merge_name
            else:
                st.info("Build graph first to merge nodes.")
                st.session_state['nodes_to_merge'] = []
                st.session_state['merge_name'] = ""
        with st.expander("Add Edge"):
            if (
                st.session_state.get('analysis_data')
                and st.session_state['analysis_data'].get('valid_concepts')
            ):
                all_concepts = st.session_state['analysis_data']['valid_concepts']
                edge_u = st.selectbox(
                    "Source concept:", options=all_concepts, key="edge_u_select",
                )
                edge_v = st.selectbox(
                    "Target concept:", options=all_concepts, key="edge_v_select",
                )
                edge_weight = st.number_input(
                    "Edge weight:", min_value=0.1, max_value=10.0,
                    value=1.0, step=0.1, key="edge_weight_input",
                )
                st.session_state['new_edge'] = (
                    (edge_u, edge_v) if edge_u != edge_v else None
                )
                st.session_state['new_edge_weight'] = edge_weight
            else:
                st.info("Build graph first to add edges.")
                st.session_state['new_edge'] = None
                st.session_state['new_edge_weight'] = 1.0
        with st.expander("Filter by Degree/Frequency"):
            st.session_state['filter_min_degree'] = st.slider(
                "Min degree", 0, 20, 0, key="filter_degree_slider",
            )
            st.session_state['filter_min_freq'] = st.slider(
                "Min frequency", 0, 50, 0, key="filter_freq_slider",
            )
        if (
            st.session_state.get('analysis_data')
            and st.session_state['analysis_data'].get('valid_concepts')
        ):
            if st.button("Apply Graph Edits", key="apply_edits_btn"):
                st.session_state['apply_edits'] = True
        if (
            st.session_state.get('analysis_data')
            and st.session_state.get('edit_history')
        ):
            col_undo, col_redo = st.columns(2)
            with col_undo:
                if (
                    st.button("↩️ Undo", key="undo_btn")
                    and st.session_state['edit_history'].can_undo()
                ):
                    snapshot = st.session_state['edit_history'].undo()
                    if snapshot:
                        st.session_state['analysis_data']['nx_graph'] = snapshot['nx_graph']
                        st.session_state['analysis_data']['valid_concepts'] = snapshot['valid_concepts']
                        st.session_state['analysis_data']['concept_to_id'] = snapshot['concept_to_id']
                        st.session_state['analysis_data']['id_to_concept'] = snapshot['id_to_concept']
                        st.session_state['analysis_data']['concept_abstract_map'] = snapshot['concept_abstract_map']
                        st.success("Undo applied!")
                        try:
                            st.rerun()
                        except AttributeError:
                            st.experimental_rerun()
            with col_redo:
                if (
                    st.button("↪️ Redo", key="redo_btn")
                    and st.session_state['edit_history'].can_redo()
                ):
                    snapshot = st.session_state['edit_history'].redo()
                    if snapshot:
                        st.session_state['analysis_data']['nx_graph'] = snapshot['nx_graph']
                        st.session_state['analysis_data']['valid_concepts'] = snapshot['valid_concepts']
                        st.session_state['analysis_data']['concept_to_id'] = snapshot['concept_to_id']
                        st.session_state['analysis_data']['id_to_concept'] = snapshot['id_to_concept']
                        st.session_state['analysis_data']['concept_abstract_map'] = snapshot['concept_abstract_map']
                        st.success("Redo applied!")
                        try:
                            st.rerun()
                        except AttributeError:
                            st.experimental_rerun()

        st.markdown("---")
        st.subheader("☀️ Sunburst Chart Customization")
        st.session_state['sunburst_cmap'] = st.selectbox(
            "Colormap:",
            options=[
                "viridis", "plasma", "inferno", "magma", "cividis",
                "turbo", "rainbow", "hsv", "coolwarm", "RdBu", "Spectral",
                "tab10", "tab20", "Pastel1", "Set1", "Set2", "Set3",
                "YlOrRd", "PuBuGn", "GnBu", "YlGnBu",
            ],
            index=0,
            key="sunburst_cmap_select",
        )
        st.session_state['sunburst_font_family'] = st.selectbox(
            "Sunburst font family",
            [
                "Arial, sans-serif",
                "Inter, Segoe UI, Roboto, sans-serif",
                "Georgia, serif",
                "Courier New, monospace",
                "Times New Roman, serif",
            ],
            index=0,
            key="sunburst_font_family_select",
        )
        col_labels, col_values = st.columns(2)
        with col_labels:
            st.session_state['sunburst_show_labels'] = st.checkbox(
                "Show symbols", value=True,
                key="sunburst_show_labels_chk",
            )
        with col_values:
            st.session_state['sunburst_show_values'] = st.checkbox(
                "Show values", value=False,
                key="sunburst_show_values_chk",
            )
        st.session_state['sunburst_hover_info'] = st.selectbox(
            "Hover information:",
            options=["all", "minimal", "none"],
            index=0,
            key="sunburst_hover_select",
        )
        st.session_state['sunburst_branchvalues'] = st.selectbox(
            "Branch values mode:", ["total", "remainder"], index=0,
            key="sunburst_branch_mode",
        )
        col_w, col_h = st.columns(2)
        with col_w:
            st.session_state['sunburst_width'] = st.slider(
                "Chart width (px)", 600, 1400, 900, step=50,
                key="sunburst_width_slider",
            )
        with col_h:
            st.session_state['sunburst_height'] = st.slider(
                "Chart height (px)", 500, 1200, 700, step=50,
                key="sunburst_height_slider",
            )
        st.session_state['sunburst_label_size'] = st.slider(
            "Symbol font size", 8, 30, 20, step=1,
            key="sunburst_label_size_slider",
        )
        st.slider(
            "Sunburst legend font size", 8, 20, 12, step=1,
            key="sunburst_legend_font_size",
        )
        st.session_state['sunburst_show_legend'] = st.checkbox(
            "Show symbol legend", value=True,
            key="sunburst_show_legend_chk",
        )
        if (
            st.session_state.get('analysis_data')
            and st.session_state['analysis_data'].get('valid_concepts')
        ):
            all_cats = list(set(
                categorize_laser_concept(c) for c in st.session_state['analysis_data']['valid_concepts']
            ))
            st.session_state['sunburst_categories'] = st.multiselect(
                "Filter categories:", options=all_cats,
                default=all_cats, key="sunburst_cat_filter",
            )
        else:
            st.info("Build graph first to filter categories.")
            st.session_state['sunburst_categories'] = []

        st.markdown("---")
        with st.expander("⚡ Performance Monitor"):
            if st.button("Show Timing Report"):
                report = PerformanceMonitor.get_report()
                if report:
                    st.code(report, language="text")
                else:
                    st.info("No timing data yet. Run analysis first.")
            if st.button("Reset Timings"):
                PerformanceMonitor.reset()
                st.success("Timing data reset!")

        st.markdown("---")
        if st.button("🗑️ Clear Cache"):
            st.cache_resource.clear()
            st.cache_data.clear()
            gc.collect()
            st.success("Cache cleared!")
        gpu_info = "CUDA" if torch.cuda.is_available() else "CPU"
        st.caption(f"Device: {gpu_info}")

        st.markdown("---")
        st.subheader("🔍 LLM-Guided Query (Pre-Build Scope)")
        st.caption("Ask a question BEFORE building to narrow the concept scope")

        ontology = st.session_state.ontology
        expander = st.session_state.qa_expander

        full_graph = (
            st.session_state.analysis_data.get("nx_graph")
            if st.session_state.get("analysis_data")
            else nx.Graph()
        )

        render_llm_query_panel(ontology, expander, full_graph)
        render_mutation_controls(expander)
        render_query_history()


# ============================================================================
# MAIN
# ============================================================================

# ============================================================================
# v7.6 — MED FORMULA PANEL, IMAGE CUSTOMIZATION & EVIDENCE-WEIGHTED QDWA
# ----------------------------------------------------------------------------
# Separates concepts mined from text from concepts explicitly grounded in
# uploaded image pixels.  Users can edit both concept lists, edit the QDWA
# pillar dictionary, and add image-grounded causal links before plotting.
# ============================================================================

def _delta_normalize_concept(value: Any) -> str:
    text_value = re.sub(r"\s+", " ", str(value or "").strip())
    try:
        text_value = normalize_microstructure_concept(text_value)
    except Exception:
        pass
    return text_value.lower().strip(" .,:;|-")


def _delta_parse_lines(raw: str) -> List[str]:
    values = []
    for line in (raw or "").splitlines():
        item = line.strip().strip("-•* ")
        if not item or item.startswith("#"):
            continue
        # Accept comma-separated or one-concept-per-line lists.
        values.extend(x.strip() for x in re.split(r"[,;]", item) if x.strip())
    seen, out = set(), []
    for value in values:
        key = _delta_normalize_concept(value)
        if key and key not in seen:
            seen.add(key)
            out.append(value.strip())
    return out


def _delta_text_corpus(df: pd.DataFrame, text_cols: List[str], extra_text: str = "") -> str:
    chunks = []
    if isinstance(df, pd.DataFrame) and not df.empty:
        for col in text_cols or []:
            if col in df.columns:
                chunks.extend(df[col].dropna().astype(str).tolist())
    if extra_text:
        chunks.append(str(extra_text))
    return "\n".join(chunks)


def _delta_visual_observation_rows() -> List[Dict[str, Any]]:
    rows = st.session_state.get("last_vlm_visual_observations", []) or []
    cleaned = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        if not name:
            continue
        try:
            confidence = float(item.get("confidence", 0.5))
        except Exception:
            confidence = 0.5
        cleaned.append({
            "name": name,
            "display_name": str(item.get("display_name", name)),
            "figure": str(item.get("figure", "Figure not specified")),
            "panel_id": str(item.get("panel_id", "not_found")),
            "evidence": str(item.get("visual_evidence", "")),
            "verbatim_text": str(item.get("verbatim_text", "")),
            "visible_cue": str(item.get("visible_cue", "")),
            "value": str(item.get("value", "")),
            "unit": str(item.get("unit", "")),
            "value_kind": str(item.get("value_kind", "printed")),
            "category": str(item.get("category", "general")),
            "provenance": str(item.get("provenance", "VLM visual observation")),
            "confidence": float(np.clip(confidence, 0.0, 1.0)),
            "relation_to": str(item.get("relation_to", "")).strip(),
            "relation_type": str(item.get("relation_type", "")).strip(),
        })
    return cleaned


def _delta_parse_relationship_lines(raw: str) -> List[Dict[str, Any]]:
    """Format per line: source -> target | Figure 10 | evidence | confidence."""
    out = []
    for line in (raw or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "->" not in line:
            continue
        left, right = line.split("->", 1)
        parts = [p.strip() for p in right.split("|")]
        target = parts[0] if parts else ""
        figure = parts[1] if len(parts) > 1 and parts[1] else "User-added relationship"
        evidence = parts[2] if len(parts) > 2 else "User-entered relationship; verify against source figure."
        try:
            confidence = float(parts[3]) if len(parts) > 3 else 0.6
        except Exception:
            confidence = 0.6
        if left.strip() and target:
            out.append({"source": left.strip(), "target": target, "figure": figure,
                        "evidence": evidence, "confidence": float(np.clip(confidence, 0, 1))})
    return out


def _delta_custom_qdwa_weights(text: str, pillar_dict: Dict[str, List[str]], encoder: Any,
                               temperature: float = 0.20, keyword_boost: float = 0.30) -> Dict[str, float]:
    """Compare a text representation with user-editable pillar seed lists."""
    if not text.strip() or not pillar_dict:
        return {k: 0.0 for k in pillar_dict}
    q_emb = np.asarray(encoder.encode(text, normalize_embeddings=True), dtype=float).reshape(-1)
    scores = {}
    for pillar, terms in pillar_dict.items():
        terms = [str(x).strip() for x in terms if str(x).strip()]
        if not terms:
            scores[pillar] = -1.0
            continue
        term_emb = np.asarray(encoder.encode(terms, normalize_embeddings=True), dtype=float)
        centroid = term_emb.mean(axis=0)
        centroid /= (np.linalg.norm(centroid) + 1e-12)
        scores[pillar] = float(np.dot(q_emb, centroid))
    valid = [v for v in scores.values() if np.isfinite(v)]
    if not valid:
        return {k: 0.0 for k in pillar_dict}
    t = max(float(temperature), 0.03)
    shifted = {k: (v - max(valid)) / t for k, v in scores.items()}
    expv = {k: float(np.exp(np.clip(v, -60, 0))) for k, v in shifted.items()}
    total = sum(expv.values()) or 1.0
    weights = {k: v / total for k, v in expv.items()}
    text_norm = _delta_normalize_concept(text).replace("_", " ")
    beta = max(0.0, float(keyword_boost))
    boosted = {}
    for pillar, terms in pillar_dict.items():
        hits = sum(1 for term in terms if _delta_normalize_concept(term).replace("_", " ") in text_norm)
        boosted[pillar] = weights.get(pillar, 0.0) * (1.0 + beta * hits)
    z = sum(boosted.values()) or 1.0
    return {k: v / z for k, v in boosted.items()}


def _delta_category_for_concept(name: str, custom_dict: Dict[str, List[str]]) -> str:
    norm = _delta_normalize_concept(name).replace(" ", "_")
    for pillar, terms in custom_dict.items():
        normalized_terms = {_delta_normalize_concept(x).replace(" ", "_") for x in terms}
        if norm in normalized_terms or any(t and (t in norm or norm in t) for t in normalized_terms):
            return pillar
    try:
        cat = categorize_laser_concept(name)
        if cat and cat != "general":
            return cat
    except Exception:
        pass
    return "Unmapped / general"


def _delta_make_concept_cloud(items: List[Dict[str, Any]], title: str) -> None:
    if not items:
        st.info("No concepts to display in this group.")
        return
    # Prefer a real word cloud when the optional package is installed.
    try:
        from wordcloud import WordCloud
        from matplotlib.figure import Figure
        freq = {str(x["name"]): max(1.0, float(x.get("confidence", 0.5)) * 100.0) for x in items}
        palette = {str(x["name"]): ("#16A34A" if x.get("kind") == "enrichment" else "#2563EB") for x in items}
        wc = WordCloud(width=1400, height=650, background_color="white", collocations=False,
                       prefer_horizontal=0.9, max_words=100).generate_from_frequencies(freq)
        def _colour(word, *args, **kwargs):
            return palette.get(word, "#64748B")
        wc.recolor(color_func=_colour)
        fig = Figure(figsize=(14, 6), dpi=150)
        ax = fig.subplots()
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(title)
        st.pyplot(fig, clear_figure=True, use_container_width=True)
    except Exception:
        # Dependency-free fallback: labelled bubble cloud; size encodes confidence.
        names = [str(x["name"]) for x in items]
        conf = [float(x.get("confidence", 0.5)) for x in items]
        colors = ["#16A34A" if x.get("kind") == "enrichment" else "#2563EB" for x in items]
        xvals = [float((i * 37) % 17) for i in range(len(items))]
        yvals = [float((i * 19) % 11) for i in range(len(items))]
        fig = go.Figure(go.Scatter(x=xvals, y=yvals, mode="markers+text", text=names,
                                   textposition="middle center", marker={"size": [18 + 34*c for c in conf],
                                   "color": colors, "opacity": 0.78, "line": {"width": 1, "color": "white"}},
                                   hovertemplate="%{text}<extra></extra>"))
        fig.update_layout(title=title, height=430, showlegend=False, xaxis_visible=False,
                          yaxis_visible=False, margin=dict(l=10, r=10, t=55, b=10))
        st.plotly_chart(fig, use_container_width=True)


def _med_pack_image_previews(images: List[Any], captions: Optional[List[str]] = None,
                            max_side: int = 1500, quality: int = 84) -> List[Dict[str, Any]]:
    """Create compact display-only image previews for the MED tab."""
    previews: List[Dict[str, Any]] = []
    captions = list(captions or [])
    for i, image in enumerate(images or []):
        try:
            img = image.convert("RGB") if hasattr(image, "convert") else Image.open(image).convert("RGB")
            original_size = tuple(img.size)
            thumb = img.copy()
            thumb.thumbnail((int(max_side), int(max_side)), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            thumb.save(buffer, format="JPEG", quality=int(quality), optimize=True)
            previews.append({
                "index": i,
                "caption": captions[i] if i < len(captions) else f"Figure {i + 1}",
                "original_size": [int(original_size[0]), int(original_size[1])],
                "preview_size": [int(thumb.size[0]), int(thumb.size[1])],
                "format": "JPEG",
                "data_b64": base64.b64encode(buffer.getvalue()).decode("ascii"),
            })
        except Exception as exc:
            previews.append({"index": i, "caption": captions[i] if i < len(captions) else f"Figure {i + 1}",
                             "error": str(exc)})
    return previews


def _med_decode_preview(record: Dict[str, Any]) -> Optional[Any]:
    """Decode one display-only JPEG preview into a fresh PIL image."""
    try:
        raw = base64.b64decode(record.get("data_b64", ""), validate=True)
        with Image.open(io.BytesIO(raw)) as im:
            return im.convert("RGB").copy()
    except Exception:
        return None


def render_med_image_customization_panel() -> None:
    """Show uploaded figures with independent, display-only appearance controls."""
    previews = st.session_state.get("last_query_image_previews", []) or []
    st.markdown("#### 🖼️ Uploaded-image appearance and layout")
    composite = st.session_state.get("last_pass0_composite")
    if composite is not None:
        with st.expander("🧩 Pass 0 stitched composite canvas", expanded=True):
            st.caption(
                "This is the single labeled canvas supplied to the VLM for unified Pass 0 reading. "
                "Each red FIG label identifies a separate source image; scientific evidence remains attributed per figure."
            )
            st.image(composite, use_container_width=True)
            labels = st.session_state.get("last_pass0_composite_labels", []) or []
            if labels:
                st.caption("Source regions: " + " · ".join(labels))
    if not previews:
        st.info("No stored image previews are available. Upload figures and run image analysis to populate this panel.")
        return

    from PIL import ImageEnhance, ImageOps

    good = [p for p in previews if isinstance(p, dict) and p.get("data_b64")]
    if not good:
        st.warning("Image previews could not be decoded. Re-run the image analysis to regenerate them.")
        return

    with st.expander("🎛️ Image customization panel — display only; original VLM inputs are unchanged", expanded=False):
        top1, top2, top3 = st.columns(3)
        layout = top1.selectbox("Gallery layout", ["Two-column grid", "Three-column grid", "Single-column stack"],
                                index=0, key="med_image_layout")
        display_width = top2.slider("Image display width (pixels)", 260, 1200, 620, 20, key="med_image_display_width")
        show_original_dimensions = top3.checkbox("Show original dimensions", value=True, key="med_image_show_dimensions")
        labels = [f"{int(p.get('index', i)) + 1} · {p.get('caption', f'Figure {i+1}')}" for i, p in enumerate(good)]
        selected_labels = st.multiselect("Figures to display", labels, default=labels, key="med_image_selected_labels")
        selected = [(label, p) for label, p in zip(labels, good) if label in selected_labels]
        if not selected:
            st.info("Select at least one figure to display.")
            return

        transformed: List[Tuple[str, Any, Dict[str, Any]]] = []
        for label, record in selected:
            img = _med_decode_preview(record)
            if img is None:
                st.warning(f"Could not decode preview: {label}")
                continue
            idx = int(record.get("index", 0))
            with st.expander(f"Customize {label}", expanded=False):
                a, b, c = st.columns(3)
                rotation = a.selectbox("Rotation", [0, 90, 180, 270], index=0, key=f"med_img_rotation_{idx}")
                grayscale = b.checkbox("Grayscale", value=False, key=f"med_img_gray_{idx}")
                autocontrast = c.checkbox("Autocontrast", value=False, key=f"med_img_autocontrast_{idx}")
                d, e, f = st.columns(3)
                brightness = d.slider("Brightness", 0.50, 1.80, 1.00, 0.05, key=f"med_img_brightness_{idx}")
                contrast = e.slider("Contrast", 0.50, 2.50, 1.00, 0.05, key=f"med_img_contrast_{idx}")
                sharpness = f.slider("Sharpness", 0.00, 2.50, 1.00, 0.05, key=f"med_img_sharpness_{idx}")
                zoom = st.slider("Centre zoom", 1.0, 3.0, 1.0, 0.1, key=f"med_img_zoom_{idx}")

            if rotation:
                img = img.rotate(-int(rotation), expand=True)
            if grayscale:
                img = ImageOps.grayscale(img).convert("RGB")
            if autocontrast:
                img = ImageOps.autocontrast(img)
            img = ImageEnhance.Brightness(img).enhance(float(brightness))
            img = ImageEnhance.Contrast(img).enhance(float(contrast))
            img = ImageEnhance.Sharpness(img).enhance(float(sharpness))
            if zoom > 1.0:
                w, h = img.size
                cw, ch = max(1, int(w / zoom)), max(1, int(h / zoom))
                left, top = (w - cw) // 2, (h - ch) // 2
                img = img.crop((left, top, left + cw, top + ch))
            meta = {
                "rotation": int(rotation), "grayscale": bool(grayscale), "autocontrast": bool(autocontrast),
                "brightness": float(brightness), "contrast": float(contrast),
                "sharpness": float(sharpness), "zoom": float(zoom),
                "original_size": record.get("original_size", []),
            }
            transformed.append((label, img, meta))

        ncols = 1 if layout == "Single-column stack" else (3 if layout == "Three-column grid" else 2)
        for offset in range(0, len(transformed), ncols):
            row = transformed[offset:offset + ncols]
            cols = st.columns(ncols)
            for col, (label, img, meta) in zip(cols, row):
                with col:
                    st.image(img, width=int(display_width))
                    caption = label
                    if show_original_dimensions:
                        ow, oh = (meta.get("original_size") or [None, None])[:2]
                        caption += f" · original {ow} × {oh}px"
                    st.caption(caption)
        st.caption("Rotation, contrast, brightness, sharpness, grayscale and zoom affect only these previews. They do not modify the uploaded source images, VLM inputs, extracted evidence or ontology records.")


def render_med_customization_panel() -> Dict[str, Any]:
    """Collect MED styling, concept filtering and primary-chart preferences."""
    try:
        cmap_names = sorted(set(plt.colormaps()))
    except Exception:
        cmap_names = ["viridis", "plasma", "inferno", "magma", "cividis", "tab10", "coolwarm"]
    preferred = ["tab10", "viridis", "plasma", "inferno", "magma", "cividis", "coolwarm", "RdYlGn"]
    default_cmap = "tab10" if "tab10" in cmap_names else cmap_names[0]
    with st.expander("🎨 MED visualization customization", expanded=False):
        st.markdown("**Global appearance**")
        c1, c2, c3 = st.columns(3)
        cmap = c1.selectbox("Colormap", cmap_names, index=cmap_names.index(default_cmap), key="med_cmap_v75")
        font_size = c2.slider("Font size", 8, 24, 12, 1, key="med_font_size_v75")
        size_scale = c3.slider("Element size scale", 0.5, 3.0, 1.0, 0.1, key="med_size_scale_v75")
        st.markdown("**Concept filters**")
        f1, f2, f3 = st.columns([1, 2, 1])
        show_top_n = f1.checkbox("Show TOP N", value=False, key="med_top_n_toggle_v75")
        top_n = f1.slider("N concepts", 5, 100, 25, 1, disabled=not show_top_n, key="med_top_n_v75")
        show_mode = f2.radio("Concept class", ["All", "Enrichment only (B−A)", "Validated only (A∩B)", "Text-only only (A−B)"],
                             horizontal=False, key="med_show_mode_v75")
        manual_remove = f3.text_area("Exclude concepts (one per line)", value="", height=112,
                                     key="med_manual_remove_v75")
        st.markdown("**Primary concept visualization**")
        chart_type = st.selectbox("Chart type", [
            "Grouped bar (classification counts)", "Sunburst (hierarchical)",
            "Chord-style relationship matrix", "Treemap (confidence size)",
            "Parallel coordinates", "Force-directed graph", "Confidence bubble cloud",
        ], index=0, key="med_chart_type_v75")
        highlight_vlm = st.checkbox("Highlight VLM-added concepts", value=True, key="med_highlight_vlm_v75")
        st.markdown("**Evidence-weighted QDWA chart**")
        q1, q2 = st.columns(2)
        qdwa_chart_title = q1.text_input(
            "QDWA chart title", "Text-only vs evidence-weighted multimodal QDWA",
            key="med_qdwa_chart_title_v77")
        qdwa_chart_type = q2.selectbox(
            "QDWA chart type", ["Grouped bar (Text vs Multi)", "Diverging bar (Δ only)", "Both"],
            key="med_qdwa_chart_type_v77")
        q3, q4 = st.columns(2)
        qdwa_x_label = q3.text_input("QDWA X-axis label", "Pillar", key="med_qdwa_x_label_v77")
        qdwa_y_label = q4.text_input("QDWA Y-axis label", "Normalized pillar weight", key="med_qdwa_y_label_v77")
        q5, q6 = st.columns(2)
        qdwa_color_scheme = q5.selectbox(
            "QDWA color scheme", ["Default (Blue/Gray)", "Colorblind-friendly", "High contrast", "Custom"],
            key="med_qdwa_color_scheme_v77")
        qdwa_backend = q6.radio(
            "QDWA rendering backend", ["Plotly (interactive)", "Matplotlib (static)"],
            horizontal=False, key="med_qdwa_backend_v77")
        q7, q8, q9 = st.columns(3)
        qdwa_title_font = q7.slider("QDWA title size", 12, 32, 16, key="med_qdwa_title_font_v77")
        qdwa_axis_font = q8.slider("QDWA axis size", 8, 20, 12, key="med_qdwa_axis_font_v77")
        qdwa_tick_angle = q9.slider("QDWA tick angle", 0, 90, 45, 5, key="med_qdwa_tick_angle_v77")
        q10, q11 = st.columns(2)
        qdwa_show_grid = q10.checkbox("QDWA grid lines", value=True, key="med_qdwa_grid_v77")
        qdwa_show_values = q11.checkbox("Show values on QDWA bars", value=False, key="med_qdwa_values_v77")
        qdwa_sort_order = st.selectbox(
            "QDWA pillar order", ["Default", "Sort by Δ (descending)", "Sort by weight (descending)"],
            key="med_qdwa_sort_v77")
        qdwa_custom_text = st.text_input("Custom text-only color (hex)", "#64748B", key="med_qdwa_custom_text_v77")
        qdwa_custom_multi = st.text_input("Custom multimodal color (hex)", "#0EA5E9", key="med_qdwa_custom_multi_v77")
    return {
        "cmap": cmap, "font_size": int(font_size), "size_scale": float(size_scale),
        "qdwa_chart_title": qdwa_chart_title, "qdwa_chart_type": qdwa_chart_type,
        "qdwa_x_label": qdwa_x_label, "qdwa_y_label": qdwa_y_label,
        "qdwa_color_scheme": qdwa_color_scheme, "qdwa_backend": qdwa_backend,
        "qdwa_title_font": int(qdwa_title_font), "qdwa_axis_font": int(qdwa_axis_font),
        "qdwa_tick_angle": int(qdwa_tick_angle), "qdwa_show_grid": bool(qdwa_show_grid),
        "qdwa_show_values": bool(qdwa_show_values), "qdwa_sort_order": qdwa_sort_order,
        "qdwa_custom_text": qdwa_custom_text, "qdwa_custom_multi": qdwa_custom_multi,
        "show_top_n": bool(show_top_n), "top_n": int(top_n), "show_mode": show_mode,
        "manual_remove": [x.strip().lower() for x in manual_remove.splitlines() if x.strip()],
        "chart_type": chart_type, "highlight_vlm": bool(highlight_vlm),
    }


def apply_med_filtering(concepts: List[Dict[str, Any]], prefs: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Apply visualization-only filters; the underlying audit and QDWA inputs remain intact."""
    removed = {_delta_normalize_concept(x) for x in prefs.get("manual_remove", [])}
    filtered = [dict(c) for c in concepts if _delta_normalize_concept(c.get("name", "")) not in removed]
    mode = prefs.get("show_mode", "All")
    wanted = {
        "Enrichment only (B−A)": "Image enrichment delta",
        "Validated only (A∩B)": "Validated by text + image",
        "Text-only only (A−B)": "Text only",
    }.get(mode)
    if wanted:
        filtered = [c for c in filtered if c.get("classification") == wanted]
    if prefs.get("show_top_n"):
        filtered.sort(key=lambda c: float(c.get("confidence", 0.0) or 0.0), reverse=True)
        filtered = filtered[:int(prefs.get("top_n", 25))]
    return filtered


def _med_plotly_colorscale(cmap_name: str, n: int = 11) -> List[List[Any]]:
    try:
        cmap = plt.get_cmap(cmap_name)
    except Exception:
        cmap = plt.get_cmap("viridis")
    scale = []
    for i in range(max(2, n)):
        p = i / (max(2, n) - 1)
        r, g, b, _ = cmap(p)
        scale.append([p, f"#{int(r*255):02X}{int(g*255):02X}{int(b*255):02X}"])
    return scale


def _med_class_palette(prefs: Dict[str, Any]) -> Dict[str, str]:
    if not prefs.get("highlight_vlm", True):
        return {"Text only": "#64748B", "Validated by text + image": "#64748B", "Image enrichment delta": "#64748B"}
    try:
        cmap = plt.get_cmap(prefs.get("cmap", "tab10"))
    except Exception:
        cmap = plt.get_cmap("tab10")
    positions = {"Text only": 0.18, "Validated by text + image": 0.52, "Image enrichment delta": 0.84}
    palette = {}
    for name, pos in positions.items():
        r, g, b, _ = cmap(pos)
        palette[name] = f"#{int(r*255):02X}{int(g*255):02X}{int(b*255):02X}"
    return palette


def _med_render_concept_chart(concepts: List[Dict[str, Any]], relationships: List[Dict[str, Any]],
                              prefs: Dict[str, Any], nx_graph: Optional[Any] = None) -> None:
    """Render the user-selected primary MED chart from the filtered concept set."""
    if not concepts:
        st.info("No concepts remain after the current MED visualization filters.")
        return
    font = int(prefs.get("font_size", 12))
    scale = float(prefs.get("size_scale", 1.0))
    colorscale = _med_plotly_colorscale(prefs.get("cmap", "viridis"))
    palette = _med_class_palette(prefs)
    class_order = ["Text only", "Validated by text + image", "Image enrichment delta"]
    chart_type = prefs.get("chart_type", "Grouped bar (classification counts)")

    if chart_type == "Grouped bar (classification counts)":
        counts = {k: sum(1 for c in concepts if c.get("classification") == k) for k in class_order}
        fig = go.Figure()
        for cls in class_order:
            fig.add_trace(go.Bar(name=cls, x=[cls], y=[counts[cls]], marker_color=palette[cls],
                                 text=[counts[cls]], textposition="outside"))
        fig.update_layout(barmode="group", height=int(430 * scale), title="Concept counts by provenance class",
                          yaxis_title="Number of concepts", font=dict(size=font),
                          margin=dict(l=20, r=20, t=55, b=35))
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Sunburst (hierarchical)":
        ids, labels, parents, values, colors = ["root"], ["All concepts"], [""], [0.0], ["#FFFFFF"]
        for cls in class_order:
            group = [c for c in concepts if c.get("classification") == cls]
            if not group:
                continue
            cid = "class::" + cls
            group_value = sum(max(0.05, float(c.get("confidence", 0.5) or 0.5)) for c in group)
            ids.append(cid); labels.append(cls); parents.append("root"); values.append(group_value); colors.append(palette[cls])
            for i, concept in enumerate(group):
                ids.append(f"{cid}::{i}"); labels.append(str(concept.get("name", "")))
                parents.append(cid); values.append(max(0.05, float(concept.get("confidence", 0.5) or 0.5)))
                colors.append(palette[cls])
        values[0] = sum(values[1:])
        fig = go.Figure(go.Sunburst(ids=ids, labels=labels, parents=parents, values=values,
                                    branchvalues="total", marker=dict(colors=colors, line=dict(width=0.5)),
                                    insidetextfont=dict(size=font)))
        fig.update_layout(height=int(680 * scale), title="Hierarchical concept provenance: class → concepts",
                          margin=dict(t=55, l=5, r=5, b=5), font=dict(size=font))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("The centre represents all concepts; the next ring separates provenance classes; outer segments show individual concepts.")

    elif chart_type == "Chord-style relationship matrix":
        selected_names = {_delta_normalize_concept(c.get("name", "")): str(c.get("name", "")) for c in concepts}
        rels = []
        degree = Counter()
        for rel in relationships:
            a = selected_names.get(_delta_normalize_concept(rel.get("source", "")))
            b = selected_names.get(_delta_normalize_concept(rel.get("target", "")))
            if a and b and a != b:
                rels.append((a, b, float(np.clip(rel.get("confidence", 0.5), 0.0, 1.0))))
                degree[a] += 1; degree[b] += 1
        names = sorted(degree, key=lambda x: (-degree[x], x))[:35]
        if not names:
            st.info("No relationships connect the currently filtered concepts. Add or extract visible links to populate this view.")
            return
        idx = {name: i for i, name in enumerate(names)}
        matrix = np.zeros((len(names), len(names)), dtype=float)
        for a, b, weight in rels:
            if a in idx and b in idx:
                matrix[idx[a], idx[b]] = max(matrix[idx[a], idx[b]], weight)
                matrix[idx[b], idx[a]] = max(matrix[idx[b], idx[a]], weight)
        fig = go.Figure(go.Heatmap(z=matrix, x=names, y=names, colorscale=colorscale,
                                   zmin=0.0, zmax=1.0, text=np.round(matrix, 2),
                                   hovertemplate="From: %{y}<br>To: %{x}<br>Evidence weight: %{z:.2f}<extra></extra>"))
        fig.update_layout(height=int(650 * scale), title="Chord-style concept relationship matrix (adjacency proxy)",
                          xaxis_tickangle=45, font=dict(size=font))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("This is an adjacency-matrix proxy for a chord view; cell values are relationship confidence, not causal effect sizes.")

    elif chart_type == "Treemap (confidence size)":
        ids, labels, parents, values, colors = ["root"], ["All concepts"], [""], [0.0], [0.0]
        class_code = {"Text only": 0.15, "Validated by text + image": 0.50, "Image enrichment delta": 0.85}
        for cls in class_order:
            group = [c for c in concepts if c.get("classification") == cls]
            if not group:
                continue
            cid = "class::" + cls
            group_value = sum(max(0.05, float(c.get("confidence", 0.5) or 0.5)) for c in group)
            ids.append(cid); labels.append(cls); parents.append("root"); values.append(group_value); colors.append(class_code[cls])
            for i, concept in enumerate(group):
                ids.append(f"{cid}::{i}"); labels.append(str(concept.get("name", "")))
                parents.append(cid); values.append(max(0.05, float(concept.get("confidence", 0.5) or 0.5)))
                colors.append(class_code[cls])
        values[0] = sum(values[1:])
        fig = go.Figure(go.Treemap(ids=ids, labels=labels, parents=parents, values=values,
                                   branchvalues="total", marker=dict(colors=colors, colorscale=colorscale,
                                   cmin=0, cmax=1, line=dict(width=0.5)),
                                   textfont=dict(size=font),
                                   hovertemplate="%{label}<br>Confidence-weighted size: %{value:.3f}<extra></extra>"))
        fig.update_layout(height=int(620 * scale), title="Treemap: area = confidence, colour = provenance class",
                          margin=dict(t=55, l=5, r=5, b=5), font=dict(size=font))
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Parallel coordinates":
        if len(concepts) < 2:
            st.info("At least two concepts are required for parallel coordinates.")
            return
        cls_map = {"Text only": 0, "Validated by text + image": 1, "Image enrichment delta": 2}
        values_class = [cls_map.get(c.get("classification", "Text only"), 0) for c in concepts]
        dimensions = [
            dict(label="Confidence", values=[float(c.get("confidence", 0.5) or 0.5) for c in concepts], range=[0, 1]),
            dict(label="Provenance class", values=values_class, tickvals=[0, 1, 2],
                 ticktext=["Text only", "Validated", "Image enrichment"], range=[0, 2]),
            dict(label="Name length", values=[len(str(c.get("name", ""))) for c in concepts]),
            dict(label="Evidence length", values=[len(str(c.get("evidence", ""))) for c in concepts]),
        ]
        fig = go.Figure(go.Parcoords(line=dict(color=values_class, colorscale=colorscale, cmin=0, cmax=2,
                                              showscale=True, colorbar=dict(title="Class")),
                                    dimensions=dimensions, labelangle=35,
                                    labelfont=dict(size=font), tickfont=dict(size=max(7, font - 2))))
        fig.update_layout(height=int(550 * scale), title="Parallel coordinates: evidence and provenance dimensions")
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Force-directed graph":
        graph = nx.Graph()
        class_lookup = {}
        for c in concepts:
            name = str(c.get("name", ""))
            graph.add_node(name, classification=c.get("classification", "Text only"), confidence=float(c.get("confidence", 0.5) or 0.5))
            class_lookup[name] = c.get("classification", "Text only")
        selected_names = {_delta_normalize_concept(n): n for n in graph.nodes}
        for rel in relationships:
            a = selected_names.get(_delta_normalize_concept(rel.get("source", "")))
            b = selected_names.get(_delta_normalize_concept(rel.get("target", "")))
            if a and b and a != b:
                graph.add_edge(a, b, confidence=float(np.clip(rel.get("confidence", 0.5), 0, 1)), evidence=rel.get("evidence", ""))
        if graph.number_of_edges() == 0 and isinstance(nx_graph, (nx.Graph, nx.DiGraph)):
            for u, v in nx_graph.edges():
                a = selected_names.get(_delta_normalize_concept(u)); b = selected_names.get(_delta_normalize_concept(v))
                if a and b and a != b:
                    graph.add_edge(a, b, confidence=0.5)
        if graph.number_of_edges() == 0:
            st.info("No relationships connect the filtered concepts; use the relationship editor or inspect extracted links.")
            return
        pos = nx.spring_layout(graph, seed=42, k=1.0 / max(1, math.sqrt(graph.number_of_nodes())))
        fig = go.Figure()
        ex, ey = [], []
        for u, v, data in graph.edges(data=True):
            ex.extend([pos[u][0], pos[v][0], None]); ey.extend([pos[u][1], pos[v][1], None])
        fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#94A3B8", width=1.5),
                                 hoverinfo="none", showlegend=False))
        for cls in class_order:
            nodes = [n for n, d in graph.nodes(data=True) if d.get("classification") == cls]
            if not nodes:
                continue
            sizes = [15 + 24 * graph.nodes[n].get("confidence", 0.5) for n in nodes]
            fig.add_trace(go.Scatter(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes],
                                     mode="markers+text", text=nodes, textposition="top center",
                                     marker=dict(size=[x * scale for x in sizes], color=palette[cls],
                                                 line=dict(width=1, color="white")),
                                     textfont=dict(size=max(7, font - 1)), name=cls,
                                     hovertemplate="%{text}<extra></extra>"))
        fig.update_layout(height=int(680 * scale), title="Force-directed concept relationship graph",
                          showlegend=True, xaxis_visible=False, yaxis_visible=False,
                          margin=dict(l=10, r=10, t=55, b=10))
        st.plotly_chart(fig, use_container_width=True)

    else:  # Confidence bubble cloud
        names = [str(c.get("name", "")) for c in concepts]
        conf = [float(c.get("confidence", 0.5) or 0.5) for c in concepts]
        cls = [c.get("classification", "Text only") for c in concepts]
        x = [math.cos(i * 2.399963) * (0.25 + 0.12 * math.sqrt(i + 1)) for i in range(len(names))]
        y = [math.sin(i * 2.399963) * (0.25 + 0.12 * math.sqrt(i + 1)) for i in range(len(names))]
        fig = go.Figure(go.Scatter(x=x, y=y, mode="markers+text", text=names, textposition="middle center",
                                   textfont=dict(size=max(7, font - 1)),
                                   marker=dict(size=[(18 + 34 * v) * scale for v in conf],
                                               color=[palette.get(k, "#64748B") for k in cls],
                                               opacity=0.78, line=dict(width=1, color="white")),
                                   customdata=np.column_stack([conf, cls]),
                                   hovertemplate="%{text}<br>Confidence: %{customdata[0]:.2f}<br>Class: %{customdata[1]}<extra></extra>"))
        fig.update_layout(height=int(600 * scale), title="Confidence bubble cloud (bubble size = confidence)",
                          showlegend=False, xaxis_visible=False, yaxis_visible=False,
                          margin=dict(l=10, r=10, t=55, b=10))
        st.plotly_chart(fig, use_container_width=True)


def _med_encode_texts(encoder: Any, texts: List[str]) -> np.ndarray:
    """Encode a list of strings with robust handling of encoder implementations."""
    if not texts:
        return np.zeros((0, 0), dtype=float)
    try:
        encoded = encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    except TypeError:
        try:
            encoded = encoder.encode(texts, normalize_embeddings=True)
        except TypeError:
            encoded = encoder.encode(texts)
    arr = np.asarray(encoded, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def evidence_weighted_qdwa(text_concepts: List[str], visual_concepts: List[Dict[str, Any]],
                           pillar_encoder: Any, pillar_names: List[str],
                           pillar_dict: Dict[str, List[str]], temperature: float = 0.20,
                           keyword_boost: float = 0.30) -> Dict[str, float]:
    """Compute confidence-weighted multimodal pillar weights using cosine similarity + softmax."""
    names_text = [str(x).strip() for x in text_concepts if str(x).strip()]
    vis_items = [x for x in visual_concepts if str(x.get("name", "")).strip()]
    vis_names = [str(x["name"]).strip() for x in vis_items]
    vis_conf = np.asarray([float(np.clip(x.get("confidence", 0.5), 0.0, 1.0)) for x in vis_items], dtype=float)
    if vis_conf.size:
        vis_conf = np.maximum(vis_conf, 1e-6)
    text_emb = _med_encode_texts(pillar_encoder, names_text)
    visual_emb = _med_encode_texts(pillar_encoder, vis_names)

    pillar_centroids: Dict[str, np.ndarray] = {}
    for pillar in pillar_names:
        terms = [str(x).strip() for x in pillar_dict.get(pillar, []) if str(x).strip()]
        if not terms:
            continue
        term_emb = _med_encode_texts(pillar_encoder, terms)
        if term_emb.size:
            centroid = term_emb.mean(axis=0)
            centroid /= (np.linalg.norm(centroid) + 1e-12)
            pillar_centroids[pillar] = centroid

    total_visual_evidence = float(vis_conf.sum()) if vis_conf.size else 0.0
    denom = len(names_text) + total_visual_evidence
    alpha = len(names_text) / denom if denom > 0 else 0.0
    beta = total_visual_evidence / denom if denom > 0 else 0.0
    corpus = " ".join(names_text + vis_names).lower().replace("_", " ")
    logits: Dict[str, float] = {}
    for pillar in pillar_names:
        centroid = pillar_centroids.get(pillar)
        if centroid is None:
            logits[pillar] = -1.0
            continue
        t_sim = float(np.mean(text_emb @ centroid)) if text_emb.size else 0.0
        if visual_emb.size and vis_conf.sum() > 0:
            v_sims = visual_emb @ centroid
            v_sim = float(np.average(v_sims, weights=vis_conf))
        else:
            v_sim = 0.0
        combined = alpha * t_sim + beta * v_sim
        terms = [str(x).strip().lower().replace("_", " ") for x in pillar_dict.get(pillar, []) if str(x).strip()]
        hits = sum(1 for term in set(terms) if term and term in corpus)
        keyword_score = min(1.0, hits / max(1, min(len(set(terms)), 8)))
        logits[pillar] = combined + max(0.0, float(keyword_boost)) * keyword_score

    if not logits:
        return {}
    temp = max(0.03, float(temperature))
    finite = [x for x in logits.values() if np.isfinite(x)]
    if not finite:
        return {k: 0.0 for k in pillar_names}
    max_logit = max(finite)
    exp_logits = {k: float(np.exp(np.clip((v - max_logit) / temp, -60, 0))) for k, v in logits.items()}
    normalizer = sum(exp_logits.values()) or 1.0
    return {k: exp_logits.get(k, 0.0) / normalizer for k in pillar_names}


def _med_formula_panel() -> None:
    """Adjoining formula panel for MED set logic, QDWA weighting and graph theory."""
    st.markdown("**MED set definitions**")
    st.latex(r"A=\{\text{text-derived concepts}\},\quad B=\{\text{image-grounded concepts}\}")
    st.latex(r"A\setminus B:\ \text{text-only};\quad A\cap B:\ \text{validated};\quad B\setminus A:\ \text{image enrichment}")
    st.markdown("**Evidence-weighted QDWA**")
    st.latex(r"s_i^{\mathrm{text}}=\frac{1}{N_t}\sum_{c\in C_t}\cos(\mathbf e_c,\mathbf p_i)")
    st.latex(r"s_i^{\mathrm{image}}=\frac{\sum_j q_j\cos(\mathbf e_j,\mathbf p_i)}{\sum_j q_j},\quad q_j\in[0,1]")
    st.latex(r"\alpha=\frac{N_t}{N_t+\sum_jq_j},\quad\beta=1-\alpha")
    st.latex(r"z_i=\alpha s_i^{\mathrm{text}}+\beta s_i^{\mathrm{image}}+\lambda k_i")
    st.latex(r"w_i=\frac{\exp(z_i/T)}{\sum_r\exp(z_r/T)},\quad\Delta_i=w_i^{\mathrm{multi}}-w_i^{\mathrm{text}}")
    st.latex(r"\sum_iw_i=1,\qquad\sum_i\Delta_i=0")
    st.caption("A negative Δ is a relative redistribution of normalized weight, not a penalty or evidence that the image harms a pillar.")
    with st.expander("Graph message-passing formulation (theoretical extension)", expanded=False):
        st.latex(r"\mathbf h_i^{(k+1)}=\sigma\!\left(\mathbf W^{(k)}\,\mathrm{AGG}_{j\in\mathcal N(i)}(a_{ij}\mathbf h_j^{(k)})+\mathbf U^{(k)}\mathbf h_i^{(k)}\right)")
        st.latex(r"a_{ij}=\text{edge confidence},\qquad \mathbf h_i^{(0)}=\mathbf x_i+\gamma\mathbf e_i^{\mathrm{visual}}")
        st.warning("No GNN is trained or used to change QDWA priorities in this release. Training on pseudo-labels generated from the same MED classes would be circular; a defensible learned correction needs independently human-labelled validation data.")


def render_multimodal_enrichment_delta(df_filtered: pd.DataFrame, selected_text_cols: List[str],
                                       nx_graph: nx.Graph, qdwa_allocator: Any) -> None:
    st.header("🧩 Multimodal Enrichment Delta: Text-only vs Text + Image")
    st.caption("Compare text-derived concepts with pixel-grounded concepts. Negative pillar deltas are allowed and expected under softmax normalization: they describe relative reallocation, not a penalty.")

    stored_schematic = st.session_state.get("last_vlm_schematic_reading", []) or []
    stored_visual = st.session_state.get("last_vlm_visual_observations", []) or []
    stored_images = st.session_state.get("last_query_images", []) or []
    if stored_images and not stored_schematic and not stored_visual:
        st.error("Uploaded images are recorded, but no pixel-grounded observations were produced. Check the Pass 0 diagnostics and rerun image analysis.")
        return

    render_med_image_customization_panel()

    text_context = str(st.session_state.get("last_query_latex", "") or "")
    raw_text = _delta_text_corpus(df_filtered, selected_text_cols, text_context)
    try:
        auto_text = [str(x).replace("_", " ") for x in extract_laser_concepts_from_text(raw_text)]
    except Exception:
        auto_text = []
    text_seed_signature = hashlib.sha256(raw_text.encode("utf-8", errors="ignore")).hexdigest()[:16]
    if st.session_state.get("delta_text_seed_signature") != text_seed_signature:
        st.session_state.delta_text_concepts_editor = "\n".join(sorted(set(auto_text), key=str.lower))
        st.session_state.delta_text_seed_signature = text_seed_signature
    elif "delta_text_concepts_editor" not in st.session_state:
        st.session_state.delta_text_concepts_editor = "\n".join(sorted(set(auto_text), key=str.lower))

    confidence_cutoff = st.slider("Minimum VLM confidence for automatically included visual concepts",
                                  0.0, 1.0, 0.35, 0.05, key="delta_visual_confidence_cutoff_v75")
    visual_rows = [x for x in _delta_visual_observation_rows() if x["confidence"] >= confidence_cutoff]
    auto_visual = [x["name"] for x in visual_rows]
    visual_seed_payload = json.dumps([{k: x.get(k) for k in ("name", "figure", "panel_id", "evidence", "confidence")} for x in visual_rows],
                                     sort_keys=True, ensure_ascii=False)
    visual_seed_signature = hashlib.sha256(visual_seed_payload.encode("utf-8", errors="ignore")).hexdigest()[:16]
    if "delta_visual_seed_signature_v75" not in st.session_state and "delta_visual_concepts_editor" in st.session_state:
        # Preserve edits carried over from v7.4 on the first v7.6 run.
        st.session_state.delta_visual_seed_signature_v75 = visual_seed_signature
    elif st.session_state.get("delta_visual_seed_signature_v75") != visual_seed_signature:
        st.session_state.delta_visual_concepts_editor = "\n".join(dict.fromkeys(auto_visual))
        st.session_state.delta_visual_seed_signature_v75 = visual_seed_signature
    elif "delta_visual_concepts_editor" not in st.session_state:
        st.session_state.delta_visual_concepts_editor = "\n".join(dict.fromkeys(auto_visual))

    st.markdown("#### 1. Edit concept lists")
    c1, c2 = st.columns(2)
    with c1:
        text_raw = st.text_area("Text-only concepts (one per line)", key="delta_text_concepts_editor", height=190)
    with c2:
        visual_raw = st.text_area("Image/VLM concepts (one per line)", key="delta_visual_concepts_editor", height=190,
                                  help="Manual additions remain user-edited candidates; they are not labelled as independent VLM verification.")
    text_list = _delta_parse_lines(text_raw)
    visual_list = _delta_parse_lines(visual_raw)

    if visual_rows:
        with st.expander("🔎 Inspect panel-level visual evidence and provenance", expanded=False):
            panel_df = pd.DataFrame([{
                "Concept": x.get("display_name", x.get("name", "")), "Figure": x.get("figure", ""),
                "Panel": x.get("panel_id", ""), "Visible text": x.get("verbatim_text", ""),
                "Visual cue": x.get("visible_cue", x.get("evidence", "")),
                "Value": (str(x.get("value", "")) + (" " + str(x.get("unit", "")) if x.get("unit") else "")).strip(),
                "Value kind": x.get("value_kind", ""), "Confidence": x.get("confidence", 0.0),
                "Provenance": x.get("provenance", ""),
            } for x in visual_rows])
            st.dataframe(panel_df, use_container_width=True, hide_index=True)

    text_map = {_delta_normalize_concept(x): x for x in text_list}
    visual_map = {_delta_normalize_concept(x): x for x in visual_list}
    text_keys, visual_keys = set(text_map), set(visual_map)
    text_only_keys = sorted(text_keys - visual_keys)
    validated_keys = sorted(text_keys & visual_keys)
    enrichment_keys = sorted(visual_keys - text_keys)
    if visual_keys and not enrichment_keys:
        st.info("The selected image concepts are already represented in the text-derived set (B ⊆ A), so the image-only concept delta is correctly zero. The corroboration count remains informative.")
    elif not visual_keys:
        st.warning("No image concepts are selected. Check Pass 0 or add candidates to the editable image-concept list.")

    default_pillars = {k: list(v) for k, v in QDWA_CATEGORIES.items()}
    if "delta_pillar_json_editor_v75" not in st.session_state:
        # Migrate the editable pillar dictionary from v7.4 when it exists.
        st.session_state.delta_pillar_json_editor_v75 = st.session_state.get(
            "delta_pillar_json_editor", json.dumps(default_pillars, indent=2)
        )
    with st.expander("⚙️ Customize QDWA pillar seed dictionary", expanded=False):
        pillar_json = st.text_area("Pillar name → list of concept seeds (JSON)", key="delta_pillar_json_editor_v75", height=280)
    try:
        raw_pillars = json.loads(pillar_json)
        if not isinstance(raw_pillars, dict) or not raw_pillars:
            raise ValueError("The pillar dictionary must be a non-empty JSON object.")
        custom_pillars = {str(k): [str(x) for x in v] for k, v in raw_pillars.items() if isinstance(v, list)}
        if not custom_pillars:
            raise ValueError("At least one pillar must contain a list of strings.")
        st.session_state.delta_pillar_json_error_v75 = ""
    except Exception as exc:
        custom_pillars = default_pillars
        st.error(f"Invalid pillar JSON; defaults are used for this run. {exc}")

    rel_defaults = []
    for rel in (st.session_state.get("last_vlm_visual_relationships", []) or []):
        if isinstance(rel, dict) and rel.get("source") and rel.get("target"):
            rel_defaults.append("{} -> {} | {} | {} | {}".format(rel.get("source"), rel.get("target"), rel.get("figure", "Figure not specified"), rel.get("evidence", ""), rel.get("confidence", 0.5)))
    for obs in visual_rows:
        if obs.get("relation_to"):
            rel_defaults.append("{} -> {} | {} | {} | {}".format(obs.get("name"), obs.get("relation_to"), obs.get("figure", "Figure not specified"), obs.get("evidence", ""), obs.get("confidence", 0.5)))
    rel_signature_v75 = hashlib.sha256("\n".join(rel_defaults).encode()).hexdigest()[:16]
    if "delta_relationships_editor_v75" not in st.session_state:
        st.session_state.delta_relationships_editor_v75 = st.session_state.get(
            "delta_relationships_editor", "\n".join(rel_defaults)
        )
        st.session_state.delta_relationship_seed_v75 = rel_signature_v75
    elif st.session_state.get("delta_relationship_seed_v75") != rel_signature_v75:
        st.session_state.delta_relationships_editor_v75 = "\n".join(rel_defaults)
        st.session_state.delta_relationship_seed_v75 = rel_signature_v75
    with st.expander("🔗 Edit image-grounded relationships", expanded=False):
        rel_raw = st.text_area("One per line: source -> target | figure | visual cue | confidence",
                               key="delta_relationships_editor_v75", height=140)
    relationships = _delta_parse_relationship_lines(rel_raw)

    # Preserve every figure-specific occurrence. A concept may legitimately be
    # visible in more than one uploaded figure; a one-value dict comprehension
    # silently discarded all but the last figure (the previous Sankey bug).
    observations_by_norm: Dict[str, List[Dict[str, Any]]] = {}
    for observation in visual_rows:
        if not isinstance(observation, dict) or not observation.get("name"):
            continue
        norm = _delta_normalize_concept(observation.get("name", ""))
        observations_by_norm.setdefault(norm, []).append(observation)
    obs_by_norm = {
        key: max(rows, key=lambda row: float(row.get("confidence", 0.0) or 0.0))
        for key, rows in observations_by_norm.items() if rows
    }
    visual_conf = {key: max([float(x.get("confidence", 0.35) or 0.35) for x in observations_by_norm.get(key, [])] or [0.35]) for key in visual_keys}
    for key in validated_keys:
        visual_conf[key] = float(obs_by_norm.get(key, {}).get("confidence", 0.75))

    st.markdown("#### 2. Enrichment summary")
    schematic = st.session_state.get("last_vlm_schematic_reading", []) or []
    n_panels = sum(len(x.get("panels", []) or []) for x in schematic if isinstance(x, dict))
    n_entities = sum(len(x.get("entities", []) or []) for x in schematic if isinstance(x, dict))
    n_edges = sum(len(x.get("relationships", []) or []) for x in schematic if isinstance(x, dict))
    if schematic:
        st.caption(f"Pixel-reading pass: {len(schematic)} image(s) · {n_panels} panels/regions · {n_entities} entities · {n_edges} visible relationships. Figure attribution is per reading; duplicate concept names across figures are retained as separate observations.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Text-only", len(text_only_keys)); m2.metric("Validated by both", len(validated_keys))
    m3.metric("Image enrichment delta", len(enrichment_keys)); m4.metric("Visual relationships", len(relationships))

    delta_rows = ([{"name": text_map[k], "classification": "Text only", "confidence": 0.5,
                    "source": "Selected text corpus", "evidence": "Extracted from selected text columns / text upload."} for k in text_only_keys]
                  + [{"name": text_map[k], "classification": "Validated by text + image", "confidence": visual_conf.get(k, 0.75),
                      "source": obs_by_norm.get(k, {}).get("figure", "VLM/manual"), "evidence": obs_by_norm.get(k, {}).get("evidence", "Check figure evidence manually.")} for k in validated_keys]
                  + [{"name": visual_map[k], "classification": "Image enrichment delta", "confidence": visual_conf.get(k, 0.60),
                      "source": obs_by_norm.get(k, {}).get("figure", "User-edited visual list"), "evidence": obs_by_norm.get(k, {}).get("evidence", "User-entered candidate; verify against image.")} for k in enrichment_keys])
    delta_df = pd.DataFrame(delta_rows)
    if not delta_df.empty:
        st.dataframe(delta_df.rename(columns={"name": "Concept", "classification": "Classification", "confidence": "Confidence", "source": "Source", "evidence": "Evidence"}).sort_values(["Classification", "Concept"]),
                     use_container_width=True, hide_index=True)

    prefs = render_med_customization_panel()
    concept_rows = [{"name": r["name"], "classification": r["classification"],
                     "confidence": float(r.get("confidence", 0.5) or 0.5),
                     "source": r.get("source", ""), "evidence": r.get("evidence", "")}
                    for r in delta_rows]
    filtered_rows = apply_med_filtering(concept_rows, prefs)
    st.markdown("#### 3. Customizable MED concept visualization")
    st.caption(f"Showing {len(filtered_rows)} of {len(concept_rows)} concepts after visualization filters. These filters do not alter the underlying set metrics or QDWA input.")
    _med_render_concept_chart(filtered_rows, relationships, prefs, nx_graph)

    st.markdown("#### 4. Grounded ontology network")
    # Render the full concept graph separately from the selected primary chart, retaining provenance.
    graph = nx.DiGraph()
    for row in filtered_rows:
        kind = "text" if row["classification"] == "Text only" else ("both" if row["classification"] == "Validated by text + image" else "image")
        graph.add_node(row["name"], source=kind, confidence=row["confidence"])
    selected_norm = {_delta_normalize_concept(n): n for n in graph.nodes}
    if isinstance(nx_graph, (nx.Graph, nx.DiGraph)):
        for u, v, edge_data in nx_graph.edges(data=True):
            a = selected_norm.get(_delta_normalize_concept(u)); b = selected_norm.get(_delta_normalize_concept(v))
            if a and b and not graph.has_edge(a, b):
                graph.add_edge(a, b, source="text", confidence=float(edge_data.get("confidence", 0.5)))
    for rel in relationships:
        a_norm, b_norm = _delta_normalize_concept(rel["source"]), _delta_normalize_concept(rel["target"])
        a = selected_norm.get(a_norm, rel["source"]); b = selected_norm.get(b_norm, rel["target"])
        if a not in graph: graph.add_node(a, source="image", confidence=rel["confidence"])
        if b not in graph: graph.add_node(b, source="image", confidence=rel["confidence"])
        graph.add_edge(a, b, source="image", confidence=rel["confidence"], evidence=rel.get("evidence", ""))
    if graph.number_of_nodes():
        pos = nx.spring_layout(graph, seed=42, k=1.1)
        fig = go.Figure()
        for source_kind, line_style, line_colour, line_width in [("text", "solid", "#9CA3AF", 1.2), ("image", "dash", "#DC2626", 2.8)]:
            ex, ey = [], []
            for u, v, d in graph.edges(data=True):
                if d.get("source") == source_kind:
                    ex.extend([pos[u][0], pos[v][0], None]); ey.extend([pos[u][1], pos[v][1], None])
            if ex:
                fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color=line_colour, width=line_width, dash=line_style),
                                         hoverinfo="none", name="Image-grounded links" if source_kind == "image" else "Text graph links"))
        palette = _med_class_palette(prefs)
        for source_kind, cls in [("text", "Text only"), ("both", "Validated by text + image"), ("image", "Image enrichment delta")]:
            nodes = [n for n, d in graph.nodes(data=True) if d.get("source") == source_kind]
            if nodes:
                sizes = [(15 + 24 * float(graph.nodes[n].get("confidence", 0.5))) * prefs["size_scale"] for n in nodes]
                fig.add_trace(go.Scatter(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text",
                                         text=nodes, textposition="top center", textfont=dict(size=max(7, prefs["font_size"]-1)),
                                         marker=dict(size=sizes, color=palette[cls], line=dict(width=1, color="white")),
                                         name=cls, hovertemplate="%{text}<extra></extra>"))
        fig.update_layout(height=int(620 * prefs["size_scale"]), title="Concept provenance and image-grounded relationships",
                          showlegend=True, xaxis_visible=False, yaxis_visible=False, font=dict(size=prefs["font_size"]))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("The concept network is empty until concepts are available.")
    st.caption("Dashed red links are image-grounded or user-entered relationship hypotheses. They are not automatically established causal laws.")

    st.markdown("#### 5. Evidence-weighted QDWA pillar shift")
    qdwa_audit: Dict[str, Any] = {}
    if qdwa_allocator is not None and hasattr(qdwa_allocator, "encoder"):
        # Migrate previous user-selected QDWA parameters before creating v7.6 widgets.
        if "delta_qdwa_temperature_v76" not in st.session_state and "delta_qdwa_temperature" in st.session_state:
            st.session_state.delta_qdwa_temperature_v76 = st.session_state.delta_qdwa_temperature
        if "delta_qdwa_keyword_boost_v76" not in st.session_state and "delta_qdwa_keyword_boost" in st.session_state:
            st.session_state.delta_qdwa_keyword_boost_v76 = st.session_state.delta_qdwa_keyword_boost
        q1, q2, q3 = st.columns(3)
        temp = q1.slider("Softmax temperature T", 0.05, 0.80, 0.20, 0.05, key="delta_qdwa_temperature_v76")
        keyword_boost = q2.slider("Keyword boost λ", 0.0, 1.0, 0.30, 0.05, key="delta_qdwa_keyword_boost_v76")
        delta_mode = q3.selectbox("Pillar chart", ["Text and multimodal weights", "Weight delta only"], key="delta_qdwa_chart_mode_v75")
        visual_qdwa = [{"name": name, "confidence": float(obs_by_norm.get(_delta_normalize_concept(name), {}).get("confidence", 0.35))}
                        for name in visual_list]
        pillars = list(custom_pillars.keys())
        try:
            w_text = evidence_weighted_qdwa(text_list, [], qdwa_allocator.encoder, pillars, custom_pillars, temp, keyword_boost)
            w_multi = evidence_weighted_qdwa(text_list, visual_qdwa, qdwa_allocator.encoder, pillars, custom_pillars, temp, keyword_boost)
            qdf = pd.DataFrame([{"Pillar": p, "Text only": w_text.get(p, 0.0), "Text + image": w_multi.get(p, 0.0),
                                 "Delta": w_multi.get(p, 0.0) - w_text.get(p, 0.0)} for p in pillars])
            qdwa_audit = {
                "text_weights": w_text,
                "multimodal_weights": w_multi,
                "deltas": {p: float(w_multi.get(p, 0.0) - w_text.get(p, 0.0)) for p in pillars},
                "sum_delta": float(sum(w_multi.get(p, 0.0) - w_text.get(p, 0.0) for p in pillars)),
                "visual_confidence_sum": float(sum(x.get("confidence", 0.0) for x in visual_qdwa)),
                "n_text_concepts": len(text_list),
                "n_visual_concepts": len(visual_qdwa),
                "temperature": float(temp),
                "keyword_boost": float(keyword_boost),
            }
            show_formula = st.checkbox("Show adjoining MED formula panel", value=True, key="med_show_formula_panel_v75")
            if show_formula:
                chart_col, formula_col = st.columns([2.35, 1.0], gap="large")
            else:
                chart_col = st.container(); formula_col = None
            with chart_col:
                if prefs.get("qdwa_sort_order") == "Sort by Δ (descending)":
                    qdf = qdf.sort_values("Delta", ascending=False).reset_index(drop=True)
                elif prefs.get("qdwa_sort_order") == "Sort by weight (descending)":
                    qdf = qdf.sort_values("Text + image", ascending=False).reset_index(drop=True)
                color_sets = {
                    "Default (Blue/Gray)": {"text": "#64748B", "multi": "#0EA5E9", "pos": "#16A34A", "neg": "#DC2626"},
                    "Colorblind-friendly": {"text": "#0072B2", "multi": "#E69F00", "pos": "#009E73", "neg": "#D55E00"},
                    "High contrast": {"text": "#000000", "multi": "#FF6B00", "pos": "#00AA00", "neg": "#CC0000"},
                    "Custom": {"text": prefs.get("qdwa_custom_text", "#64748B"), "multi": prefs.get("qdwa_custom_multi", "#0EA5E9"), "pos": "#16A34A", "neg": "#DC2626"},
                }
                colors = color_sets.get(prefs.get("qdwa_color_scheme"), color_sets["Default (Blue/Gray)"])
                chart_type = prefs.get("qdwa_chart_type", "Grouped bar (Text vs Multi)")
                if prefs.get("qdwa_backend") == "Matplotlib (static)":
                    fig_m, ax_m = plt.subplots(figsize=(max(8, len(qdf) * 1.15), 5.2))
                    x_pos = np.arange(len(qdf))
                    width = 0.36
                    if chart_type in ("Grouped bar (Text vs Multi)", "Both"):
                        ax_m.bar(x_pos - width/2, qdf["Text only"], width, label="Text only", color=colors["text"])
                        ax_m.bar(x_pos + width/2, qdf["Text + image"], width, label="Text + image", color=colors["multi"])
                    if chart_type in ("Diverging bar (Δ only)", "Both"):
                        ax_delta = ax_m if chart_type == "Diverging bar (Δ only)" else ax_m.twinx()
                        dvals = qdf["Delta"].to_numpy(dtype=float)
                        ax_delta.bar(x_pos, dvals, width * 0.72, alpha=0.45,
                                     color=[colors["pos"] if v >= 0 else colors["neg"] for v in dvals], label="Δ")
                        ax_delta.axhline(0, linewidth=0.8)
                        ax_delta.set_ylabel("Δ normalized pillar weight", fontsize=prefs["qdwa_axis_font"])
                    ax_m.set_xticks(x_pos)
                    ax_m.set_xticklabels(qdf["Pillar"], rotation=prefs["qdwa_tick_angle"], ha="right")
                    ax_m.set_xlabel(prefs["qdwa_x_label"], fontsize=prefs["qdwa_axis_font"])
                    ax_m.set_ylabel(prefs["qdwa_y_label"], fontsize=prefs["qdwa_axis_font"])
                    ax_m.set_title(prefs["qdwa_chart_title"], fontsize=prefs["qdwa_title_font"])
                    ax_m.tick_params(axis="both", labelsize=prefs["qdwa_axis_font"])
                    ax_m.grid(axis="y", visible=prefs["qdwa_show_grid"], alpha=0.25)
                    ax_m.legend(loc="best")
                    fig_m.tight_layout()
                    st.pyplot(fig_m, clear_figure=True)
                    plt.close(fig_m)
                else:
                    def _add_qdwa_values(trace, values):
                        if prefs.get("qdwa_show_values"):
                            trace.text = [f"{float(v):.4f}" for v in values]
                            trace.textposition = "outside"
                        return trace
                    fig = go.Figure()
                    if chart_type in ("Grouped bar (Text vs Multi)", "Both"):
                        fig.add_trace(_add_qdwa_values(go.Bar(name="Text only", x=qdf["Pillar"], y=qdf["Text only"], marker_color=colors["text"]), qdf["Text only"]))
                        fig.add_trace(_add_qdwa_values(go.Bar(name="Text + image", x=qdf["Pillar"], y=qdf["Text + image"], marker_color=colors["multi"]), qdf["Text + image"]))
                    if chart_type in ("Diverging bar (Δ only)", "Both"):
                        positive = [max(0.0, float(x)) for x in qdf["Delta"]]
                        negative = [min(0.0, float(x)) for x in qdf["Delta"]]
                        fig.add_trace(_add_qdwa_values(go.Bar(name="Positive Δ", x=qdf["Pillar"], y=positive, marker_color=colors["pos"]), positive))
                        fig.add_trace(_add_qdwa_values(go.Bar(name="Negative Δ", x=qdf["Pillar"], y=negative, marker_color=colors["neg"]), negative))
                    fig.update_layout(
                        barmode="group", height=int(470 * prefs["size_scale"]),
                        title=prefs["qdwa_chart_title"], xaxis_title=prefs["qdwa_x_label"],
                        yaxis_title=prefs["qdwa_y_label"], font=dict(size=prefs["qdwa_axis_font"]),
                        title_font=dict(size=prefs["qdwa_title_font"]),
                        xaxis=dict(tickangle=prefs["qdwa_tick_angle"]),
                        yaxis=dict(showgrid=prefs["qdwa_show_grid"]),
                        legend=dict(font=dict(size=max(8, prefs["qdwa_axis_font"]-1))),
                    )
                    st.plotly_chart(fig, use_container_width=True)
            if show_formula and formula_col is not None:
                with formula_col:
                    with st.container(border=True):
                        _med_formula_panel()
            st.dataframe(qdf.sort_values("Delta", ascending=False), use_container_width=True, hide_index=True)
            total_delta = float(qdf["Delta"].sum())
            max_positive = qdf.loc[qdf["Delta"].idxmax()]
            max_negative = qdf.loc[qdf["Delta"].idxmin()]
            st.caption(f"Softmax conservation check: ΣΔ = {total_delta:+.3e}. Largest increase: {max_positive['Pillar']} ({max_positive['Delta']:+.4f}); largest decrease: {max_negative['Pillar']} ({max_negative['Delta']:+.4f}).")
            st.info("Interpretation: a negative Δ means that a pillar's share of the normalized distribution decreased relative to other pillars. It does not mean that its absolute similarity became negative or that the image is detrimental. Since each distribution sums to one, positive shifts are balanced by negative shifts.")
        except Exception as exc:
            st.error(f"Evidence-weighted QDWA could not be calculated: {exc}")
            st.exception(exc)
    else:
        st.warning("QDWA encoder is not available; pillar comparison is disabled.")

    with st.expander("🎛️ Sankey appearance controls", expanded=False):
        s1, s2, s3 = st.columns(3)
        s1.slider("Node padding", 5, 50, 18, 1, key="med_sankey_pad_v76")
        s2.slider("Node thickness", 8, 40, 18, 1, key="med_sankey_thickness_v76")
        s3.slider("Link opacity (reserved)", 0.1, 1.0, 0.65, 0.05, key="med_sankey_opacity_v76")
    st.markdown("#### 6. Visual evidence traceability (Sankey)")
    st.caption("Each flow is built from an individual image observation. Repeated concept names across figures are retained as separate source-to-concept links.")
    # Figure label overrides are presentation-only and keyed by the original label.
    raw_figures = sorted({str(r.get("figure", "Uploaded image")) for r in visual_rows
                          if isinstance(r, dict) and r.get("name")})
    figure_overrides: Dict[str, str] = {}
    if raw_figures:
        with st.expander("✏️ Edit figure labels used in the Sankey", expanded=False):
            for raw_figure in raw_figures:
                safe_key = re.sub(r"[^A-Za-z0-9_]+", "_", raw_figure)[:48]
                figure_overrides[raw_figure] = st.text_input(
                    f"Display label for {raw_figure}", value=raw_figure,
                    key=f"med_sankey_figure_label_v76_{safe_key}"
                ).strip() or raw_figure
    sankey_labels: List[str] = []
    sankey_sources: List[int] = []
    sankey_targets: List[int] = []
    sankey_values: List[float] = []
    sankey_customdata: List[str] = []

    def _sankey_node(label: str) -> int:
        if label not in sankey_labels:
            sankey_labels.append(label)
        return sankey_labels.index(label)

    visual_key_set = set(visual_keys)
    for observation in visual_rows:
        if not isinstance(observation, dict):
            continue
        name = str(observation.get("display_name") or observation.get("name") or "").strip()
        if not name:
            continue
        norm_name = _delta_normalize_concept(observation.get("name", name))
        if norm_name not in visual_key_set:
            continue
        raw_figure = str(observation.get("figure") or "Uploaded image")
        figure = figure_overrides.get(raw_figure, raw_figure)
        confidence = float(np.clip(float(observation.get("confidence", 0.60) or 0.60), 0.0, 1.0))
        category = _delta_category_for_concept(name, custom_pillars)
        fig_idx = _sankey_node(figure)
        # The same canonical concept may appear in multiple figures. Give each
        # occurrence its own Sankey node so neither figure's flow is visually
        # merged away; the canonical ontology name remains unchanged.
        image_index = observation.get("image_index", -1)
        image_suffix = f" · Image {int(image_index) + 1}" if str(image_index).lstrip("-").isdigit() and int(image_index) >= 0 else ""
        scoped_concept_label = f"{name} · {figure}{image_suffix}"
        concept_idx = _sankey_node(scoped_concept_label)
        pillar_idx = _sankey_node(category)
        flow = max(0.01, confidence)
        sankey_sources.extend([fig_idx, concept_idx])
        sankey_targets.extend([concept_idx, pillar_idx])
        sankey_values.extend([flow, flow])
        evidence_text = str(observation.get("visual_evidence") or observation.get("verbatim_text") or observation.get("visible_cue") or "")
        sankey_customdata.extend([evidence_text, evidence_text])

    if sankey_values:
        try:
            cmap = plt.get_cmap(prefs.get("cmap", "viridis"))
            node_colors = []
            for i, label in enumerate(sankey_labels):
                r, g, b, _ = cmap(i / max(1, len(sankey_labels) - 1))
                node_colors.append(f"#{int(r*255):02X}{int(g*255):02X}{int(b*255):02X}")
        except Exception:
            node_colors = ["#64748B"] * len(sankey_labels)
        fig = go.Figure(go.Sankey(
            arrangement="snap",
            node=dict(label=sankey_labels,
                      pad=int(st.session_state.get("med_sankey_pad_v76", 18)),
                      thickness=int(st.session_state.get("med_sankey_thickness_v76", 18)),
                      line=dict(color="#64748B", width=0.5), color=node_colors),
            link=dict(source=sankey_sources, target=sankey_targets, value=sankey_values,
                      customdata=sankey_customdata,
                      hovertemplate="%{source.label} → %{target.label}<br>Confidence-weighted flow: %{value:.2f}<br>%{customdata}<extra></extra>"),
        ))
        fig.update_layout(title="Figure → visual concept → QDWA pillar", height=560,
                          font=dict(size=int(prefs.get("font_size", 12))))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No image-grounded observations are available for the evidence traceability map.")

    audit = {
        "version": "v7.7-integrated",
        "text_only_concepts": text_list, "visual_concepts": visual_list,
        "text_only_delta": [text_map[k] for k in text_only_keys],
        "validated_by_both": [text_map[k] for k in validated_keys],
        "image_enrichment_delta": [visual_map[k] for k in enrichment_keys],
        "visual_observations": visual_rows, "visual_relationships": relationships,
        "schematic_reading": st.session_state.get("last_vlm_schematic_reading", []) or [],
        "pass0_entity_distribution_by_figure": st.session_state.get("last_vlm_pass0_figure_distribution", []) or [],
        "figure_scoped_visual_occurrences": len(visual_rows),
        "ontology_visual_concepts_merged": st.session_state.get("last_vlm_visual_concepts_merged", 0),
        "qdwa_pillar_dictionary": custom_pillars, "qdwa_temperature": st.session_state.get("delta_qdwa_temperature_v76", 0.20),
        "qdwa_keyword_boost": st.session_state.get("delta_qdwa_keyword_boost_v76", 0.30),
        "qdwa_results": qdwa_audit,
        "med_visualization_preferences": prefs,
        "image_preview_customization_is_display_only": True,
        "note": "Negative pillar deltas are relative changes between two normalized softmax distributions. Visualization filters do not alter the audited concept sets or QDWA input. Display-only image adjustments do not alter VLM source pixels. The GNN equation is shown as theory only; no pseudo-label GNN is trained.",
    }
    st.download_button("⬇️ Download MED audit bundle (JSON)",
                       data=json.dumps(audit, indent=2, ensure_ascii=False).encode("utf-8"),
                       file_name="multimodal_enrichment_delta_audit_v76.json", mime="application/json")

def main() -> None:
    st.title("🔬 DECLARMIMA: Laser-Microstructure Interaction Concept Graph · v7.7")
    st.caption(
        "Multi-level reasoning concept graph for laser-microstructure interaction in multicomponent alloys | "
        "Focus: Laser beam profiles, thermophysical properties, melt pool dynamics, defect formation, "
        "and laser-processing physics (Configurations A–F) | "
        "Memory-Safe | Batch Processing | Interactive Visualization | "
        "Ontology-aware resolution | Query Distillation & Weighted Allocation (QDWA, 5-pillar) | "
        "Multi-Image VLM | Generic Scientific-Image Reading | MED Formula & Image Customization"
    )

    # v6.2 FIX: seed widget keys BEFORE any widget (sidebar or tab) is rendered.
    # This is the only legal moment to write to a widget-backed session key.
    init_widget_defaults()

    if 'ontology' not in st.session_state:
        st.session_state.ontology = DomainOntology()
    ontology = st.session_state.ontology

    if 'qa_factory' not in st.session_state:
        st.session_state.qa_factory = LLMQueryAnalyzerFactory()
    if 'qa_expander' not in st.session_state:
        st.session_state.qa_expander = DynamicOntologyExpander(ontology)
    if 'qa_generator' not in st.session_state:
        st.session_state.qa_generator = GraphRAGAnswerGenerator(st.session_state.qa_factory.get_analyzer("auto"))

    render_sidebar()

    if "analysis_data" not in st.session_state:
        st.session_state.analysis_data = None
    if "input_hash" not in st.session_state:
        st.session_state.input_hash = None
    if "apply_edits" not in st.session_state:
        st.session_state.apply_edits = False
    if "edit_history" not in st.session_state:
        st.session_state.edit_history = GraphEditHistory()
    if "burst_df" not in st.session_state:
        st.session_state.burst_df = None
    if "drift_df" not in st.session_state:
        st.session_state.drift_df = None
    if "genealogy_df" not in st.session_state:
        st.session_state.genealogy_df = None
    if "bridge_df" not in st.session_state:
        st.session_state.bridge_df = None
    if "motifs" not in st.session_state:
        st.session_state.motifs = {}
    if "last_query_analysis" not in st.session_state:
        st.session_state.last_query_analysis = None
    if "last_query_text" not in st.session_state:
        st.session_state.last_query_text = ""
    if "last_query_whitelist" not in st.session_state:
        st.session_state.last_query_whitelist = set()
    if "last_query_dynamic_concepts" not in st.session_state:
        st.session_state.last_query_dynamic_concepts = set()
    if "last_query_bridge_concepts" not in st.session_state:
        st.session_state.last_query_bridge_concepts = {}
    if "query_focused_build" not in st.session_state:
        st.session_state.query_focused_build = False

    st.header("📁 Data Loading")
    st.info(f"Place JSON/BibTeX/CSV files in: `{JSON_METADATA_DIR}`")
    with st.spinner("Scanning json_metadatabase..."):
        file_records = load_all_json_files(JSON_METADATA_DIR)
        df = build_master_dataframe(file_records)

    if not file_records:
        st.warning("No .json/.bib/.csv files found in the directory.")
        st.info("Please place your metadata files in the `json_metadatabase/` folder.")
        return
    successful_files = [f for f in file_records if f[1]]
    if not successful_files:
        st.error("Files found but none could be parsed. Check error messages above.")
        return
    st.success(f"Loaded {len(successful_files)} file(s) | {len(df)} record(s)")
    file_names = [f[0] for f in successful_files]
    selected_files = st.multiselect("Filter by source file", file_names, default=file_names)
    if selected_files:
        df_filtered = df[df["_source_file"].isin(selected_files)].copy()
    else:
        df_filtered = df.copy()
    st.write(f"Working with **{len(df_filtered)}** records")
    with st.expander("Preview Data Structure"):
        st.dataframe(df_filtered.head(5), width="stretch")
        st.markdown("**Available columns:**")
        st.write(list(df_filtered.columns))

    text_cols = [
        c for c in df_filtered.columns
        if any(k in c.lower() for k in ['abstract', 'title', 'summary', 'text', 'content', 'description'])
    ]
    if not text_cols:
        text_cols = [c for c in df_filtered.columns if df_filtered[c].dtype == 'object']
    selected_text_cols = st.multiselect(
        "Select text columns for concept extraction:",
        options=text_cols,
        default=text_cols[:2] if len(text_cols) >= 2 else text_cols,
    )
    if not selected_text_cols:
        st.error("Please select at least one text column.")
        return

    build_clicked = st.button(
        "🚀 Build Concept Graph with Reasoning",
        type="primary",
        width="stretch",
    )

    force_rebuild = st.session_state.pop("force_rebuild", False)
    should_build = build_clicked or force_rebuild
    batch_trigger = st.session_state.pop("batch_trigger", None)
    batch_mode_on = st.session_state.get("batch_mode", False)

    if batch_mode_on and (should_build or batch_trigger):
        run_batch_analysis(
            df_filtered=df_filtered,
            selected_text_cols=selected_text_cols,
            ontology=ontology,
            run_mode=(batch_trigger or "all"),
        )
    elif should_build:
        progress_bar = st.progress(0.0)
        status = st.status("Initializing advanced NLP analysis...", expanded=True)
        overall_start = time.perf_counter()
        try:
            with status:
                metrics = get_metrics_logger()
                metrics.reset()
                metrics.set("mode", "standard")
                metrics.set("total_docs", len(df_filtered))
                live_panel = st.empty()

                st.write("Preparing text corpus...")
                all_texts = []
                for idx, row in df_filtered.iterrows():
                    text = " ".join([str(row[col]) for col in selected_text_cols if col in row and pd.notna(row[col])])
                    all_texts.append(text)
                num_abstracts = len(all_texts)
                st.write(f"Prepared {num_abstracts} documents")
                progress_bar.progress(0.05)

                st.write("Loading embedding model...")
                embed_model = load_embedding_model()
                st.success("Embedding model loaded")
                progress_bar.progress(0.10)

                config = get_adaptive_config(num_abstracts)
                config["MIN_CONCEPT_FREQ"] = st.session_state.get('min_freq', 5)
                config["MIN_CONCEPT_LENGTH_WORDS"] = st.session_state.get('min_words', 2)
                config["SIMILARITY_THRESHOLD"] = st.session_state.get('sim_threshold', 0.85)
                config["COOCCURRENCE_WEIGHT"] = st.session_state.get('cooc_weight', 0.7)
                config["SEMANTIC_WEIGHT"] = st.session_state.get('sem_weight', 0.2)
                config["INFERENCE_WEIGHT"] = st.session_state.get('inf_weight', 0.1)
                progress_bar.progress(0.15)

                whitelist = build_query_whitelist(st.session_state)
                is_query_focused = st.session_state.get('query_focused_build', False) and whitelist is not None and len(whitelist) > 0
                if is_query_focused:
                    st.info(f"🎯 Query-focused build: {len(whitelist)} concepts whitelisted. MIN_CONCEPT_FREQ forced to 1.")
                    config["MIN_CONCEPT_FREQ"] = 1  # Force 1 so rare but relevant query concepts aren't dropped
                use_ontology = st.session_state.get('use_ontology', True)
                use_inference = st.session_state.get('use_inference', True)

                if use_ontology:
                    st.write("Initializing ontology-based concept resolver...")
                    resolver = AdvancedConceptResolver(ontology, embed_model)
                    extractor = EnhancedConceptExtractor(ontology, resolver)
                    st.session_state.resolver = resolver
                    st.session_state.extractor = extractor
                    st.success("Ontology and resolver initialized")
                else:
                    resolver = None
                    extractor = None
                progress_bar.progress(0.20)

                st.write("Extracting concepts from abstracts (Parallel)...")
                all_concepts = [None] * len(df_filtered)
                all_metrics = [None] * len(df_filtered)

                def _process_single_row(idx, row):
                    text = " ".join([str(row[col]) for col in selected_text_cols if col in row and pd.notna(row[col])])
                    if use_ontology and extractor is not None:
                        concepts = extractor.extract_from_text(
                            text, idx, allowed_concepts=whitelist
                        )
                    else:
                        concepts = extract_laser_concepts_from_text(text)
                        if whitelist is not None:
                            concepts = [c for c in concepts if c in whitelist]
                    doc_metrics: Dict[str, Any] = {}
                    gpa_matches = re.findall(r'(\d+(?:\.\d+)?)\s*gpa', text, re.I)
                    if gpa_matches: doc_metrics['youngs_modulus_gpa'] = [float(m) for m in gpa_matches]
                    mv_matches = re.findall(r'(\d+(?:\.\d+)?)\s*mv\b', text, re.I)
                    if mv_matches: doc_metrics['overpotential_mv'] = [float(m) for m in mv_matches]
                    um_matches = re.findall(r'(\d+(?:\.\d+)?)\s*(?:µm|um|micron)s?', text, re.I)
                    if um_matches: doc_metrics['microstructure_length_um'] = [float(m) for m in um_matches]
                    ratio_matches = re.findall(r'(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)', text)
                    if ratio_matches: doc_metrics['ratios'] = [float(a) / float(b) if float(b) != 0 else 0.0 for a, b in ratio_matches]
                    return idx, concepts, doc_metrics

                with ThreadPoolExecutor(max_workers=4) as executor:
                    futures = {executor.submit(_process_single_row, idx, row): idx for idx, row in df_filtered.iterrows()}
                    completed = 0
                    total = len(futures)
                    for future in as_completed(futures):
                        idx, concepts, doc_metrics = future.result()
                        all_concepts[idx] = concepts
                        all_metrics[idx] = doc_metrics
                        completed += 1
                        if completed % 10 == 0 or completed == total:
                            progress_bar.progress(0.20 + (completed / total) * 0.15)
                            st.write(f"Extracted {completed}/{total} documents...")

                all_concepts = [c if c is not None else [] for c in all_concepts]
                all_metrics = [m if m is not None else {} for m in all_metrics]

                if use_ontology and extractor is not None:
                    concept_freq = extractor.get_concept_frequencies()
                    valid_concepts = [c for c, f in concept_freq.items() if f >= config.get("MIN_CONCEPT_FREQ", 2)]
                    if whitelist is not None:
                        valid_concepts = [c for c in valid_concepts if c in whitelist]
                    concept_abstract_map = defaultdict(list)
                    for doc_idx, concepts in enumerate(all_concepts):
                        for c in set(concepts): concept_abstract_map[c].append(doc_idx)
                else:
                    concept_freq = defaultdict(int)
                    for concepts in all_concepts:
                        for c in concepts: concept_freq[c] += 1
                    valid_concepts = [c for c, f in concept_freq.items() if f >= config.get("MIN_CONCEPT_FREQ", 2)]
                    if whitelist is not None:
                        valid_concepts = [c for c in valid_concepts if c in whitelist]
                    concept_abstract_map = defaultdict(list)
                    for doc_idx, concepts in enumerate(all_concepts):
                        for c in set(concepts): concept_abstract_map[c].append(doc_idx)

                valid_concepts = sorted(valid_concepts, key=lambda c: len(concept_abstract_map.get(c, [])), reverse=True)
                top_n = config.get("TOP_N_CONCEPTS", 1000)
                if len(valid_concepts) > top_n: valid_concepts = valid_concepts[:top_n]
                concept_to_id = {c: i for i, c in enumerate(valid_concepts)}
                id_to_concept = {i: c for i, c in enumerate(valid_concepts)}
                progress_bar.progress(0.45)

                metrics.start_step("Concept extraction")
                metrics.end_step({"concepts_found": len(valid_concepts)})
                render_live_metrics_panel(metrics, live_panel)

                if len(valid_concepts) < (1 if is_query_focused else 5):
                    st.error(
                        f"Too few concepts extracted ({len(valid_concepts)}). "
                        f"Try lowering frequency thresholds or expanding the query."
                    )
                    return

                metrics.start_step("Graph construction")
                st.write("Building concept graph...")
                if use_ontology and use_inference:
                    graph_builder = ReasoningEnhancedGraphBuilder(ontology, extractor)
                    nx_graph = graph_builder.build_graph(all_concepts, valid_concepts, concept_to_id, embed_model, config)
                else:
                    nx_graph = build_hybrid_graph(all_concepts, valid_concepts, concept_to_id, embed_model, config, ontology)

                metrics.end_step({"nodes": len(valid_concepts), "edges": nx_graph.number_of_edges()})
                render_live_metrics_panel(metrics, live_panel)

                pos_pairs, neg_pairs = sample_edges_for_training(nx_graph, valid_concepts, concept_to_id, config)
                progress_bar.progress(0.55)

                try:
                    with torch.no_grad():
                        embeddings = embed_model.encode(valid_concepts, show_progress_bar=False, batch_size=64, convert_to_numpy=True)
                    node_features = torch.tensor(embeddings, dtype=torch.float32)
                except Exception:
                    node_features = torch.randn(len(valid_concepts), 384)
                progress_bar.progress(0.65)

                def training_progress(epoch, loss):
                    progress = 0.65 + (epoch / 50) * 0.15
                    progress_bar.progress(min(1.0, progress))

                metrics.start_step("GNN training")
                gnn_model, final_emb, adj_indices, adj_values = train_gnn(
                    node_features, nx_graph, concept_to_id, pos_pairs, neg_pairs, training_progress
                )
                metrics.end_step({"embedding_dim": final_emb.shape[1] if hasattr(final_emb, 'shape') else 0})
                render_live_metrics_panel(metrics, live_panel)
                progress_bar.progress(0.80)

                concept_properties = {}
                for concept in valid_concepts:
                    doc_indices = concept_abstract_map.get(concept, [])
                    values = []
                    for idx in doc_indices:
                        if idx < len(all_metrics):
                            metric_dict = all_metrics[idx]
                            if metric_dict:
                                for metric_values in metric_dict.values(): values.extend(metric_values)
                    concept_properties[concept] = float(np.median(values)) if values else 0.0

                X_feat, y_target = [], []
                for u, v in nx_graph.edges():
                    pu, pv = concept_properties.get(u, 0), concept_properties.get(v, 0)
                    w = nx_graph[u][v].get('weight', 1)
                    X_feat.append([pu, pv, w])
                    y_target.append(max(pu, pv) * 1.08 if max(pu, pv) > 0 else 0)
                ridge = Ridge(alpha=1.0).fit(np.array(X_feat), np.array(y_target)) if len(X_feat) > 5 else None

                top_scores = compute_research_direction_scores(
                    gnn_model, node_features, final_emb, nx_graph, valid_concepts, concept_properties, ridge, embed_model
                )
                distill_df = compute_concept_distillation(valid_concepts, concept_abstract_map, all_texts)

                burst_df = detect_keyword_bursts(df_filtered, valid_concepts, concept_abstract_map, selected_text_cols)
                drift_df = detect_semantic_drift(df_filtered, valid_concepts, concept_abstract_map, selected_text_cols)
                genealogy_df = build_concept_genealogy(nx_graph, valid_concepts, concept_abstract_map)
                bridge_df = detect_cross_domain_bridges(nx_graph, valid_concepts, concept_abstract_map)
                motifs = analyze_network_motifs(nx_graph)

                st.session_state.burst_df = burst_df
                st.session_state.drift_df = drift_df
                st.session_state.genealogy_df = genealogy_df
                st.session_state.bridge_df = bridge_df
                st.session_state.motifs = motifs

                total_time = time.perf_counter() - overall_start
                metrics.set("total_runtime_s", total_time)
                status.update(label=f"Analysis complete! ({total_time:.1f}s)", state="complete", expanded=False)
                log_path = metrics.save_log()
                st.caption(f"📊 Metrics log saved: `{log_path}`")

                analysis_data = {
                    "valid_concepts": valid_concepts, "concept_to_id": concept_to_id,
                    "id_to_concept": id_to_concept, "concept_abstract_map": concept_abstract_map,
                    "nx_graph": nx_graph, "concept_properties": concept_properties,
                    "ridge": ridge, "top_scores": top_scores, "distill_df": distill_df,
                    "gnn_model": gnn_model, "final_emb": final_emb, "embed_model": embed_model,
                    "all_metrics": all_metrics, "all_texts": all_texts, "config": config,
                    "df_filtered": df_filtered, "selected_text_cols": selected_text_cols,
                }
                if use_ontology:
                    analysis_data.update({
                        "ontology": ontology, "resolver": resolver, "extractor": extractor,
                        "graph_builder": graph_builder if use_inference else None,
                        "reasoning_paths": graph_builder.reasoning_paths if use_inference else [],
                    })
                st.session_state.analysis_data = analysis_data
                st.session_state.edit_history = GraphEditHistory()
                st.session_state.edit_history.save_snapshot(nx_graph, valid_concepts, concept_to_id, id_to_concept, concept_abstract_map)

        except Exception as e:
            st.error(f"Pipeline Error: {e}")
            with st.expander("Traceback"): st.code(traceback.format_exc())
            return
        finally:
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()

    # --- APPLY GRAPH EDITS ---
    if st.session_state.get('apply_edits') and st.session_state.analysis_data is not None:
        data = st.session_state.analysis_data
        st.session_state.edit_history.save_snapshot(
            data["nx_graph"], data["valid_concepts"], data["concept_to_id"], data["id_to_concept"], data["concept_abstract_map"]
        )
        nx_graph, valid_concepts, concept_to_id, id_to_concept, concept_abstract_map, edited = apply_graph_edits(
            data["nx_graph"], data["valid_concepts"], data["concept_to_id"], data["id_to_concept"], data["concept_abstract_map"],
            nodes_to_remove=st.session_state.get('nodes_to_remove', []),
            nodes_to_merge=st.session_state.get('nodes_to_merge', []),
            merge_name=st.session_state.get('merge_name', None),
            new_edge=st.session_state.get('new_edge', None),
            new_edge_weight=st.session_state.get('new_edge_weight', 1.0),
            min_degree=st.session_state.get('filter_min_degree', 0),
            min_freq=st.session_state.get('filter_min_freq', 0),
        )
        if edited:
            st.session_state.analysis_data["nx_graph"] = nx_graph
            st.session_state.analysis_data["valid_concepts"] = valid_concepts
            st.session_state.analysis_data["concept_to_id"] = concept_to_id
            st.session_state.analysis_data["id_to_concept"] = id_to_concept
            st.session_state.analysis_data["concept_abstract_map"] = concept_abstract_map
            st.session_state['apply_edits'] = False
            st.rerun()

    # --- DISPLAY RESULTS ---
    if st.session_state.analysis_data is not None:
        data = st.session_state.analysis_data
        valid_concepts = data["valid_concepts"]
        concept_abstract_map = data["concept_abstract_map"]
        nx_graph = data["nx_graph"]
        top_scores = data["top_scores"]
        distill_df = data["distill_df"]
        df_filtered = data.get("df_filtered", pd.DataFrame())
        selected_text_cols = data.get("selected_text_cols", [])
        cmap = st.session_state.get('cmap_name', 'viridis')
        has_reasoning = "ontology" in data

        tab_names = [
            "🎯 QDWA Weights",
            "📊 Visualization",
            "🧪 Distillation",
            "🎯 Research Directions",
            "✅ Validation",
            "📥 Export",
            "📈 Extra Viz",
            "🔬 Advanced Analytics",
            "🧬 Laser-Processing Configurations",   # v6.3 (v6.6 display rename)
            "🔗 Configuration-Abstract Association",   # v6.3 (v6.6 display rename)
            "🧪 Configuration Physics Q&A (MoE)",  # v6.3.3
        ]
        if has_reasoning:
            tab_names.append("🧠 Reasoning Dashboard")
        tab_names.append("🧠 Microtransformer #2")
        tab_names.append("🤖 LLM-Guided Q&A")
        tab_names.append("📊 Computational Metrics")
        tab_names.append("🧩 Multimodal Enrichment Delta")
        tabs = st.tabs(tab_names)

        # TAB 0: QDWA WEIGHTS
        with tabs[0]:
            st.header("🎯 Query Distillation & Weighted Allocation")
            st.caption("Enter a query about laser-microstructure interaction in multicomponent alloys to see how QDWA allocates relevance weight across the eight domain pillars (Laser Beam Geometry, Thermophysical Properties, Melt Pool Dynamics, Defect Formation, Configurations A–F, Microstructure, Alloy Systems, and Uncertainty).")
            encoder = load_embedding_model()
            ontology = st.session_state.ontology
            if "qdwa_allocator" not in st.session_state:
                st.session_state.qdwa_allocator = init_qdwa_allocator(ontology, encoder)
            qdwa = st.session_state.qdwa_allocator

            qdwa_query = st.text_input(
                "QDWA Query",
                value=st.session_state.get('synced_query', "How does a Gaussian beam profile affect melt pool depth compared to a Flat-Top beam?"),
                key="qdwa_query_input",
            )

            if not qdwa_query.strip():
                st.info("Type a query above to compute QDWA weights.")
            else:
                render_qdwa_tab(qdwa, qdwa_query.strip(), get_metrics_logger())

        # TAB 1: VISUALIZATION
        with tabs[1]:
            st.subheader("Interactive Concept Graph")
            if nx_graph.number_of_nodes() == 0:
                st.warning("No nodes to display.")
            viz_choice = st.session_state.get('viz_backend', 'PyVis (Interactive)')
            theme = THEME_PRESETS.get(st.session_state.get('theme', 'Bright (Default)'), THEME_PRESETS["Bright (Default)"])

            if viz_choice == "PyVis (Interactive)":
                render_graph_pyvis(
                    nx_graph, concept_abstract_map,
                    physics_enabled=st.session_state.get('physics_enabled', True),
                    cmap_name=cmap, top_n_nodes=st.session_state.get('top_n_graph', 0),
                    theme=theme, physics_preset=st.session_state.get('effective_physics', PHYSICS_PRESETS["Stable (Default)"]),
                    show_edge_weights=st.session_state.get('show_edge_weights', False),
                    edge_label_mode=st.session_state.get('edge_label_mode', 'hover'),
                    node_label_size=st.session_state.get('node_label_size') or 12,
                    node_label_position=st.session_state.get('node_label_position') or 'center',
                    node_font_face=st.session_state.get('node_font_face') or 'Inter, Segoe UI, Roboto, sans-serif',
                    edge_label_size=st.session_state.get('edge_label_size') or 10,
                    edge_label_color=st.session_state.get('edge_label_color') or None,
                    edge_label_position=st.session_state.get('edge_label_position') or 'middle',
                    use_abbreviated_labels=st.session_state.get('use_abbreviated_labels', False),
                    max_label_length=st.session_state.get('max_label_length', 15),
                    enable_node_highlight=st.session_state.get('enable_node_highlight', False),
                    show_definitions=st.session_state.get('show_definitions', True),
                    edge_lightness=st.session_state.get('edge_lightness', 0.6),
                    edge_color_mode=st.session_state.get('edge_color_mode', 'theme'),
                    custom_edge_color=st.session_state.get('custom_edge_color', '#AAAAAA'),
                    tooltip_font_size=st.session_state.get('tooltip_font_size', 13),
                    node_legend_font_size=st.session_state.get('node_legend_font_size', 13),
                )
            elif viz_choice == "Plotly 2D":
                render_graph_plotly_2d(nx_graph, concept_abstract_map, cmap_name=cmap, top_n_nodes=st.session_state.get('top_n_graph', 0), theme=theme)
            elif viz_choice == "Plotly 3D":
                render_graph_plotly_3d(nx_graph, concept_abstract_map, cmap_name=cmap, top_n_nodes=st.session_state.get('top_n_graph', 0), theme=theme)
            else:
                render_graph_fallback(nx_graph, concept_abstract_map, theme=theme)

            with st.expander("Graph Metrics"):
                display_metric_dashboard(compute_graph_metrics(nx_graph), theme=theme)
            with st.expander("Domain Hierarchy (Sunburst)"):
                labels, parents, values = build_category_hierarchy(valid_concepts, concept_abstract_map, top_n_per_category=st.session_state.get('top_n_sunburst', 0))
                render_sunburst_chart(labels, parents, values, cmap_name=st.session_state.get('sunburst_cmap', cmap), theme=theme, branchvalues=st.session_state.get('sunburst_branchvalues', 'total'), label_size=st.session_state.get('sunburst_label_size') or 20, width=st.session_state.get('sunburst_width') or 900, height=st.session_state.get('sunburst_height') or 700, show_labels=st.session_state.get('sunburst_show_labels', True), show_values=st.session_state.get('sunburst_show_values', False), hover_info=st.session_state.get('sunburst_hover_info', 'all'), font_family=st.session_state.get('sunburst_font_family', 'Inter, Segoe UI, Roboto, sans-serif'), legend_font_size=st.session_state.get('sunburst_legend_font_size', 12))
            with st.expander("Concept Radar"):
                c_r1, c_r2 = st.columns(2)
                with c_r1:
                    radar_label = st.slider("Label size", 8, 24, 12, key="radar_label_slider")
                with c_r2:
                    radar_font = st.slider("Tick/Legend size", 8, 20, 11, key="radar_font_slider")
                radar_k = st.session_state.get('top_n_radar', 15)
                render_radar_chart(
                    distill_df,
                    top_k=radar_k if radar_k > 0 else 15,
                    cmap_name=st.session_state.get('cmap_name', 'viridis'),
                    theme=theme,
                    label_size=radar_label,
                    font_size=radar_font
                )

        # TAB 2: Distillation
        with tabs[2]:
            st.subheader("Concept Distillation Efficiency")
            display_df = distill_df.head(st.slider("Show Top N", 10, min(200, len(distill_df)), 50, key="distill_top_n"))
            st.dataframe(display_df, width="stretch")
            st.bar_chart(display_df.set_index('concept')[['distillation_efficiency']])

        # TAB 3: Research Directions
        with tabs[3]:
            st.subheader("Top Research Direction Recommendations")
            if not top_scores.empty:
                st.dataframe(top_scores[['concept_u', 'concept_v', 'composite_score', 'gnn_affinity', 'semantic_novelty', 'expected_property_gain', 'feasibility_score']].head(20), width="stretch")

        # TAB 4: Validation
        with tabs[4]:
            st.subheader("Mathematical Validation")
            val_metrics = validate_graph_metrics(nx_graph, valid_concepts)
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Modularity", f"{val_metrics.get('modularity', 0):.3f}")
            col2.metric("Silhouette", f"{val_metrics.get('silhouette_score', 0):.3f}")
            col3.metric("Communities", val_metrics.get('n_communities', 0))
            col4.metric("Significant Edges", val_metrics.get('edge_significant_count', 0))

        # TAB 5: Export
        with tabs[5]:
            st.subheader("Export & Post-Processing")
            if st.button("Generate Markdown Report"):
                report = generate_analysis_report(nx_graph, valid_concepts, concept_abstract_map, top_scores, distill_df, st.session_state.get('burst_df'), st.session_state.get('drift_df'), st.session_state.get('genealogy_df'), st.session_state.get('bridge_df'), st.session_state.get('motifs'), val_metrics, df_filtered)
                st.download_button("📄 Download Report", data=report.encode('utf-8'), file_name="microstructure_report.md", mime="text/markdown")

        # TAB 6: Extra Viz
        with tabs[6]:
            st.subheader("Extra Visualizations")
            render_concept_timeline(df_filtered, valid_concepts, concept_abstract_map, theme=theme)
            render_cooccurrence_heatmap(nx_graph, valid_concepts, concept_abstract_map, theme=theme)

        # TAB 7: Advanced Analytics
        with tabs[7]:
            st.subheader("Advanced Analytics")
            if st.session_state.get('burst_df') is not None:
                st.dataframe(st.session_state.burst_df.head(20), width="stretch")

        # TAB 8 (v6.3): Laser-Processing Configurations (v6.6 display rename)
        with tabs[8]:
            theme = THEME_PRESETS.get(st.session_state.get('theme', 'Bright (Default)'), THEME_PRESETS["Bright (Default)"])
            render_numerical_models_physics_tab(theme=theme)

        # TAB 9 (v6.3): Configuration-Abstract Association (v6.6 display rename)
        with tabs[9]:
            theme = THEME_PRESETS.get(st.session_state.get('theme', 'Bright (Default)'), THEME_PRESETS["Bright (Default)"])
            st.header("Configuration ↔ Abstract Association")
            st.caption(
                "Computes a 6×N cosine similarity matrix between each numerical "
                "configuration's physics text and each loaded abstract's embedding. "
                "Brighter cells = stronger relevance."
            )
            # Build the abstracts list from the analysis_data all_texts cache.
            all_texts = data.get("all_texts", [])
            if isinstance(all_texts, dict):
                abstracts_list = [all_texts.get(i, "") for i in range(max(all_texts.keys()) + 1)] if all_texts else []
            else:
                abstracts_list = list(all_texts)
            if not abstracts_list:
                st.info("No abstracts available — build the concept graph first.")
            else:
                # Cache key incorporates override hash so changes invalidate cache.
                overrides_hash = hashlib.md5(
                    json.dumps(st.session_state.get("model_physics_overrides", {}), sort_keys=True, default=str).encode()
                ).hexdigest()[:8]
                model_names, sim_matrix, top_per_model = associate_configs_with_abstracts(
                    abstracts_list,
                    _embed_model_state_key=overrides_hash,
                )
                render_config_abstract_association(
                    sim_matrix=sim_matrix,
                    model_names=model_names,
                    top_per_model=top_per_model,
                    abstracts=abstracts_list,
                    theme=theme,
                )

        # TAB 10 (v6.3.3): Numerical Model Physics Q&A (MoE-powered)
        with tabs[10]:
            theme = THEME_PRESETS.get(st.session_state.get('theme', 'Bright (Default)'), THEME_PRESETS["Bright (Default)"])
            render_numerical_model_p
