#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Drop-in integration layer.

Every wrapper follows the same contract:
    modules ON  → enhanced renderer from this package
    modules OFF → the host application's ORIGINAL callable, untouched.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import networkx as nx
import pandas as pd
import streamlit as st

from . import (console, exportkit, graph_metrics, graph_network, hierarchy,
               med_charts, med_network, med_qdwa, med_sankey, med_sets, radar,
               tab_bundle, theme)

VIS_TAB = "visualization"
MED_TAB = "med"


def master_toggle(where: str = "sidebar") -> bool:
    """Render the master switch. Call once, early in main()."""
    console.seed_globals()
    box = st.sidebar if where == "sidebar" else st
    box.markdown("---")
    box.markdown("### 🧩 Visualization modules")
    enabled = box.toggle("Use enhanced visualization modules",
                         key="dv_use_modules",
                         help="ON = modular, export-ready charts with live consoles. "
                              "OFF = the application's original in-file visualizations.")
    if enabled:
        with box.expander("Module defaults (apply to every chart)", expanded=False):
            st.selectbox("Surface", theme.SURFACE_NAMES, key="dv_surface")
            st.selectbox("Palette", theme.PALETTE_NAMES, key="dv_palette")
            st.select_slider("Export DPI", [150, 200, 300, 400, 600], key="dv_dpi")
            st.toggle("Offline HTML exports (embed Plotly.js)", key="dv_html_offline")
            st.number_input("Layout seed", 0, 99999, key="dv_seed")
        box.caption("Every enhanced figure has its own export bar; each tab has a "
                    "full-bundle download at the bottom.")
    else:
        box.caption("Original renderers active. Tab bundles still export tables + audit JSON.")
    console.inject_css()
    return bool(enabled)


def on() -> bool:
    return console.on()


# --------------------------------------------------------- Visualization tab
def visualization_graph(nx_graph, concept_abstract_map, categorize,
                        legacy: Callable, legacy_kwargs: Dict[str, Any],
                        edge_registry: Optional[Dict[str, str]] = None) -> None:
    if on():
        graph_network.render(nx_graph, concept_abstract_map, categorize, edge_registry)
    else:
        legacy(**legacy_kwargs)


def visualization_metrics(nx_graph, legacy: Callable, legacy_args: Dict[str, Any],
                          concept_abstract_map=None) -> Dict[str, Any]:
    if on():
        return graph_metrics.render(nx_graph, concept_abstract_map)
    legacy(**legacy_args)
    return {}


def visualization_hierarchy(labels, parents, values, categorize,
                            legacy: Callable, legacy_kwargs: Dict[str, Any]) -> None:
    if on():
        hierarchy.render(labels, parents, values, categorize)
    else:
        legacy(labels, parents, values, **legacy_kwargs)


def visualization_radar(distill_df, legacy: Callable, legacy_kwargs: Dict[str, Any]) -> None:
    if on():
        radar.render(distill_df)
    else:
        legacy(distill_df, **legacy_kwargs)


def visualization_download(tables: Dict[str, pd.DataFrame], audit: Dict[str, Any]) -> None:
    tab_bundle.download_panel(VIS_TAB, "Visualization", tables, audit, key_prefix="dv_vis_tab")


# ------------------------------------------------------------------- MED tab
def med_set_summary(text_only: List[str], validated: List[str], enrichment: List[str],
                    delta_df: Optional[pd.DataFrame] = None) -> None:
    if on():
        med_sets.render(text_only, validated, enrichment, delta_df)


def med_primary_chart(concepts, relationships, prefs, chart_type, pillar_of,
                      legacy: Callable, nx_graph=None, categorize=None) -> None:
    if on():
        med_charts.render(concepts, relationships, prefs, chart_type, pillar_of,
                          nx_graph, categorize)
    else:
        legacy(concepts, relationships, prefs, nx_graph)


def med_provenance_network(concepts, relationships, nx_graph,
                           legacy: Optional[Callable] = None) -> None:
    if on():
        med_network.render(concepts, relationships, nx_graph)
    elif legacy is not None:
        legacy()


def med_qdwa_shift(qdf, audit, prefs, legacy: Optional[Callable] = None) -> None:
    if on():
        med_qdwa.render(qdf, audit, prefs)
    elif legacy is not None:
        legacy()


def med_formula_panel(legacy: Callable) -> None:
    if on():
        med_qdwa.formula_panel()
    else:
        legacy()


def med_traceability(visual_rows, visual_keys, pillar_of, figure_overrides,
                     legacy: Optional[Callable] = None):
    if on():
        return med_sankey.render(visual_rows, visual_keys, pillar_of, figure_overrides)
    if legacy is not None:
        return legacy()
    return None


def med_download(tables: Dict[str, pd.DataFrame], audit: Dict[str, Any]) -> None:
    tab_bundle.download_panel(MED_TAB, "Multimodal Enrichment Delta", tables, audit,
                              key_prefix="dv_med_tab")
