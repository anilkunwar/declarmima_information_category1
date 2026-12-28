#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""customizable_viz — DECLARMIMA enhanced, toggle-controlled visualization modules.

    import customizable_viz as dv
    dv.master_toggle()                 # once, early in main()
    dv.on()                            # True → enhanced, False → original
    dv.visualization_graph(...)        # wrappers fall back to your original code
    dv.med_download(tables, audit)     # whole-tab bundle
"""
from . import (theme, console, exportkit, tab_bundle, graph_engine, graph_network,
               graph_metrics, hierarchy, radar, med_charts, med_network,
               med_qdwa, med_sankey, med_sets, integration)
from .integration import (master_toggle, on,
                          visualization_graph, visualization_metrics,
                          visualization_hierarchy, visualization_radar,
                          visualization_download,
                          med_set_summary, med_primary_chart, med_provenance_network,
                          med_qdwa_shift, med_formula_panel, med_traceability, med_download)

__all__ = [
    "theme", "console", "exportkit", "tab_bundle", "graph_engine", "graph_network",
    "graph_metrics", "hierarchy", "radar", "med_charts", "med_network", "med_qdwa",
    "med_sankey", "med_sets", "integration",
    "master_toggle", "on",
    "visualization_graph", "visualization_metrics", "visualization_hierarchy",
    "visualization_radar", "visualization_download",
    "med_set_summary", "med_primary_chart", "med_provenance_network",
    "med_qdwa_shift", "med_formula_panel", "med_traceability", "med_download",
]
__version__ = "1.0.0"
