#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared network engine: layout, centrality, filtering, Plotly 2D/3D, PyVis, tables.

Used by both the Visualization-tab concept graph and the MED provenance network
so styling, filtering and export behave identically in both places.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import exportkit, theme

LAYOUTS = ["Community ring", "Spring", "Kamada–Kawai", "Circular", "Spectral", "Shell"]
CENTRALITIES = ["Degree", "Weighted degree", "PageRank", "Betweenness", "Closeness", "Eigenvector"]


def centrality(G: nx.Graph, metric: str) -> Dict[Any, float]:
    if G.number_of_nodes() == 0:
        return {}
    try:
        if metric == "Degree":
            return dict(G.degree())
        if metric == "Weighted degree":
            return dict(G.degree(weight="weight"))
        if metric == "PageRank":
            return nx.pagerank(G, weight="weight")
        if metric == "Betweenness":
            return nx.betweenness_centrality(G, weight="weight",
                                             k=min(200, G.number_of_nodes()))
        if metric == "Closeness":
            return nx.closeness_centrality(G)
        if metric == "Eigenvector":
            return nx.eigenvector_centrality_numpy(G, weight="weight", max_iter=2000)
    except Exception:
        pass
    return dict(G.degree())


def communities(G: nx.Graph) -> Dict[Any, int]:
    if G.number_of_nodes() == 0:
        return {}
    try:
        from networkx.algorithms import community
        groups = list(community.greedy_modularity_communities(G))
    except Exception:
        groups = [set(c) for c in nx.connected_components(G)] if not G.is_directed() else [set(G.nodes())]
    out: Dict[Any, int] = {}
    for i, grp in enumerate(groups):
        for n in grp:
            out[n] = i
    return out


def layout(G: nx.Graph, name: str, seed: int = 7,
           comms: Optional[Dict[Any, int]] = None, dim: int = 2) -> Dict[Any, np.ndarray]:
    if G.number_of_nodes() == 0:
        return {}
    if name == "Community ring" and comms:
        groups = sorted(set(comms.values()))
        pos: Dict[Any, np.ndarray] = {}
        for gi, g in enumerate(groups):
            members = [n for n in G.nodes() if comms.get(n) == g]
            sub = G.subgraph(members)
            try:
                local = nx.spring_layout(sub, seed=seed + gi, dim=dim,
                                         k=1.4 / max(1, math.sqrt(len(members))))
            except Exception:
                local = {n: np.random.default_rng(seed + gi).uniform(-1, 1, dim) for n in members}
            ang = 2 * math.pi * gi / max(1, len(groups))
            radius = 1.0 if len(groups) > 1 else 0.0
            centre = np.zeros(dim)
            centre[0], centre[1] = radius * math.cos(ang), radius * math.sin(ang)
            scale = 0.42 if len(groups) > 1 else 1.0
            for n, p in local.items():
                pos[n] = centre + scale * np.asarray(p)
        return pos
    try:
        if name == "Spring":
            return nx.spring_layout(G, seed=seed, dim=dim,
                                    k=1.6 / max(1, math.sqrt(G.number_of_nodes())))
        if name == "Kamada–Kawai" and dim == 2:
            return nx.kamada_kawai_layout(G)
        if name == "Circular":
            return nx.circular_layout(G, dim=dim)
        if name == "Spectral" and dim == 2:
            return nx.spectral_layout(G)
        if name == "Shell":
            return nx.shell_layout(G, dim=dim)
    except Exception:
        pass
    return nx.spring_layout(G, seed=seed, dim=dim)


def filter_graph(G: nx.Graph, min_weight_pct: float, top_edges: int,
                 edge_types: Optional[List[str]], hide_isolated: bool,
                 max_nodes: int, rank_metric: str) -> nx.Graph:
    H = G.copy()
    if edge_types:
        drop = [(u, v) for u, v, d in H.edges(data=True)
                if str(d.get("edge_type", "unknown")) not in edge_types]
        H.remove_edges_from(drop)
    weights = [float(d.get("weight", 1.0)) for _, _, d in H.edges(data=True)]
    if weights and min_weight_pct > 0:
        thr = float(np.percentile(weights, min_weight_pct))
        H.remove_edges_from([(u, v) for u, v, d in H.edges(data=True)
                             if float(d.get("weight", 1.0)) < thr])
    if top_edges > 0 and H.number_of_edges() > top_edges:
        keep = sorted(H.edges(data=True), key=lambda e: float(e[2].get("weight", 1.0)),
                      reverse=True)[:top_edges]
        keep_set = {(u, v) for u, v, _ in keep}
        H.remove_edges_from([(u, v) for u, v in H.edges() if (u, v) not in keep_set])
    if hide_isolated:
        H.remove_nodes_from([n for n in list(H.nodes()) if H.degree(n) == 0])
    if max_nodes > 0 and H.number_of_nodes() > max_nodes:
        rank = centrality(H, rank_metric)
        keep = sorted(H.nodes(), key=lambda n: rank.get(n, 0), reverse=True)[:max_nodes]
        H = H.subgraph(keep).copy()
    return H


def node_style(G: nx.Graph, cfg: Dict[str, Any], palette: Dict[str, str],
               categorize, comms: Dict[Any, int]) -> Dict[Any, Dict[str, Any]]:
    rank = centrality(G, cfg["size_metric"])
    vals = np.array(list(rank.values()) or [1.0], dtype=float)
    lo, hi = float(vals.min()), float(vals.max())
    rng = max(hi - lo, 1e-9)
    color_rank = centrality(G, cfg["color_metric"]) if cfg["color_by"] == "Centrality ramp" else {}
    cvals = np.array(list(color_rank.values()) or [1.0], dtype=float)
    clo, chi = float(cvals.min()), float(cvals.max())
    out: Dict[Any, Dict[str, Any]] = {}
    groups = sorted(set(comms.values()))
    for n, d in G.nodes(data=True):
        base = palette.get("Unmapped / general", "#64748B")
        group_label = "—"
        if cfg["color_by"] == "Category / pillar":
            cat = str(categorize(n))
            base = palette.get(cat, palette.get("Unmapped / general", "#64748B"))
            group_label = theme.PILLAR_DISPLAY.get(cat, cat.replace("_", " ").title())
        elif cfg["color_by"] == "Concept type":
            ctype = str(d.get("concept_type", "general"))
            base = palette.get(cfg["type_map"].get(ctype, "Unmapped / general"), "#64748B")
            group_label = ctype
        elif cfg["color_by"] == "Community":
            gi = comms.get(n, 0)
            keys = [k for k in theme.PILLAR_ORDER if k != "Unmapped / general"]
            base = palette.get(keys[gi % len(keys)], "#64748B")
            group_label = f"Community {gi + 1}"
        else:
            t = (color_rank.get(n, 0) - clo) / max(chi - clo, 1e-9)
            base = theme.seq_color(cfg["seq"], t)
            group_label = f"{cfg['color_metric']} {color_rank.get(n, 0):.3g}"
        fill, tcol = theme.readable_pair(theme.tint(base, 0.35, cfg["seed"]))
        size = cfg["node_min"] + (cfg["node_max"] - cfg["node_min"]) * ((rank.get(n, 0) - lo) / rng)
        out[n] = dict(fill=fill, text=tcol, size=float(size) * cfg["size_scale"],
                      group=group_label, rank=float(rank.get(n, 0)),
                      degree=int(G.degree(n)),
                      ctype=str(d.get("concept_type", "general")),
                      definition=str(d.get("definition", "")),
                      community=int(comms.get(n, 0)) + 1)
    return out


def node_table(G: nx.Graph, style: Dict[Any, Dict[str, Any]], categorize,
               concept_abstract_map: Optional[Dict[str, List[int]]] = None) -> pd.DataFrame:
    rows = []
    for n in G.nodes():
        s = style.get(n, {})
        rows.append({
            "Concept": str(n),
            "Label": theme.humanize(str(n)),
            "Group": s.get("group", "—"),
            "Type": s.get("ctype", "general"),
            "Degree": s.get("degree", 0),
            "Centrality": round(s.get("rank", 0.0), 6),
            "Community": s.get("community", 1),
            "Frequency": len((concept_abstract_map or {}).get(n, [])),
            "Definition": s.get("definition", ""),
        })
    df = pd.DataFrame(rows)
    return df.sort_values("Centrality", ascending=False).reset_index(drop=True) if not df.empty else df


def edge_table(G: nx.Graph) -> pd.DataFrame:
    rows = [{"Source": str(u), "Target": str(v),
             "Weight": round(float(d.get("weight", 1.0)), 6),
             "Type": str(d.get("edge_type", "unknown")),
             "Co-occurrence": int(d.get("cooccurrence", 0) or 0),
             "Semantic": round(float(d.get("semantic", 0.0) or 0.0), 4),
             "Inferred": bool(d.get("inferred", False)),
             "Evidence": str(d.get("evidence", ""))}
            for u, v, d in G.edges(data=True)]
    df = pd.DataFrame(rows)
    return df.sort_values("Weight", ascending=False).reset_index(drop=True) if not df.empty else df


def _edge_color(d: Dict[str, Any], cfg: Dict[str, Any], registry: Dict[str, str]) -> str:
    et = str(d.get("edge_type", "unknown"))
    if cfg["edge_color_by"] == "Relationship type":
        base = registry.get(et, "#94A3B8")
    elif cfg["edge_color_by"] == "Provenance":
        base = "#DC2626" if str(d.get("source", "")) == "image" else "#94A3B8"
    else:
        base = cfg["edge_base"]
    return theme.rgba(base, cfg["edge_opacity"])


def plotly_network(G: nx.Graph, cfg: Dict[str, Any], style: Dict[Any, Dict[str, Any]],
                   pos: Dict[Any, np.ndarray], dim: int = 2,
                   edge_registry: Optional[Dict[str, str]] = None) -> go.Figure:
    surface = cfg["surface"]
    s = theme.SURFACES[surface]
    registry = edge_registry or {}
    fig = go.Figure()
    if G.number_of_nodes() == 0:
        return theme.empty_figure("No nodes match the current filters.", surface)

    buckets: Dict[Tuple[str, bool], List] = {}
    for u, v, d in G.edges(data=True):
        key = (_edge_color(d, cfg, registry), bool(d.get("inferred", False))
               or str(d.get("source", "")) == "image")
        buckets.setdefault(key, []).append((u, v, d))
    for (color, dashed), edges in buckets.items():
        xs, ys, zs = [], [], []
        for u, v, _ in edges:
            p, q = pos[u], pos[v]
            xs += [p[0], q[0], None]
            ys += [p[1], q[1], None]
            if dim == 3:
                zs += [p[2], q[2], None]
        common = dict(mode="lines", hoverinfo="skip", showlegend=False,
                      line=dict(color=color, width=cfg["edge_width"],
                                dash="dash" if dashed else "solid"))
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, **common) if dim == 3
                      else go.Scatter(x=xs, y=ys, **common))

    groups: Dict[str, List[Any]] = {}
    for n in G.nodes():
        groups.setdefault(style[n]["group"], []).append(n)
    for gname, nodes in groups.items():
        xs = [pos[n][0] for n in nodes]
        ys = [pos[n][1] for n in nodes]
        zs = [pos[n][2] for n in nodes] if dim == 3 else None
        hover = [
            f"<b>{theme.humanize(str(n))}</b><br>Group: {style[n]['group']}"
            f"<br>Type: {style[n]['ctype']}<br>Degree: {style[n]['degree']}"
            f"<br>{cfg['size_metric']}: {style[n]['rank']:.4g}"
            f"<br>Community: {style[n]['community']}"
            + (f"<br><i>{style[n]['definition'][:180]}…</i>" if style[n]["definition"] else "")
            + "<extra></extra>" for n in nodes
        ]
        marker = dict(size=[style[n]["size"] for n in nodes],
                      color=[style[n]["fill"] for n in nodes],
                      line=dict(width=cfg["node_border"], color=s["bg"]),
                      opacity=cfg["node_opacity"])
        common = dict(mode="markers", name=gname, hovertemplate=hover, marker=marker)
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, **common) if dim == 3
                      else go.Scatter(x=xs, y=ys, **common))

    rank = {n: style[n]["rank"] for n in G.nodes()}
    labelled = sorted(G.nodes(), key=lambda n: rank.get(n, 0), reverse=True)[:cfg["label_top"]]
    if cfg["labels"] != "None" and labelled:
        for n in labelled:
            txt = theme.humanize(str(n))
            if cfg["labels"] == "Acronyms":
                txt = theme.acronym(str(n))
            elif cfg["labels"] == "Truncated" and len(txt) > cfg["label_chars"]:
                txt = txt[:cfg["label_chars"] - 1] + "…"
            ann = dict(x=pos[n][0], y=pos[n][1], text=txt, showarrow=False,
                       yshift=style[n]["size"] * 0.55 + 7,
                       font=dict(size=cfg["font"], color=s["fg"], family=theme.FONT_STACK),
                       bgcolor=theme.rgba(s["panel"], 0.88), bordercolor=s["line"],
                       borderwidth=1, borderpad=2)
            if dim == 3:
                fig.add_trace(go.Scatter3d(
                    x=[pos[n][0]], y=[pos[n][1]], z=[pos[n][2]], mode="text", text=[txt],
                    textfont=dict(size=cfg["font"], color=s["fg"]), hoverinfo="skip",
                    showlegend=False))
            else:
                fig.add_annotation(**ann)

    if dim == 3:
        fig.update_layout(scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False),
                                     zaxis=dict(visible=False), bgcolor=s["bg"]),
                          height=cfg["height"])
    else:
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
        fig.update_layout(height=cfg["height"])
    return theme.apply_theme(fig, surface=surface, font=cfg["font"], title=cfg.get("title"),
                             legend=cfg["legend"], margins=dict(l=8, r=8, t=52, b=8))


def pyvis_html(G: nx.Graph, cfg: Dict[str, Any], style: Dict[Any, Dict[str, Any]],
               edge_registry: Optional[Dict[str, str]] = None) -> str:
    """Render a PyVis interactive network with pinned label font scaling.

    The original implementation let vis.js clamp the user's chosen font size
    back down through its default ``nodes.font.scaling`` range.  This version
    pins ``scaling.min`` / ``scaling.max`` to the slider value, disables the
    zoom-based label hiding, and raises ``maxVisible`` so every node keeps its
    label at any zoom level.  The per-node ``font=dict(...)`` override is
    removed — labels now inherit from the global ``nodes.font`` block where
    the scaling is correctly pinned.
    """
    from pyvis.network import Network
    s = theme.SURFACES[cfg["surface"]]
    net = Network(height=f"{cfg['height']}px", width="100%", bgcolor=s["bg"],
                  font_color=s["fg"], notebook=False, cdn_resources="remote",
                  directed=G.is_directed(), select_menu=True)

    seed = int(cfg.get("seed", 7))
    label_min = max(8, int(cfg["font"]) - 4)   # never shrink below readable
    label_max = int(cfg["font"])               # honor the slider exactly

    net.set_options(json.dumps({
        "layout": {
            "randomSeed": seed,
            "improvedLayout": True
        },
        "physics": {
            "enabled": True,
            "solver": "barnesHut",
            "barnesHut": {
                "gravitationalConstant": -2600,
                "centralGravity": 0.24,
                "springLength": 155,
                "springConstant": 0.045,
                "damping": 0.88,
                "avoidOverlap": 0.35
            },
            "minVelocity": 0.75,
            "maxVelocity": 18,
            "timestep": 0.5,
            "adaptiveTimestep": True,
            "stabilization": {
                "enabled": True,
                "iterations": 1200,
                "updateInterval": 50,
                "onlyDynamicEdges": False,
                "fit": True
            }
        },
        "interaction": {
            "hover": True,
            "navigationButtons": True,
            "keyboard": {"enabled": True, "speed": {"x": 10, "y": 10, "zoom": 0.02}},
            "dragNodes": True,
            "dragView": True,
            "zoomView": True,
            "multiselect": True,
            "tooltipDelay": 120,
            "hideEdgesOnDrag": True
        },
        "nodes": {
            "chosen": True,
            "scaling": {"min": 9, "max": 42},
            "shadow": {"enabled": True, "size": 7, "x": 2, "y": 2},
            # >>> FIX: pin label font scaling to the slider value <<<
            "font": {
                "size": label_max,
                "face": theme.FONT_STACK,
                "color": s["fg"],
                "strokeWidth": 3,
                "strokeColor": s["bg"],
                "scaling": {
                    "min": label_min,
                    "max": label_max,
                    "labelEnabled": True,
                    "drawThreshold": 0,     # always draw labels (no zoom hiding)
                    "maxVisible": 1000      # raise cap so 160 nodes all label
                }
            }
        },
        "edges": {
            "smooth": {"enabled": True, "type": "dynamic", "roundness": 0.18},
            "selectionWidth": 2,
            "hoverWidth": 1.8
        }
    }))

    rank = {n: style[n]["rank"] for n in G.nodes()}
    # Label every node when the slider is large; otherwise keep the top-N cap.
    if cfg["labels"] == "None":
        labelled = set()
    elif label_max >= int(cfg.get("font", 13)):
        labelled = set(G.nodes())
    else:
        labelled = set(sorted(G.nodes(), key=lambda n: rank.get(n, 0),
                              reverse=True)[:cfg["label_top"]])

    for n in G.nodes():
        stl = style[n]
        label = theme.humanize(str(n))
        if cfg["labels"] == "Acronyms":
            label = theme.acronym(str(n))
        elif cfg["labels"] == "Truncated" and len(label) > cfg["label_chars"]:
            label = label[:cfg["label_chars"] - 1] + "…"
        tip = (f"<div style='font-family:{theme.FONT_STACK};max-width:320px'>"
               f"<b style='color:{s['accent']}'>{theme.humanize(str(n))}</b><br>"
               f"Group: {stl['group']}<br>Type: {stl['ctype']}<br>"
               f"Degree: {stl['degree']}<br>{cfg['size_metric']}: {stl['rank']:.4g}<br>"
               f"Community: {stl['community']}"
               + (f"<br><i>{stl['definition'][:220]}</i>" if stl["definition"] else "")
               + "</div>")
        # Font is now inherited from the global nodes.font block above —
        # the per-node font=dict(...) override has been removed so it no
        # longer fights the pinned scaling range.
        net.add_node(str(n), label=label if n in labelled else " ",
                     title=tip, size=stl["size"], shape="dot",
                     color=dict(background=stl["fill"], border=s["bg"],
                                highlight=dict(background=s["accent"], border=s["fg"])),
                     borderWidth=1.5)

    registry = edge_registry or {}
    for u, v, d in G.edges(data=True):
        et = str(d.get("edge_type", "unknown"))
        dashed = bool(d.get("inferred", False)) or str(d.get("source", "")) == "image"
        net.add_edge(str(u), str(v), value=float(d.get("weight", 1.0)),
                     color=_edge_color(d, cfg, registry), dashes=dashed,
                     title=f"{et} · weight {float(d.get('weight', 1.0)):.3f}"
                           + (f"<br>{d.get('evidence', '')}" if d.get("evidence") else ""))

    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False, encoding="utf-8")
    path = tmp.name
    tmp.close()
    net.write_html(path, notebook=False)
    with open(path, "r", encoding="utf-8") as fh:
        html = fh.read()
    os.unlink(path)

    # Stop the force simulation immediately after the initial stabilization.
    # Nodes remain draggable; dragging does not restart the global physics.
    freeze_script = r"""
<script>
(function () {
    function freezeSettledNetwork() {
        if (typeof network === "undefined" || !network || network.__dvFreezeBound) return;
        network.__dvFreezeBound = true;
        network.on("stabilizationIterationsDone", function () {
            network.setOptions({physics: {enabled: false}});
            network.fit({animation: {duration: 450, easingFunction: "easeInOutQuad"}});
        });
    }
    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", freezeSettledNetwork, {once: true});
    } else {
        freezeSettledNetwork();
    }
    var attempts = 0;
    var retry = setInterval(function () {
        attempts += 1;
        freezeSettledNetwork();
        if ((typeof network !== "undefined" && network && network.__dvFreezeBound) || attempts >= 40) {
            clearInterval(retry);
        }
    }, 100);
})();
</script>
"""
    if "</body>" in html:
        html = html.replace("</body>", freeze_script + "\n</body>", 1)
    else:
        html += freeze_script
    return html


def arc_diagram(G: nx.Graph, cfg: Dict[str, Any], style: Dict[Any, Dict[str, Any]],
                edge_registry: Optional[Dict[str, str]] = None) -> go.Figure:
    """Chord alternative: nodes on a line, edges as arcs above it."""
    surface = cfg["surface"]
    s = theme.SURFACES[surface]
    order = sorted(G.nodes(), key=lambda n: (style[n]["community"], -style[n]["rank"]))
    x = {n: i for i, n in enumerate(order)}
    fig = go.Figure()
    registry = edge_registry or {}
    t = np.linspace(0, np.pi, 48)
    for u, v, d in G.edges(data=True):
        if u not in x or v not in x:
            continue
        x0, x1 = x[u], x[v]
        span = abs(x1 - x0)
        cx, r = (x0 + x1) / 2.0, span / 2.0
        fig.add_trace(go.Scatter(
            x=cx + r * np.cos(t), y=r * np.sin(t) * 0.55, mode="lines",
            line=dict(color=_edge_color(d, cfg, registry),
                      width=max(0.6, cfg["edge_width"] * min(3.0, float(d.get("weight", 1.0)))),
                      shape="spline"),
            hoverinfo="text",
            text=f"{theme.humanize(str(u))} ↔ {theme.humanize(str(v))}"
                 f"<br>{d.get('edge_type', 'unknown')} · {float(d.get('weight', 1.0)):.3f}",
            showlegend=False))
    fig.add_trace(go.Scatter(
        x=[x[n] for n in order], y=[0] * len(order), mode="markers+text",
        marker=dict(size=[style[n]["size"] for n in order],
                    color=[style[n]["fill"] for n in order],
                    line=dict(width=1.2, color=s["bg"])),
        text=[theme.acronym(str(n)) for n in order], textposition="bottom center",
        textfont=dict(size=cfg["font"] - 1, color=s["fg"]),
        hovertext=[f"<b>{theme.humanize(str(n))}</b><br>{style[n]['group']}"
                   f"<br>{cfg['size_metric']}: {style[n]['rank']:.4g}" for n in order],
        hoverinfo="text", showlegend=False))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return theme.apply_theme(fig, surface=surface, font=cfg["font"],
                             title=cfg.get("title"), height=cfg["height"], legend=False)
