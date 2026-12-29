import streamlit as st
import streamlit.components.v1 as components
import re
import json
import pandas as pd
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="MED Provenance Network Explorer",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Paths — now pointing at the med_network exports
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "graph_datasets"
HTML_FILE = DATA_DIR / "med_network.html"
CSV_FILE = DATA_DIR / "med_network.csv"
JSON_CANDIDATES = [
    DATA_DIR / "med_network_meta.json",
    DATA_DIR / "med_network.json",
]

# Custom CSS
st.markdown("""
<style>
    .main-header { font-size: 2.5rem; font-weight: bold; color: #1f77b4; margin-bottom: 1rem; }
    .section-header { font-size: 1.5rem; font-weight: bold; color: #2c3e50; margin-top: 2rem; margin-bottom: 1rem; }
    .info-box { background-color: #f0f2f6; padding: 1rem; border-radius: 0.5rem; border-left: 4px solid #1f77b4; }
</style>
""", unsafe_allow_html=True)


def load_meta_data():
    """Load optional metadata JSON (med_network exports may not include one)."""
    for p in JSON_CANDIDATES:
        if p.exists():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return None
    return None


def load_csv_data():
    """Load the med_network edge table (Source/Target/Provenance/Confidence/...)."""
    if CSV_FILE.exists():
        df = pd.read_csv(CSV_FILE)
        if "Confidence" in df.columns:
            df["Confidence"] = pd.to_numeric(df["Confidence"], errors="coerce")
        return df
    return None


def get_html_content():
    if HTML_FILE.exists():
        with open(HTML_FILE, "r", encoding="utf-8") as f:
            return f.read()
    return None


def detect_schema(df):
    """med_network.csv is an EDGE table; keep a legacy node-table fallback."""
    if df is None:
        return "none"
    cols = set(df.columns)
    if {"Source", "Target"} <= cols:
        return "edges"
    if "Concept" in cols:
        return "nodes"
    return "unknown"


def modify_html_height(html_content, height):
    """Plotly exports store height in the div style AND the layout JSON."""
    if not html_content:
        return html_content
    # CSS: height:700px / height: 780px (pyvis or plotly div)
    html_content = re.sub(r'(height\s*:\s*)\d+(?:\.\d+)?px',
                          rf'\g<1>{height}px', html_content)
    # Plotly layout JSON: "height": 700
    html_content = re.sub(r'("height"\s*:\s*)\d+(?:\.\d+)?',
                          rf'\g<1>{height}', html_content)
    # Plotly default div style height:100%
    html_content = re.sub(r'(class="plotly-graph-div"[^>]*?height\s*:\s*)100%',
                          rf'\g<1>{height}px', html_content)
    return html_content


def modify_html_width(html_content, width_percent):
    if not html_content:
        return html_content
    html_content = html_content.replace('width: 100%', f'width: {width_percent}%')
    html_content = html_content.replace('width:100%', f'width:{width_percent}%')
    return html_content


def apply_html_theme(html_content, theme_name, custom_bg="#111827", custom_fg="#F9FAFB"):
    """Re-theme a Plotly HTML export via Plotly.relayout (pyvis fallback kept)."""
    presets = {
        "Dark":   ("#0f172a", "#e2e8f0"),
        "Light":  ("#f8f9fa", "#1e293b"),
        "Custom": (custom_bg, custom_fg),
    }
    if not html_content or theme_name not in presets:
        return html_content
    bg, fg = presets[theme_name]

    # pyvis-style fallback
    html_content = html_content.replace('background-color: #FFFFFF',
                                        f'background-color: {bg}')
    # Plotly restyle after the figure is created
    script = f"""
<script>
(function() {{
  function restyle() {{
    document.body.style.background = '{bg}';
    var gds = document.querySelectorAll('.plotly-graph-div');
    if (window.Plotly && gds.length) {{
      gds.forEach(function(gd) {{
        try {{
          Plotly.relayout(gd, {{
            'paper_bgcolor': '{bg}', 'plot_bgcolor': '{bg}', 'font.color': '{fg}'
          }});
        }} catch (e) {{}}
      }});
    }}
  }}
  if (document.readyState === 'complete') restyle();
  else window.addEventListener('load', restyle);
}})();
</script>
"""
    if '</body>' in html_content:
        html_content = html_content.replace('</body>', script + '</body>')
    else:
        html_content += script
    return html_content


def filter_dataframe(df, schema, selected_provenance, selected_figure,
                     conf_range, selected_group, selected_type, degree_range,
                     search_term):
    out = df.copy()
    if schema == "edges":
        if "Provenance" in out.columns and selected_provenance != "All":
            out = out[out["Provenance"].astype(str) == selected_provenance]
        if "Figure" in out.columns and selected_figure != "All":
            out = out[out["Figure"].astype(str) == selected_figure]
        if conf_range is not None and "Confidence" in out.columns:
            out = out[(out["Confidence"] >= conf_range[0]) &
                      (out["Confidence"] <= conf_range[1])]
        if search_term:
            mask = False
            for col in ("Source", "Target", "Evidence"):
                if col in out.columns:
                    mask = mask | out[col].astype(str).str.contains(
                        search_term, case=False, na=False)
            out = out[mask]
    elif schema == "nodes":
        if "Group" in out.columns and selected_group != "All":
            out = out[out["Group"] == selected_group]
        if "Type" in out.columns and selected_type != "All":
            out = out[out["Type"] == selected_type]
        if degree_range is not None and "Degree" in out.columns:
            out = out[(out["Degree"] >= degree_range[0]) &
                      (out["Degree"] <= degree_range[1])]
        if search_term:
            mask = False
            for col in ("Concept", "Label"):
                if col in out.columns:
                    mask = mask | out[col].astype(str).str.contains(
                        search_term, case=False, na=False)
            out = out[mask]
    elif search_term:
        mask = False
        for col in out.columns:
            mask = mask | out[col].astype(str).str.contains(
                search_term, case=False, na=False)
        out = out[mask]
    return out


def render_filtered_preview(df, height):
    """Rebuild a small live network from the filtered edge rows."""
    try:
        import networkx as nx
        import plotly.graph_objects as go
    except ImportError:
        st.info("Install `networkx` and `plotly` to enable the filtered preview.")
        return
    G = nx.DiGraph()
    for _, r in df.iterrows():
        s, t = str(r.get("Source", "")), str(r.get("Target", ""))
        if not s or not t:
            continue
        prov = str(r.get("Provenance", "text")).lower()
        try:
            conf = float(r.get("Confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        G.add_edge(s, t, source=prov, confidence=conf)
    if G.number_of_nodes() == 0:
        st.info("No edges remain after filtering.")
        return
    pos = nx.spring_layout(G, seed=7, k=1.1)
    fig = go.Figure()
    for kind, color, dash, width, name in [
        ("text", "#94A3B8", "solid", 1.2, "Text graph links"),
        ("image", "#DC2626", "dash", 2.8, "Image-grounded links"),
    ]:
        xs, ys = [], []
        for u, v, d in G.edges(data=True):
            if d.get("source") == kind:
                xs += [pos[u][0], pos[v][0], None]
                ys += [pos[u][1], pos[v][1], None]
        if xs:
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=name,
                                     line=dict(color=color, width=width, dash=dash),
                                     hoverinfo="skip"))
    nodes = list(G.nodes())
    deg = dict(G.degree())
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes],
        mode="markers+text", text=nodes, textposition="top center",
        textfont=dict(size=9), name="Concepts",
        marker=dict(size=[14 + 4 * deg.get(n, 0) for n in nodes],
                    color="#3B82F6", line=dict(width=1, color="white")),
        hovertemplate="%{text}<extra></extra>"))
    fig.update_layout(height=height, showlegend=True,
                      xaxis_visible=False, yaxis_visible=False,
                      margin=dict(l=10, r=10, t=40, b=10),
                      title="Filtered provenance network (rebuilt from CSV)")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Dashed red links are image-grounded hypotheses, not established causal laws.")


def main():
    st.markdown('<div class="main-header">🕸️ MED Provenance Network Explorer</div>',
                unsafe_allow_html=True)

    if not DATA_DIR.exists():
        st.error(f"❌ Directory not found: {DATA_DIR}")
        st.info("Create a 'graph_datasets' folder next to this app and place "
                "`med_network.html` and `med_network.csv` there.")
        return

    missing = [p.name for p in (HTML_FILE, CSV_FILE) if not p.exists()]
    if missing:
        st.warning(f"⚠️ Missing files: {', '.join(missing)}")

    meta_data = load_meta_data()
    csv_data = load_csv_data()
    html_content = get_html_content()
    schema = detect_schema(csv_data)

    # Derived node/edge counts (meta JSON is optional for med_network exports)
    meta_block = meta_data.get("meta", meta_data) if isinstance(meta_data, dict) else {}
    n_edges = meta_block.get("edges")
    n_nodes = meta_block.get("nodes")
    if schema == "edges":
        if n_edges is None:
            n_edges = len(csv_data)
        if n_nodes is None:
            n_nodes = len(set(csv_data["Source"].astype(str)) |
                          set(csv_data["Target"].astype(str)))

    # Filter defaults (defined for every branch)
    selected_provenance = selected_figure = selected_group = selected_type = "All"
    conf_range = degree_range = None
    custom_bg, custom_fg = "#111827", "#F9FAFB"

    with st.sidebar:
        st.header("⚙️ Customization Options")

        st.subheader("📐 Display Settings")
        height = st.slider("Graph Height (px)", 400, 1200, 700, 20,
                           help="Adjust the height of the graph visualization")
        width_percent = st.slider("Graph Width (%)", 50, 100, 100, 5)

        st.subheader("👁️ Visibility Options")
        show_header = st.checkbox("Show Header", value=True)
        show_stats = st.checkbox("Show Statistics", value=True)
        show_preview = st.checkbox("Show filtered network preview (rebuilt from CSV)",
                                   value=False)

        st.subheader("🎨 Theme")
        theme = st.selectbox("Select Theme", ["Default", "Dark", "Light", "Custom"])
        if theme == "Custom":
            custom_bg = st.color_picker("Background", "#111827")
            custom_fg = st.color_picker("Font color", "#F9FAFB")

        st.subheader("🔍 Filters")
        if schema == "edges":
            if "Provenance" in csv_data.columns:
                provs = sorted(csv_data["Provenance"].dropna().astype(str).unique())
                selected_provenance = st.selectbox("Filter by Provenance",
                                                   ["All"] + provs)
            if "Figure" in csv_data.columns:
                figs = sorted(f for f in csv_data["Figure"].dropna().astype(str).unique()
                              if f.strip())
                if figs:
                    selected_figure = st.selectbox("Filter by Figure", ["All"] + figs)
            if "Confidence" in csv_data.columns:
                cmin = float(csv_data["Confidence"].min())
                cmax = float(csv_data["Confidence"].max())
                if pd.notna(cmin) and pd.notna(cmax) and cmax > cmin:
                    step = max(0.001, round((cmax - cmin) / 100, 3))
                    conf_range = st.slider("Link confidence range", cmin, cmax,
                                           (cmin, cmax), step=step)
                else:
                    st.caption(f"Confidence fixed at {cmin:.2f}")
        elif schema == "nodes":
            if "Group" in csv_data.columns:
                selected_group = st.selectbox(
                    "Filter by Group",
                    ["All"] + sorted(csv_data["Group"].dropna().unique().tolist()))
            if "Type" in csv_data.columns:
                selected_type = st.selectbox(
                    "Filter by Type",
                    ["All"] + sorted(csv_data["Type"].dropna().unique().tolist()))
            if "Degree" in csv_data.columns:
                dmin, dmax = int(csv_data["Degree"].min()), int(csv_data["Degree"].max())
                if dmax > dmin:
                    degree_range = st.slider("Degree Range", dmin, dmax, (dmin, dmax))

        st.subheader("🔎 Search")
        search_term = st.text_input(
            "Search", placeholder="Concept, source/target or evidence text...",
            help="Searches Source, Target and Evidence columns")

        st.subheader("📥 Export")
        settings = {
            "height": height, "width_percent": width_percent, "theme": theme,
            "show_header": show_header, "show_stats": show_stats,
            "provenance": selected_provenance, "figure": selected_figure,
            "confidence_range": conf_range, "search": search_term,
        }
        st.download_button("Download View Settings JSON",
                           data=json.dumps(settings, indent=2),
                           file_name="med_network_settings.json",
                           mime="application/json")

    if show_header:
        st.markdown("---")
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            title = meta_block.get("title") if isinstance(meta_block, dict) else None
            st.title(title or "MED · Provenance Network")
        with col2:
            st.metric("Nodes", n_nodes if n_nodes is not None else "N/A")
        with col3:
            st.metric("Edges", n_edges if n_edges is not None else "N/A")
        st.markdown("---")

    filtered_data = None
    if csv_data is not None:
        filtered_data = filter_dataframe(
            csv_data, schema, selected_provenance, selected_figure, conf_range,
            selected_group, selected_type, degree_range, search_term)

    if show_stats and csv_data is not None:
        st.markdown('<div class="section-header">📊 Network Statistics</div>',
                    unsafe_allow_html=True)
        col1, col2, col3, col4 = st.columns(4)
        if schema == "edges":
            prov = csv_data.get("Provenance", pd.Series(dtype=str)).astype(str).str.lower()
            with col1:
                st.metric("Total Links", len(csv_data))
            with col2:
                st.metric("Unique Concepts", n_nodes)
            with col3:
                st.metric("Image-grounded Links", int((prov == "image").sum()))
            with col4:
                st.metric("Text Graph Links", int((prov == "text").sum()))
        else:
            with col1:
                st.metric("Total Rows", len(csv_data))
            with col2:
                st.metric("Groups", csv_data["Group"].nunique()
                          if "Group" in csv_data.columns else "N/A")
            with col3:
                st.metric("Types", csv_data["Type"].nunique()
                          if "Type" in csv_data.columns else "N/A")
            with col4:
                st.metric("Communities", csv_data["Community"].nunique()
                          if "Community" in csv_data.columns else "N/A")
        st.markdown("")

    tab1, tab2, tab3 = st.tabs(["🕸️ Graph View", "📋 Data Table", "ℹ️ About"])

    with tab1:
        if html_content:
            modified_html = modify_html_height(html_content, height)
            modified_html = modify_html_width(modified_html, width_percent)
            modified_html = apply_html_theme(modified_html, theme, custom_bg, custom_fg)
            components.html(modified_html, height=height + 100, scrolling=True)
        else:
            st.error(f"HTML file not found: {HTML_FILE}")

        if show_preview:
            st.markdown("---")
            if schema == "edges" and filtered_data is not None:
                st.info(f"Preview rebuilt from {len(filtered_data)} of "
                        f"{len(csv_data)} filtered links (the static HTML above "
                        "is the original export and does not respond to filters).")
                render_filtered_preview(filtered_data, height)
            else:
                st.info("The filtered preview requires the med_network edge table "
                        "(Source/Target columns).")

    with tab2:
        if filtered_data is not None:
            st.markdown('<div class="section-header">📋 Relationship Data</div>',
                        unsafe_allow_html=True)
            st.info(f"Showing {len(filtered_data)} of {len(csv_data)} rows")
            st.dataframe(filtered_data, use_container_width=True, height=400)
            st.download_button("📥 Download Filtered Data",
                               data=filtered_data.to_csv(index=False),
                               file_name="filtered_med_network.csv",
                               mime="text/csv")
            if len(filtered_data) > 0:
                st.subheader("Summary Statistics")
                col1, col2 = st.columns(2)
                with col1:
                    if "Confidence" in filtered_data.columns:
                        st.write("**Confidence Statistics:**")
                        st.write(filtered_data["Confidence"].describe())
                    elif "Degree" in filtered_data.columns:
                        st.write("**Degree Statistics:**")
                        st.write(filtered_data["Degree"].describe())
                with col2:
                    if "Provenance" in filtered_data.columns:
                        st.write("**Links by Provenance:**")
                        st.write(filtered_data["Provenance"].value_counts())
                    elif "Centrality" in filtered_data.columns:
                        st.write("**Centrality Statistics:**")
                        st.write(filtered_data["Centrality"].describe())
        else:
            st.warning(f"CSV data not available: {CSV_FILE}")

    with tab3:
        st.markdown('<div class="section-header">ℹ️ About This Visualization</div>',
                    unsafe_allow_html=True)
        if meta_data:
            st.json(meta_data)
        else:
            st.caption("No metadata JSON found (optional for med_network exports).")
        st.markdown("""
        ### Provenance semantics
        - **Grey solid links** — text-graph relationships.
        - **Dashed red links** — image-grounded or user-entered relationship
          *hypotheses*; they are not automatically established causal laws.
        - **Confidence** — VLM/evidence weight, not a calibrated probability.

        ### Files (in `graph_datasets/`)
        - `med_network.html`: interactive provenance network (Plotly export)
        - `med_network.csv`: edge table — Source, Target, Provenance, Confidence, Figure, Evidence
        - `med_network_meta.json` *(optional)*: node/edge counts and render config

        ### How to Use
        1. Customize height/width/theme in the sidebar (applied to the static export).
        2. Filter by Provenance, Figure or Confidence, and search Source/Target/Evidence.
        3. Enable **filtered network preview** to see a live graph rebuilt from the filtered rows.
        4. Download the filtered edge table or the current view settings.
        """)


if __name__ == "__main__":
    main()
