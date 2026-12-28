# Modular Approach for Code Visualization (The base code is the code 5j in the Integrated Reasoning directory)

[![meaningtowords](https://img.shields.io/badge/lasermuconcepts-v6-brown)](https://laser-microstructure-concept-graph-text-vision-based-reasoning6.streamlit.app/) (Meaningful concepts extracted after image only uploading in image section, Prompt engineering change on r5f but fails to infer even on the microstructural part, Limitation- the app only reads and infers only the microstructure related image, Multimodal Enrichment Delta, MED > 0 , reads generic image, laser processing parameters in Configs. more realisitc, customization on MED figures, powder processing more chanllenging than solid film, VLM similarity heatmap  fully  computed if schematic figures contain   per-configuration evidence and not computed if schematic figures contain no per-configuration evidence, multimodal qwen4:35b performing the role of LLM and VLM,1,048,576 tokens (1M tokens)  json files - gt, customization of the bar diagram in qdwa, specific knowledge and text-image based query, laser-material interaction mechanism study)

# DECLARMIMA v7.6 — customizable_viz integration

## Folder layout

Keep the application and package folder together:

```text
your_app/
├── laser_microstructure_concept_graph_text_vision_based_reasoning_r6.py
└── customizable_viz/
    ├── __init__.py
    ├── theme.py
    ├── console.py
    ├── exportkit.py
    ├── tab_bundle.py
    ├── graph_engine.py
    ├── graph_network.py
    ├── graph_metrics.py
    ├── hierarchy.py
    ├── radar.py
    ├── med_charts.py
    ├── med_network.py
    ├── med_qdwa.py
    ├── med_sankey.py
    ├── med_sets.py
    └── integration.py
```

## Install

The visualization package uses Streamlit, Plotly, NetworkX, NumPy and pandas.
Kaleido enables PNG/SVG exports. Matplotlib is used for colour maps.

```bash
pip install streamlit plotly networkx numpy pandas matplotlib kaleido
```

The host application has additional scientific/ML dependencies (for example
PyTorch, scikit-learn, SciPy, sentence-transformers, PyVis and Pillow). Retain
the versions and dependencies already required by your working v7.6 environment.

## Run

```bash
streamlit run laser_microstructure_concept_graph_text_vision_based_reasoning_r6.py
```

## Behaviour

- The **Visualization modules** toggle is placed in the sidebar immediately
  after `init_widget_defaults()`.
- **OFF** uses the original in-file renderers for the graph, metrics, hierarchy,
  radar, MED primary chart, network, QDWA chart, formula panel and Sankey.
- **ON** uses the `customizable_viz` modules and their chart consoles.
- The Visualization and MED tabs expose table/audit bundle downloads in either
  mode. Enhanced figures additionally expose individual HTML/CSV/metadata and,
  when Kaleido is available, PNG/SVG exports.
- Relative imports inside the package are retained; the package directory name
  is `customizable_viz`.

The main script and all 16 package modules passed Python syntax compilation.
A full Streamlit runtime test was not possible in this build environment because
Streamlit and the host application's scientific/ML dependencies are not
installed here. Run it in the same environment in which v7.6 currently works.
