import streamlit as st
import os
import json
import pandas as pd
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Concept Graph Explorer",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "graph_datasets"
HTML_FILE = DATA_DIR / "concept_graph_pyvis.html"
CSV_FILE = DATA_DIR / "concept_graph_pyvis.csv"
JSON_FILE = DATA_DIR / "concept_graph_pyvis_meta.json"

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .info-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .metric-card {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

def load_meta_data():
    """Load metadata from JSON file"""
    if JSON_FILE.exists():
        with open(JSON_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None

def load_csv_data():
    """Load concept data from CSV file"""
    if CSV_FILE.exists():
        return pd.read_csv(CSV_FILE)
    return None

def get_html_content():
    """Read HTML file content"""
    if HTML_FILE.exists():
        with open(HTML_FILE, 'r', encoding='utf-8') as f:
            return f.read()
    return None

def modify_html_height(html_content, height):
    """Modify the height in HTML content"""
    if html_content:
        # Replace height in the style
        html_content = html_content.replace(
            'height: 780px',
            f'height: {height}px'
        )
        # Also try to replace in other possible formats
        html_content = html_content.replace(
            'height:780px',
            f'height:{height}px'
        )
    return html_content

def modify_html_width(html_content, width_percent):
    """Modify the width in HTML content"""
    if html_content:
        html_content = html_content.replace(
            'width: 100%',
            f'width: {width_percent}%'
        )
    return html_content

def main():
    # Header
    st.markdown('<div class="main-header">🕸️ Concept Graph Explorer</div>', 
                unsafe_allow_html=True)
    
    # Check if files exist
    if not DATA_DIR.exists():
        st.error(f"❌ Directory not found: {DATA_DIR}")
        st.info("Please create a 'graph_datasets' folder next to app.py and place your files there.")
        return
    
    missing_files = []
    if not HTML_FILE.exists():
        missing_files.append("concept_graph_pyvis.html")
    if not CSV_FILE.exists():
        missing_files.append("concept_graph_pyvis.csv")
    if not JSON_FILE.exists():
        missing_files.append("concept_graph_pyvis_meta.json")
    
    if missing_files:
        st.warning(f"⚠️ Missing files: {', '.join(missing_files)}")
    
    # Load data
    meta_data = load_meta_data()
    csv_data = load_csv_data()
    html_content = get_html_content()
    
    # Sidebar for customization
    with st.sidebar:
        st.header("⚙️ Customization Options")
        
        # Display options
        st.subheader("📐 Display Settings")
        
        height = st.slider(
            "Graph Height (px)",
            min_value=400,
            max_value=1200,
            value=780,
            step=50,
            help="Adjust the height of the graph visualization"
        )
        
        width_percent = st.slider(
            "Graph Width (%)",
            min_value=50,
            max_value=100,
            value=100,
            step=5,
            help="Adjust the width of the graph visualization"
        )
        
        # Show/hide options
        st.subheader("👁️ Visibility Options")
        
        show_header = st.checkbox("Show Header", value=True)
        show_stats = st.checkbox("Show Statistics", value=True)
        show_data_table = st.checkbox("Show Data Table", value=False)
        show_node_selector = st.checkbox("Show Node Selector", value=True)
        
        # Theme options
        st.subheader("🎨 Theme")
        
        theme = st.selectbox(
            "Select Theme",
            options=["Default", "Dark", "Light", "Custom"],
            help="Choose a display theme"
        )
        
        # Filter options
        st.subheader("🔍 Filters")
        
        if csv_data is not None:
            # Get unique groups
            groups = ["All"] + sorted(csv_data['Group'].unique().tolist())
            selected_group = st.selectbox(
                "Filter by Group",
                options=groups
            )
            
            # Get unique types
            types = ["All"] + sorted(csv_data['Type'].unique().tolist())
            selected_type = st.selectbox(
                "Filter by Type",
                options=types
            )
            
            # Degree range filter
            if 'Degree' in csv_data.columns:
                min_degree = int(csv_data['Degree'].min())
                max_degree = int(csv_data['Degree'].max())
                degree_range = st.slider(
                    "Degree Range",
                    min_value=min_degree,
                    max_value=max_degree,
                    value=(min_degree, max_degree)
                )
        
        # Search functionality
        st.subheader("🔎 Search")
        search_term = st.text_input(
            "Search Concepts",
            placeholder="Enter concept name...",
            help="Search for specific concepts in the graph"
        )
        
        # Export options
        st.subheader("📥 Export")
        
        if st.button("Download Current View Settings"):
            settings = {
                "height": height,
                "width_percent": width_percent,
                "theme": theme,
                "show_header": show_header,
                "show_stats": show_stats
            }
            st.download_button(
                label="Download Settings JSON",
                data=json.dumps(settings, indent=2),
                file_name="graph_settings.json",
                mime="application/json"
            )
    
    # Main content area
    if show_header:
        st.markdown("---")
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            if meta_data and 'title' in meta_data:
                st.title(meta_data['title'])
            else:
                st.title("Concept Graph Visualization")
        
        with col2:
            if meta_data and 'meta' in meta_data:
                st.metric("Nodes", meta_data['meta'].get('nodes', 'N/A'))
        
        with col3:
            if meta_data and 'meta' in meta_data:
                st.metric("Edges", meta_data['meta'].get('edges', 'N/A'))
        
        st.markdown("---")
    
    # Statistics section
    if show_stats and csv_data is not None:
        st.markdown('<div class="section-header">📊 Graph Statistics</div>', 
                   unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Concepts", len(csv_data))
        
        with col2:
            if 'Group' in csv_data.columns:
                st.metric("Groups", csv_data['Group'].nunique())
        
        with col3:
            if 'Type' in csv_data.columns:
                st.metric("Types", csv_data['Type'].nunique())
        
        with col4:
            if 'Community' in csv_data.columns:
                st.metric("Communities", csv_data['Community'].nunique())
        
        st.markdown("")
    
    # Tabs for different views
    tab1, tab2, tab3 = st.tabs(["🕸️ Graph View", "📋 Data Table", "ℹ️ About"])
    
    with tab1:
        # Modify HTML based on settings
        if html_content:
            modified_html = html_content
            
            # Apply height modification
            modified_html = modify_html_height(modified_html, height)
            
            # Apply width modification
            modified_html = modify_html_width(modified_html, width_percent)
            
            # Apply theme modifications
            if theme == "Dark":
                modified_html = modified_html.replace(
                    'background-color: #FFFFFF',
                    'background-color: #1a1a1a'
                )
            elif theme == "Light":
                modified_html = modified_html.replace(
                    'background-color: #FFFFFF',
                    'background-color: #f8f9fa'
                )
            
            # Display the graph
            st.components.v1.html(
                modified_html,
                height=height + 100,
                scrolling=True
            )
        else:
            st.error("HTML file not found or could not be loaded.")
    
    with tab2:
        if csv_data is not None:
            st.markdown('<div class="section-header">📋 Concept Data</div>', 
                       unsafe_allow_html=True)
            
            # Apply filters
            filtered_data = csv_data.copy()
            
            # Apply group filter
            if 'selected_group' in locals() and selected_group != "All":
                filtered_data = filtered_data[filtered_data['Group'] == selected_group]
            
            # Apply type filter
            if 'selected_type' in locals() and selected_type != "All":
                filtered_data = filtered_data[filtered_data['Type'] == selected_type]
            
            # Apply degree filter
            if 'degree_range' in locals() and 'Degree' in filtered_data.columns:
                filtered_data = filtered_data[
                    (filtered_data['Degree'] >= degree_range[0]) & 
                    (filtered_data['Degree'] <= degree_range[1])
                ]
            
            # Apply search filter
            if search_term:
                mask = (
                    filtered_data['Concept'].str.contains(search_term, case=False, na=False) |
                    filtered_data['Label'].str.contains(search_term, case=False, na=False)
                )
                filtered_data = filtered_data[mask]
            
            # Display data info
            st.info(f"Showing {len(filtered_data)} of {len(csv_data)} concepts")
            
            # Display dataframe
            st.dataframe(
                filtered_data,
                use_container_width=True,
                height=400
            )
            
            # Download button
            csv = filtered_data.to_csv(index=False)
            st.download_button(
                label="📥 Download Filtered Data",
                data=csv,
                file_name="filtered_concepts.csv",
                mime="text/csv"
            )
            
            # Summary statistics
            if len(filtered_data) > 0:
                st.subheader("Summary Statistics")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Degree Statistics:**")
                    st.write(filtered_data['Degree'].describe())
                
                with col2:
                    if 'Centrality' in filtered_data.columns:
                        st.write("**Centrality Statistics:**")
                        st.write(filtered_data['Centrality'].describe())
        else:
            st.warning("CSV data not available.")
    
    with tab3:
        st.markdown('<div class="section-header">ℹ️ About This Visualization</div>', 
                   unsafe_allow_html=True)
        
        if meta_data:
            st.json(meta_data)
        
        st.markdown("""
        ### Features:
        - **Interactive Graph**: Explore the concept network with zoom, pan, and node selection
        - **Customizable Display**: Adjust height, width, and theme
        - **Data Filtering**: Filter by group, type, and degree
        - **Search**: Find specific concepts quickly
        - **Export**: Download filtered data and settings
        
        ### How to Use:
        1. Use the sidebar to customize the display
        2. Click on nodes in the graph to see details
        3. Use the Data Table tab to explore the raw data
        4. Apply filters to focus on specific concepts
        
        ### Files:
        - `concept_graph_pyvis.html`: Interactive visualization
        - `concept_graph_pyvis.csv`: Concept data
        - `concept_graph_pyvis_meta.json`: Metadata
        """)

if __name__ == "__main__":
    main()
