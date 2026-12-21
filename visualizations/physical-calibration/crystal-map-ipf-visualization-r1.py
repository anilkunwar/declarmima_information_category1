import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from orix import data, plot
from orix.vector import Vector3d

# 1. Page Configuration
st.set_page_config(page_title="Orix Crystal Map & IPF Viewer", layout="wide")

st.title("🔬 Orix Crystal Map & IPF Viewer")
st.markdown("""
This Streamlit app demonstrates how to load, visualize, and display **Inverse Pole Figure (IPF)** 
colored crystal maps using the [`orix`](https://orix.readthedocs.io/) library.
""")

# 2. Cache the data loading to avoid re-downloading on every Streamlit rerun
@st.cache_resource
def load_data():
    with st.spinner("Loading or downloading sample data (SDSS Ferrite/Austenite)..."):
        # allow_download=True is required for the built-in sample dataset
        xmap = data.sdss_ferrite_austenite(allow_download=True)
        
        # Set space groups for accurate symmetry representation (optional but recommended)
        # 225 = Fm-3m (Austenite), 229 = Im-3m (Ferrite)
        xmap.phases[1].space_group = 225  
        xmap.phases[2].space_group = 229  
    return xmap

xmap = load_data()

# 3. Sidebar for controls
st.sidebar.header("Visualization Options")
plot_type = st.sidebar.radio("Select Plot Type", ["Phase Map", "IPF Colored Map", "IPF Color Key Only"])

# Matplotlib style adjustments for better Streamlit display
plt.rcParams.update({
    "figure.figsize": (8, 6), 
    "font.size": 12, 
    "figure.facecolor": "white"
})

# 4. Plotting Logic
if plot_type == "Phase Map":
    st.subheader("Phase Map with Dot Product Overlay")
    st.write("Displays the phases with the dot product (`dp`) property overlaid on the alpha (transparency) channel.")
    
    fig = xmap.plot(overlay="dp", return_figure=True)
    st.pyplot(fig)
    plt.close(fig)
    
elif plot_type == "IPF Colored Map":
    st.subheader("IPF Colored Map")
    st.write("Colors each orientation based on its crystal direction parallel to the sample Z-direction.")
    
    # Get phase names and their IDs dynamically
    phase_names = xmap.phases_in_data.names
    p1, p2 = phase_names[0], phase_names[1]
    id1, id2 = xmap.phases[p1].id, xmap.phases[p2].id
    
    # Use the point group of the first phase for the IPF key. 
    # (Both austenite and ferrite in this specific dataset share the m-3m Laue group)
    pg = xmap.phases[p1].point_group
    
    # Create IPF Color Key for the Z-direction (Vector3d.zvector())
    ckey = plot.IPFColorKeyTSL(pg, direction=Vector3d.zvector())
    
    # Get RGB colors for each phase's orientations
    rgb_p1 = ckey.orientation2color(xmap[p1].orientations)
    rgb_p2 = ckey.orientation2color(xmap[p2].orientations)
    
    # Combine colors into a single array matching the map size
    rgb_all = np.zeros((xmap.size, 3))
    rgb_all[xmap.phase_id == id1] = rgb_p1
    rgb_all[xmap.phase_id == id2] = rgb_p2
    
    # Plot the map with the custom RGB array
    fig = xmap.plot(rgb_all, return_figure=True)
    
    # Add IPF color key to the figure
    # Adjust axes position [left, bottom, width, height] for optimal Streamlit display
    ax_ipfkey = fig.add_axes([0.75, 0.85, 0.2, 0.12], projection="ipf", symmetry=pg)
    ax_ipfkey.plot_ipf_color_key()
    ax_ipfkey.set_title(f"IPF Key ({pg.name})")
    
    st.pyplot(fig)
    plt.close(fig)

elif plot_type == "IPF Color Key Only":
    st.subheader("IPF Color Key")
    phase_name = st.sidebar.selectbox("Select Phase to View Key", xmap.phases_in_data.names)
    pg = xmap.phases[phase_name].point_group
    
    fig = plt.figure(figsize=(6, 6))
    ipfkey = plot.IPFColorKeyTSL(pg)
    ipfkey.plot()
    st.pyplot(fig)
    plt.close(fig)

# 5. Data Information Sidebar
st.sidebar.markdown("---")
st.sidebar.subheader("Dataset Information")
# Convert xmap string representation to HTML for nice sidebar display
xmap_info = str(xmap).replace("\n", "<br>")
st.sidebar.markdown(f"<small>{xmap_info}</small>", unsafe_allow_html=True)
