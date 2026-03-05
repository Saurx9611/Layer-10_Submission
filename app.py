import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network
import networkx as nx
import json

# Import the graph database from Phase 4
from graph_db import Layer10MemoryGraph

# -----------------------------------------------------------------------
# Setup & Mock Data Initialization
# -----------------------------------------------------------------------
st.set_page_config(layout="wide", page_title="Layer10 Memory Graph Explorer")

@st.cache_resource
def init_graph_with_mock_data():
    """Initializes the graph and adds mock data to demonstrate the UI."""
    from ontology import Entity, Claim, Evidence
    from datetime import datetime
    
    store = Layer10MemoryGraph()
    
    # 1. Insert Entities
    user = Entity(entity_id="user:saurx9611", entity_type="Person", name="saurx9611")
    ticket = Entity(entity_id="ticket:456", entity_type="Ticket", name="DB Migration (#456)")
    store.upsert_entity(user)
    store.upsert_entity(ticket)
    
    # 2. Insert Claim with Evidence
    ev1 = Evidence(
        source_id="issue_456_comment_12",
        excerpt="@saurx9611 will take ownership of the database migration ticket.",
        start_offset=34, end_offset=97,
        timestamp=datetime.now(),
        url="https://github.com/pandas/issues/456#comment-12"
    )
    claim1 = Claim(
        claim_id=Claim.generate_claim_id("user:saurx9611", "ASSIGNED_TO", "ticket:456"),
        subject_id="user:saurx9611", predicate="ASSIGNED_TO", object_id="ticket:456",
        evidence=[ev1], valid_from=datetime.now(), is_active=True
    )
    store.upsert_claim(claim1)
    
    return store

store = init_graph_with_mock_data()
active_graph = store.get_active_subgraph()

# -----------------------------------------------------------------------
# Streamlit UI Layout
# -----------------------------------------------------------------------
st.title("Layer10 Knowledge Graph Explorer")
st.markdown("Explore extracted entities and relationships. Select a claim to view its grounding evidence.")

# Create two columns: Left for the visual graph, Right for the evidence panel
col1, col2 = st.columns([2, 1])

# --- Column 1: Pyvis Graph View ---
with col1:
    st.subheader("Graph View")
    st.caption("Graph view of entities and relationships/claims[cite: 80].")
    
    # Initialize Pyvis network
    net = Network(height="600px", width="100%", bgcolor="#ffffff", font_color="black", directed=True)
    
    # Iterate through our active NetworkX graph and map nodes/edges to Pyvis
    for node_id, node_data in active_graph.nodes(data=True):
        label = node_data.get("name", node_id)
        group = node_data.get("entity_type", "Unknown")
        net.add_node(node_id, label=label, title=f"Type: {group}", group=group)
        
    for u, v, k, edge_data in active_graph.edges(keys=True, data=True):
        predicate = edge_data.get("predicate", "RELATED")
        # Store claim_id in the edge title so the user can cross-reference it
        net.add_edge(u, v, title=f"Claim ID: {k}", label=predicate)

    # Generate and display the HTML
    try:
        path = '/tmp'
        net.save_graph(f'{path}/pyvis_graph.html')
        HtmlFile = open(f'{path}/pyvis_graph.html', 'r', encoding='utf-8')
        components.html(HtmlFile.read(), height=610)
    except Exception as e:
        # Fallback for local execution if /tmp is not available
        net.save_graph('pyvis_graph.html')
        HtmlFile = open('pyvis_graph.html', 'r', encoding='utf-8')
        components.html(HtmlFile.read(), height=610)

# --- Column 2: The Evidence Panel ---
with col2:
    st.subheader("Grounding Evidence Panel")
    st.caption("Shows the exact excerpt(s) supporting a claim with source metadata[cite: 81].")
    
    # Create a dropdown to select a specific claim/edge
    edge_list = []
    edge_mapping = {} # Maps display string to actual edge data
    
    for u, v, k, data in active_graph.edges(keys=True, data=True):
        subject_name = active_graph.nodes[u].get("name", u)
        object_name = active_graph.nodes[v].get("name", v)
        predicate = data.get("predicate", "UNKNOWN")
        
        display_str = f"{subject_name} ➔ {predicate} ➔ {object_name}"
        edge_list.append(display_str)
        edge_mapping[display_str] = data

    selected_edge = st.selectbox("Select a claim to verify:", edge_list)
    
    if selected_edge:
        st.divider()
        edge_data = edge_mapping[selected_edge]
        st.markdown(f"**Relationship:** `{selected_edge}`")
        st.markdown(f"**Status:** {'🟢 Active' if edge_data.get('is_active') else '🔴 Historical'}")
        
        st.markdown("### Supporting Evidence")
        evidence_list = edge_data.get("evidence", [])
        
        if not evidence_list:
            st.warning("No evidence attached to this claim.")
        else:
            for i, ev in enumerate(evidence_list, 1):
                with st.expander(f"Evidence #{i} | Source: {ev.get('source_id')}", expanded=True):
                    st.markdown("**Exact Excerpt:**")
                    st.info(f"\"{ev.get('excerpt')}\"")
                    st.markdown(f"**Timestamp:** `{ev.get('timestamp')}`")
                    st.markdown(f"**Character Offsets:** `{ev.get('start_offset')} to {ev.get('end_offset')}`")
                    if ev.get('url'):
                        st.markdown(f"[🔗 View Original Source]({ev.get('url')})")