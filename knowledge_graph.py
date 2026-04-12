from pyvis.network import Network
import tempfile
import os

def generate_knowledge_graph_html(entities: list[dict]) -> str:
    """
    Takes a list of relationships dictionaries, e.g.:
    [
        {"source": "CountryA", "relation": "experienced", "target": "Earthquake"},
        ...
    ]
    Generates a PyVis network graph and returns the HTML string for embedding.
    """
    
    if not entities:
        return "<div>No entities found to generate a Knowledge Graph.</div>"

    net = Network(height="400px", width="100%", bgcolor="#222222", font_color="white", directed=True)
    
    # Optional: configure force formatting for visual appeal
    net.force_atlas_2based()
    
    for item in entities:
        src = str(item.get("source", "Unknown"))
        rel = str(item.get("relation", "related_to"))
        tgt = str(item.get("target", "Unknown"))
        
        # Add nodes
        net.add_node(src, title=src, color="#e04141") # Node 1 color
        net.add_node(tgt, title=tgt, color="#4198e0") # Node 2 color
        
        # Add edge
        net.add_edge(src, tgt, title=rel, label=rel)

    # PyVis needs to write to a file, so we use a temp file
    path = os.path.join(tempfile.gettempdir(), 'kg_graph.html')
    # Generate the network
    net.save_graph(path)
    
    with open(path, "r", encoding="utf-8") as f:
        html_data = f.read()
        
    # the html file has hardcoded height/width that works well, but we can return it directly.
    return html_data

