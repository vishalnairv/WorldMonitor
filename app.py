import streamlit as st
import folium
from streamlit_folium import st_folium
import streamlit.components.v1 as components
from dotenv import load_dotenv
import pandas as pd
import urllib.request
import json
import os

from agent import build_graph
from knowledge_graph import generate_knowledge_graph_html

load_dotenv()
st.set_page_config(page_title="Deep Event Monitor & Predictor", layout="wide", page_icon="🌐")

st.markdown("""
<style>
    body { font-family: 'Inter', sans-serif; }
    .stApp { background-color: #0E1117; }
    h1 { color: #fbfbfb; }    
    .status-card { background-color: #1A1C23; padding: 15px; border-radius: 8px; border-left: 5px solid #00a8ff; margin-bottom: 10px;}
    .xgb-box { background-color: #14281D; padding: 10px; border-radius: 8px; border: 1px solid #2ecc71;}
</style>
""", unsafe_allow_html=True)

st.title("🌐 Deep World Event Monitor & Reflexion Predictor")
st.markdown("This enhanced agent uses **XGBoost** for classical ML statistical grounding and a **Reflexion Loop** to critique its own predictions until it achieves >= 80% confidence.")

with st.sidebar:
    st.header("Intelligence Settings")
    st.info("Agent loops up to 3 times to achieve the 80% accuracy threshold.")
    if os.environ.get("GROQ_API_KEY"):
        st.success("✅ Generative AI Provider Active")
    else:
        st.warning("⚠️ Pending API Key Configuration")

@st.cache_data
def get_geojson_data():
    url = "https://raw.githubusercontent.com/python-visualization/folium/main/examples/data/world-countries.json"
    with urllib.request.urlopen(url) as response:
        return json.loads(response.read().decode())

geojson_data = get_geojson_data()

col1, col2 = st.columns([1.5, 1])

with col1:
    st.subheader("Global Target Selection")
    m = folium.Map(location=[20, 0], zoom_start=2, tiles="CartoDB dark_matter")
    folium.GeoJson(
        geojson_data,
        name='geojson',
        style_function=lambda x: {'fillColor': '#ffffff', 'color': '#000000', 'weight': 1, 'fillOpacity': 0.1},
        highlight_function=lambda x: {'fillColor': '#00a8ff', 'color': '#000000', 'weight': 2, 'fillOpacity': 0.5},
        tooltip=folium.features.GeoJsonTooltip(fields=['name'], aliases=['Target:'])
    ).add_to(m)

    map_data = st_folium(m, width="100%", height=500, returned_objects=["last_active_drawing"])

with col2:
    st.subheader("Action Center")
    clicked_country = map_data["last_active_drawing"].get("properties", {}).get("name") if map_data and map_data.get("last_active_drawing") else None

    if clicked_country:
        st.info(f"📍 Target locked: **{clicked_country}**")
        
        if st.button("Initiate Deep Scan & Forecast", type="primary", use_container_width=True):
            st.session_state['agent_history'] = []
            st_placeholder = st.empty()
            
            app_workflow = build_graph()
            state_input = {"country": clicked_country, "history": []}
            
            with st.spinner(f"Agent Pipeline actively scanning {clicked_country}..."):
                # Run the complete graph
                final_state = app_workflow.invoke(state_input)
                st.session_state['analysis_result'] = final_state
                st_placeholder.success("Deep Scan Compiled & Verfied.")

    else:
        st.write("Awaiting geographic input...")

if 'analysis_result' in st.session_state:
    st.divider()
    res = st.session_state['analysis_result']
    c_name = res.get('country', 'Unknown')
    
    st.header(f"Intelligence Brief: {c_name}")
    
    top_col1, top_col2, top_col3 = st.columns(3)
    
    xgb = res.get("xgboost_forecast", {})
    with top_col1:
        st.markdown(f"""
        <div class="xgb-box">
            <h4>📊 XGBoost Statistics</h4>
            <b>Proxy Asset:</b> {xgb.get('proxy_symbol', 'N/A')}<br/>
            <b>1-Day Model Forecast:</b> {xgb.get('1_day_forecast_pct', 0)}%<br/>
            <b>7-Day Model Forecast:</b> {xgb.get('7_day_forecast_pct', 0)}%<br/>
        </div>
        """, unsafe_allow_html=True)
        
    with top_col2:
        st.markdown(f"""
        <div class="status-card">
            <h4>🧠 Agent Reflexion</h4>
            <b>Critic Confidence:</b> {res.get('confidence_score', 0)}%<br/>
            <b>Loops Required:</b> {res.get('iterations', 0)} / 3
        </div>
        """, unsafe_allow_html=True)
        
    with top_col3:
        # We can extract the actual days/weeks from the draft string 
        raw_pred = res.get('draft_prediction', 'N/A')
        st.subheader("🔮 Verified Future")
        if "1 WEEK PREDICTION:" in raw_pred:
            parts = raw_pred.split("1 WEEK PREDICTION:")
            st.write(parts[0])
            st.write("**1 WEEK PREDICTION:**" + parts[1])
        else:
            st.write(raw_pred)

    st.subheader("Reflexion Event Log")
    log_text = "\n".join([f"- {h}" for h in res.get("history", [])])
    st.text_area("LangGraph Internal Monologue", value=log_text, height=150)

    st.subheader("Entity Knowledge Graph")
    kg_data = res.get("knowledge_graph", [])
    if kg_data:
        kg_html = generate_knowledge_graph_html(kg_data)
        components.html(kg_html, height=450, scrolling=True)
    else:
        st.warning("No relational entities mapped.")
