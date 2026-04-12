import streamlit as st
import folium
from streamlit_folium import st_folium
import streamlit.components.v1 as components
from dotenv import load_dotenv
import pandas as pd
import urllib.request
import json
import os
from streamlit_autorefresh import st_autorefresh
from datetime import datetime


from agent import build_graph
from knowledge_graph import generate_knowledge_graph_html
from world_data import get_country_stats, calculate_aggregate_risk

env_path = os.path.join(os.path.dirname(__file__), '.env')
load_dotenv(dotenv_path=env_path, override=True)
st.set_page_config(page_title="Deep Event Monitor & Predictor", layout="wide", page_icon="🌐")

# Inject auto-refresh (runs every 5 seconds)
if not st.session_state.get('is_scanning', False):
    st_autorefresh(interval=10000, limit=None, key="dashboard_autorefresher")

# Command Center Styling
st.markdown("""
<style>
    @keyframes pulse-red { 0% {box-shadow: 0 0 0 0 rgba(255, 0, 60, 0.7);} 70% {box-shadow: 0 0 0 10px rgba(255, 0, 60, 0);} 100% {box-shadow: 0 0 0 0 rgba(255, 0, 60, 0);} }
    @keyframes marquee { 0% { transform: translateX(100%); } 100% { transform: translateX(-100%); } }
    @keyframes blink { 50% { opacity: 0.5; } }

    body { font-family: 'Courier New', Courier, monospace; background-color: #0b0f19; color: #00ffcc;}
    .stApp { background-color: #0b0f19; }
    h1, h2, h3 { color: #00ffcc; text-shadow: 0 0 8px #00ffcc; font-family: 'Courier New', monospace; letter-spacing: 1px;}    
    
    .status-card { background-color: rgba(10, 25, 47, 0.8); padding: 15px; border-radius: 4px; border-left: 5px solid #00ffcc; margin-bottom: 10px; border: 1px solid #172a45; color: #e6f1ff; box-shadow: 0 0 10px rgba(0, 255, 204, 0.2);}
    .xgb-box { background-color: rgba(20, 40, 29, 0.8); padding: 15px; border-radius: 4px; border: 1px solid #00ff00; color: #e6f1ff; box-shadow: 0 0 10px rgba(0, 255, 0, 0.2);}
    
    .live-ticker-container { background-color: #020c1b; border-bottom: 2px solid #ff003c; border-top: 2px solid #ff003c; padding: 5px; color: #ff003c; font-family: monospace; font-size: 1.2rem; text-shadow: 0 0 5px #ff003c; text-align: center; overflow: hidden; white-space: nowrap; position: relative;}
    .live-ticker { display: inline-block; animation: blink 2s infinite; font-weight: bold;}
    
    .stButton>button { border: 1px solid #00ffcc; background-color: transparent; color: #00ffcc; text-transform: uppercase; font-weight: bold; transition: all 0.3s ease; box-shadow: 0 0 5px #00ffcc;}
    .stButton>button:hover { background-color: #00ffcc; color: #0a192f; box-shadow: 0 0 15px #00ffcc;}
    
    /* Radar aesthetic border for map */
    .stFolium { border: 2px solid #00ffcc; border-radius: 5px; box-shadow: 0 0 20px rgba(0, 255, 204, 0.4); margin-top: 10px;}
</style>
""", unsafe_allow_html=True)

st.markdown(f"<div class='live-ticker-container'><span class='live-ticker'>🔴 CRITICAL SYSTEM LIVE - POLLING INTERVAL: 10000MS - T-{datetime.now().strftime('%H:%M:%S')}</span></div>", unsafe_allow_html=True)

st.title("🌐 WORLD EVENT MONITOR & PREDICTOR")
st.markdown("CLASSIFIED TIER 1 DASHBOARD. Real-time global risk aggregation and predictive intelligence.")

with st.sidebar:
    st.header("Intelligence Controls")
    st.info("System polls for updates every 120s. Deep Scan triggers intensive OSINT & ML subroutines.")
    if os.environ.get("GROQ_API_KEY"):
        st.success("✅ GenAI Neural Link: ONLINE")
    else:
        st.warning("⚠️ GenAI Neural Link: OFFLINE (Pending Key)")
    
    st.divider()
    st.markdown("### Risk Legend")
    st.markdown("🟢 **Low Risk (Score < 30)**")
    st.markdown("🟡 **Moderate Risk (Score 30 - 60)**")
    st.markdown("🔴 **Critical Risk (Score > 60)**")

@st.cache_data
def get_geojson_data():
    url = "https://raw.githubusercontent.com/python-visualization/folium/main/examples/data/world-countries.json"
    with urllib.request.urlopen(url) as response:
        return json.loads(response.read().decode())

geojson_data = get_geojson_data()

# Inject Live Data into GeoJSON 
def get_color_for_risk(risk_score):
    if risk_score > 60:
        return "#ff003c" # Neon Red
    elif risk_score > 30:
        return "#ffcc00" # Warning Yellow
    else:
        return "#00ffcc" # Cyber Green

for feature in geojson_data['features']:
    cname = feature['properties']['name']
    stats = get_country_stats(cname) # Always fetches latest live data
    risk_score = calculate_aggregate_risk(stats)
    
    # Add properties for tooltip
    feature['properties']['Risk_Score'] = f"{risk_score} / 100"
    feature['properties']['Disaster_Prob'] = f"{stats.get('disaster_prob', 0)}%"
    feature['properties']['War_Prob'] = f"{stats.get('war_prob', 0)}%"
    feature['properties']['Health_Risk'] = f"{stats.get('health_risk', 0)}%"
    feature['properties']['Air_Risk'] = f"{stats.get('air_quality_risk', 0)}%"
    # Calculate a color based on risk score
    feature['properties']['fill_color'] = get_color_for_risk(risk_score)


col1, col2 = st.columns([1.5, 1])

with col1:
    st.subheader("Global Risk Radar")
    
    # Initialize Folium Map
    m = folium.Map(location=[20, 0], zoom_start=2, tiles="CartoDB dark_matter", world_copy_jump=True)
    
    # Add GeoJSON with dynamic styling + tooltips
    folium.GeoJson(
        geojson_data,
        name='geojson',
        style_function=lambda feature: {
            'fillColor': feature['properties'].get('fill_color', '#00ffcc'),
            'color': '#020c1b',
            'weight': 1,
            'fillOpacity': 0.6 if feature['properties'].get('fill_color') != '#00ffcc' else 0.2
        },
        highlight_function=lambda x: {'weight': 2, 'color': '#ffffff', 'fillOpacity': 0.9},
        tooltip=folium.features.GeoJsonTooltip(
            fields=['name', 'Risk_Score', 'Disaster_Prob', 'War_Prob', 'Health_Risk', 'Air_Risk'],
            aliases=['Target:', 'Overall Risk:', 'Natural Disaster Prob:', 'War Prob:', 'Health Index Risk:', 'Air Quality Risk:'],
            style="background-color: #020c1b; color: #00ffcc; font-family: monospace; border: 1px solid #00ffcc;"
        )
    ).add_to(m)

    map_data = st_folium(m, width="100%", height=500, returned_objects=["last_active_drawing"], key="map_render")

with col2:
    st.subheader("Active Subroutines")
    
    # Persist the clicked country across fast 10-second reruns
    if map_data and map_data.get("last_active_drawing"):
        st.session_state['locked_target'] = map_data["last_active_drawing"].get("properties", {}).get("name")
        
    clicked_country = st.session_state.get('locked_target', None)

    if clicked_country:
        live_stats = get_country_stats(clicked_country)
        current_risk = calculate_aggregate_risk(live_stats)
        
        st.info(f"📍 TARGET LOCKED: **{clicked_country}**")
        st.markdown(f"**Current Global System Risk:** {current_risk}/100")
        
        # Explain Risk Color Code
        max_metric = max([k for k in live_stats.keys() if k != 'last_updated'], key=lambda k: live_stats[k])
        max_val = live_stats[max_metric]
        risk_color_str = "CRITICAL (Red)" if current_risk > 60 else "MODERATE (Yellow)" if current_risk > 30 else "LOW (Green)"
        st.markdown(f"> **Justification**: Assigned to **{risk_color_str}** zone. Primary destabilizing vector identified as **{max_metric.replace('_', ' ').title()}** peaking at **{max_val}%** relative to global baselines.")
        
        def start_scan():
            st.session_state['run_scan_trigger'] = True

        st.button("INITIATE DEEP SCAN MULTIPLEX", use_container_width=True, on_click=start_scan)
        
        if st.session_state.get('run_scan_trigger', False):
            st.session_state['is_scanning'] = True
            st.session_state['agent_history'] = []
            st_placeholder = st.empty()
            
            try:
                app_workflow = build_graph()
                state_input = {
                    "country": clicked_country, 
                    "history": [],
                    "risk_stats": live_stats,
                    "risk_color": risk_color_str
                }
                
                with st.spinner(f"Neural agents parsing {clicked_country} networks..."):
                    final_state = app_workflow.invoke(state_input, config={"recursion_limit": 15})
                    st.session_state['analysis_result'] = final_state
                    st_placeholder.success("DEEP SCAN COMPILED & VERIFIED.")
            except Exception as e:
                st.error(f"Scan Failure: {str(e)}")
            finally:
                st.session_state['run_scan_trigger'] = False
                st.session_state['is_scanning'] = False

    else:
        st.write("Awaiting targeted geographic coordinates...")

if 'analysis_result' in st.session_state:
    st.divider()
    res = st.session_state['analysis_result']
    c_name = res.get('country', 'Unknown')
    
    st.header(f"INTELLIGENCE BRIEF: {c_name}")
    
    top_col1, top_col2 = st.columns(2)
    
    xgb = res.get("xgboost_forecast", {})
    with top_col1:
        st.markdown(f"""
        <div class="xgb-box">
            <h4 style="color: #00ff00;">📊 STATISTICAL VECTORS</h4>
            <b>Proxy Ticker:</b> {xgb.get('proxy_symbol', 'N/A')}<br/>
            <b>T+1 Forecast:</b> {xgb.get('1_day_forecast_pct', 0)}%<br/>
            <b>T+7 Forecast:</b> {xgb.get('7_day_forecast_pct', 0)}%<br/>
        </div>
        """, unsafe_allow_html=True)
        
    with top_col2:
        st.markdown(f"""
        <div class="status-card">
            <h4 style="color: #00ffcc;">🧠 NEURAL REFLEXION</h4>
            <b>Critic Confidence:</b> {res.get('confidence_score', 0)}%<br/>
            <b>Evaluations:</b> {res.get('iterations', 0)} / 3
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("---")
    st.subheader("🔮 EXECUTIVE PREDICTION REPORT")
    raw_pred = res.get('draft_prediction', 'N/A')
    st.markdown(f"<div style='background-color:rgba(10, 25, 47, 0.4); padding:20px; border-left: 5px solid #ff003c; border-radius:4px;'>{raw_pred}</div>", unsafe_allow_html=True)

    st.subheader("SYSTEM EVENT LOG")
    log_text = "\n".join([f"> {h}" for h in res.get("history", [])])
    st.text_area("Agent Monologue", value=log_text, height=150)

    st.subheader("ENTITY RELATIONSHIP MATRIX")
    kg_data = res.get("knowledge_graph", [])
    if kg_data:
        kg_html = generate_knowledge_graph_html(kg_data)
        components.html(kg_html, height=450, scrolling=True)
    else:
        st.warning("No relational nodes mapped.")
