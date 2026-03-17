import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os

st.set_page_config(page_title="Border Defence & Surveillance", page_icon="🛡️", layout="wide")

# Custom CSS for aesthetics
st.markdown("""
<style>
    .reportview-container {
        background: #0e1117;
    }
    .metric-card {
        background-color: #1e2129;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
        color: #00f2fe;
    }
    .highest-risk {
        color: #ff4b4b !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("🛡️ Border Defence & Surveillance Command Center")
st.markdown("Real-time AI-powered Anomaly Detection and Threat Prioritization")

@st.cache_resource
def load_models():
    iso_model = joblib.load('models/isolation_forest.joblib')
    rf_model = joblib.load('models/random_forest.joblib')
    return iso_model, rf_model

@st.cache_data
def load_data():
    file_path = "data/sensor_data.csv"
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        # Sort by latest
        df = df.sort_values(by="timestamp", ascending=False)
        return df
    return None

df = load_data()

if df is None:
    st.error("No sensor data found! Please generate data using `python src/data_simulator.py`.")
else:
    try:
        iso_model, rf_model = load_models()
        models_loaded = True
    except FileNotFoundError:
        st.warning("ML Models not found. Run `python src/train_model.py` first.")
        models_loaded = False
        
    if models_loaded:
        # Pre-compute risk for top N records to save memory/speed if large
        # For demo, let's take latest 5000 events
        df_live = df.head(5000).copy()
        
        # Predict Anomaly (Isolation Forest)
        # 1 means normal, -1 means anomaly
        iso_preds = iso_model.predict(df_live[['sensor_type', 'reading']])
        df_live['iso_anomaly'] = np.where(iso_preds == -1, 1, 0)
        
        # Predict Threat Prob (Random Forest)
        rf_probs = rf_model.predict_proba(df_live[['sensor_type', 'reading']])[:, 1]
        df_live['threat_prob'] = rf_probs
        
        # Prioritization Logic: Risk Score (0-100)
        # Combines unsuperivsed structural anomaly with supervised threat classification
        df_live['risk_score'] = (df_live['threat_prob'] * 0.7 + df_live['iso_anomaly'] * 0.3) * 100
        df_live['risk_level'] = pd.cut(df_live['risk_score'], 
                                       bins=[-1, 30, 70, 101], 
                                       labels=['Low', 'Medium', 'Critical'])
        
        st.markdown("---")
        
        # --- Top KPIs ---
        # Calculate stats for the current window
        critical_alerts = len(df_live[df_live['risk_level'] == 'Critical'])
        med_alerts = len(df_live[df_live['risk_level'] == 'Medium'])
        avg_risk = df_live['risk_score'].mean()
        
        col1, col2, col3, col4 = st.columns(4)
        col1.markdown(f'<div class="metric-card"><h4>Live Events</h4><div class="metric-value">{len(df_live):,}</div></div>', unsafe_allow_html=True)
        col2.markdown(f'<div class="metric-card"><h4>Critical Threats</h4><div class="metric-value highest-risk">{critical_alerts:,}</div></div>', unsafe_allow_html=True)
        col3.markdown(f'<div class="metric-card"><h4>Medium Alerts</h4><div class="metric-value" style="color: #ffda4b;">{med_alerts:,}</div></div>', unsafe_allow_html=True)
        col4.markdown(f'<div class="metric-card"><h4>Avg Risk Score</h4><div class="metric-value">{avg_risk:.1f}/100</div></div>', unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # --- Multi-column Layout ---
        left_col, right_col = st.columns([2, 1])
        
        with left_col:
            st.subheader("🌐 Global Threat Map")
            color_map = {'Low': '#00f2fe', 'Medium': '#ffda4b', 'Critical': '#ff4b4b'}
            
            fig_map = px.scatter_mapbox(
                df_live, 
                lat="latitude", 
                lon="longitude", 
                color="risk_level",
                color_discrete_map=color_map,
                size="risk_score",
                hover_name="sensor_id",
                hover_data={"timestamp": True, "sensor_type": True, "reading": True, "risk_score": ':.1f'},
                zoom=11, 
                height=550
            )
            fig_map.update_layout(mapbox_style="carto-darkmatter", margin={"r":0,"t":0,"l":0,"b":0})
            st.plotly_chart(fig_map, use_container_width=True)
            
        with right_col:
            st.subheader("🚨 Priority Dispatch Inbox")
            # Show top 5 critical threats
            top_threats = df_live[df_live['risk_level'] == 'Critical'].sort_values('risk_score', ascending=False).head(5)
            if len(top_threats) > 0:
                for _, row in top_threats.iterrows():
                    st.error(f"**{row['sensor_id']} ({row['sensor_type']})**\n\n"
                             f"Risk Score: **{row['risk_score']:.1f}/100**\n\n"
                             f"Time: {row['timestamp'].strftime('%Y-%m-%d %H:%M')}")
            else:
                st.success("No critical threats currently detected.")
                
            st.subheader("Threats By Sensor")
            fig_pie = px.pie(df_live[df_live['risk_level'] != 'Low'], 
                             names='sensor_type', hole=0.4, 
                             color_discrete_sequence=px.colors.sequential.RdBu)
            fig_pie.update_layout(height=300, margin={"r":0,"t":30,"l":0,"b":0}, showlegend=False)
            st.plotly_chart(fig_pie, use_container_width=True)
            
        st.markdown("---")
        st.subheader("📊 Temporal Risk Distribution")
        
        time_series = df_live.set_index('timestamp').resample('H').agg(
            avg_risk=('risk_score', 'mean'),
            max_risk=('risk_score', 'max')
        ).reset_index()
        
        fig_time = go.Figure()
        fig_time.add_trace(go.Scatter(x=time_series['timestamp'], y=time_series['avg_risk'], 
                                      mode='lines', name='Avg Risk', line=dict(color='#00f2fe', width=2)))
        fig_time.add_trace(go.Scatter(x=time_series['timestamp'], y=time_series['max_risk'], 
                                      mode='lines', name='Max Risk', line=dict(color='#ff4b4b', width=2, dash='dash')))
        fig_time.update_layout(height=300, margin={"r":0,"t":0,"l":0,"b":0}, 
                               paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st. plotly_chart(fig_time, use_container_width=True)
        
