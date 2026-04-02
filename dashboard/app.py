import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import os

# --- PAGE CONFIG ---
st.set_page_config(page_title="Aero-Scan AI | Teruel Hub", layout="wide", page_icon="✈️")

st.title("✈️ Aero-Scan AI: Fleet Monitoring & Analytics")
st.markdown("---")

# --- LOAD DATA ---
results_path = "/Users/george/.gemini/antigravity/scratch/aero_scan_ai/backend/final_analytics_results.csv"

if not os.path.exists(results_path):
    st.warning("⚠️ Data not generated yet. Please run the simulators and the analysis engine.")
    st.stop()

df = pd.read_csv(results_path)

# --- SIDEBAR: FLEET OVERVIEW ---
st.sidebar.header("📊 Fleet Statistics")
st.sidebar.metric("Total Events Logged", len(df))
st.sidebar.metric("Monitored Aircraft", df['aircraft_id'].nunique())
st.sidebar.metric("Average Severity", round(df['severity'].mean(), 2))

# --- MAIN DASHBOARD: MAP & CHARTS ---
col1, col2 = st.columns([1.5, 1])

with col1:
    st.subheader("📍 Asset Distribution (Teruel PLATA)")
    # Generate dummy GPS coordinates around Teruel Airport: 40.4079, -1.2185
    map_data = pd.DataFrame({
        'lat': 40.4079 + np.random.uniform(-0.02, 0.02, df['aircraft_id'].nunique()),
        'lon': -1.2185 + np.random.uniform(-0.02, 0.02, df['aircraft_id'].nunique()),
        'aircraft': df['aircraft_id'].unique()
    })
    st.map(map_data)

with col2:
    st.subheader("🔥 Top Defects by Model")
    defect_counts = df.groupby(['model', 'defect']).size().reset_index(name='count')
    fig = px.bar(defect_counts, x="model", y="count", color="defect", barmode="group")
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# --- BIG DATA INSIGHTS: WEATHER CORRELATION ---
st.subheader("📈 Environmental Impact Analysis (Big Data Insights)")

col_i1, col_i2 = st.columns(2)

with col_i1:
    st.write("Correlation: **UV Index vs. Paint-Peel Severity**")
    fig2 = px.scatter(df[df['defect'] == 'Paint-Peel'], x="uv_index", y="severity", 
                     color="model", trendline="ols", title="UV Impact on Coating")
    st.plotly_chart(fig2, use_container_width=True)

with col_i2:
    st.write("Correlation: **Humidity vs. Corrosion Severity**")
    fig3 = px.scatter(df[df['defect'] == 'Corrosion'], x="humidity_pct", y="severity", 
                     color="model", trendline="ols", title="Humidity Impact on Corrosion")
    st.plotly_chart(fig3, use_container_width=True)

# --- PREDICTIVE MAINTENANCE ALERT ---
st.markdown("---")
st.subheader("🚨 Predictive Maintenance Priority (AI Driven)")
priority = df.groupby('aircraft_id')['severity'].sum().sort_values(ascending=False).reset_index().head(5)
st.table(priority.rename(columns={'aircraft_id': 'Tail Number', 'severity': 'Risk Score (Accumulated)'}))
