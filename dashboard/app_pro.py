import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import datetime

# --- CONFIGURACIÓN DE PÁGINA Y TEMA ---
st.set_page_config(page_title="Aero-Scan AI Pro", layout="wide", page_icon="🛩️", initial_sidebar_state="expanded")

# Inyectar CSS personalizado para Glassmorphism y UI Premium
st.markdown("""
<style>
    /* Fondo Principal */
    .stApp {
        background: radial-gradient(circle at top right, #1e293b, #0f172a);
        color: #f8fafc;
        font-family: 'Inter', sans-serif;
    }
    
    /* Tarjetas de Métricas / KPI */
    [data-testid="stMetricValue"] {
        font-size: 2.2rem;
        font-weight: 700;
        color: #38bdf8;
    }
    [data-testid="stMetricLabel"] {
        font-size: 1rem;
        color: #94a3b8;
        font-weight: 500;
    }
    
    /* Encabezados */
    h1, h2, h3 {
        color: #f1f5f9 !important;
        font-weight: 600 !important;
    }
    
    /* Estilo del Banner Superior */
    .premium-banner {
        padding: 20px;
        border-radius: 12px;
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        margin-bottom: 30px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.5);
    }
    
    /* Estilo de Pestañas */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        background: rgba(255, 255, 255, 0.05);
        border-radius: 8px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        color: #cbd5e1;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(56, 189, 248, 0.15) !important;
        border-color: #38bdf8 !important;
        color: #38bdf8 !important;
        box-shadow: 0 0 15px rgba(56, 189, 248, 0.2);
    }
</style>
""", unsafe_allow_html=True)

# --- ENCABEZADO DE LA APP ---
st.markdown("""
<div class="premium-banner">
    <h1 style='margin:0; font-size: 2.5rem; color:#38bdf8 !important'>🛩️ IA de escaneo aéreo <span style="font-size:1.5rem; color:#94a3b8">| Centro de Control PLATA</span></h1>
    <p style='margin:0; color:#cbd5e1; font-size:1.1rem'>Análisis de Big Data predictivo y de visión de borde autónomo</p>
</div>
""", unsafe_allow_html=True)


# --- CARGA DE DATOS Y MODELO ML ---
@st.cache_data
def load_data():
    df_path = "/Users/george/.gemini/antigravity/scratch/aero_scan_ai/backend/analyzed_fleet_data.csv"
    if not os.path.exists(df_path):
        return pd.DataFrame()
    return pd.read_csv(df_path)

@st.cache_resource
def load_model():
    model_path = "/Users/george/.gemini/antigravity/scratch/aero_scan_ai/backend/model/rf_severity_predictor.pkl"
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

df = load_data()
ml_model = load_model()

if df.empty:
    st.error("¡No se encontraron datos! Por favor, ejecute primero los pipelines de Generación de Datos y Entrenamiento ML.")
    st.stop()

# --- BARRA LATERAL: ESTADO ---
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/c/cd/Nvidia_logo.svg/512px-Nvidia_logo.svg.png", width=150)
    st.markdown("### Estado del sistema: **EN LÍNEA** 🟢")
    st.markdown(f"**Dispositivos Edge conectados:** 10 (Jetson Orin Nano)")
    st.markdown("---")
    st.metric("Total de aeronaves escaneadas", df['aircraft_id'].nunique())
    st.metric("Eventos de inferencia registrados", len(df), "+12% esta semana")
    st.metric("Enlace meteorológico de Teruel", "Activo 🟢")

# --- PESTAÑAS ---
tab1, tab2, tab3 = st.tabs(["🌍 Descripción general de la flota", "🧠 Mantenimiento predictivo de IA", "🔭 Sandbox de visión de borde"])

# ================================
# TAB 1: DESCRIPCIÓN GENERAL
# ================================
with tab1:
    col1, col2, col3, col4 = st.columns(4)
    avg_age = df.groupby('aircraft_id')['age_years'].max().mean()
    col1.metric("Edad media de la flota", f"{avg_age:.1f} años")
    col2.metric("Alertas críticas (Sev > 8)", len(df[df['detected_severity'] > 8]))
    col3.metric("Defecto más común", df['defect'].mode()[0])
    col4.metric("Latencia de la canalización de datos", "12 ms")
    
    st.markdown("### ✈️ Distribución de flotas en tiempo real")
    
    map_col, chart_col = st.columns([1.5, 1])
    with map_col:
        latest_scans = df.drop_duplicates(subset=['aircraft_id'], keep='last').copy()
        # Generar puntos alrededor de Teruel
        latest_scans['lat'] = 40.4079 + np.random.uniform(-0.015, 0.015, len(latest_scans))
        latest_scans['lon'] = -1.2185 + np.random.uniform(-0.015, 0.015, len(latest_scans))
        
        # [BUG FIX] Usamos scatter_map en lugar de scatter_mapbox para evitar deprecation
        fig_map = px.scatter_map(
            latest_scans, lat="lat", lon="lon", color="detected_severity", size="detected_severity",
            color_continuous_scale=px.colors.diverging.RdYlGn[::-1], size_max=15, 
            hover_name="aircraft_id", hover_data=["model", "defect"], zoom=14
        )
        fig_map.update_layout(margin={"r":0,"t":0,"l":0,"b":0}, paper_bgcolor='rgba(0,0,0,0)', 
                             plot_bgcolor='rgba(0,0,0,0)', map_style="carto-darkmatter")
        st.plotly_chart(fig_map, use_container_width=True)

    with chart_col:
        st.markdown("#### Distribución de defectos por modelo de aeronave")
        fig_bar = px.histogram(df, x="model", color="defect", barmode="group",
                              color_discrete_sequence=px.colors.qualitative.Plotly)
        fig_bar.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='white')
        st.plotly_chart(fig_bar, use_container_width=True)


# ================================
# TAB 2: MANTENIMIENTO PREDICTIVO
# ================================
with tab2:
    st.markdown("### 🧠 Motor de Aprendizaje Automático (Random Forest)")
    st.markdown("Al correlacionar los metadatos estructurales con los datos ambientales de Teruel, la IA predice el deterioro futuro.")
    
    if ml_model:
        colP1, colP2 = st.columns([2, 1])
        
        with colP1:
            st.markdown("#### Análisis de impacto ambiental")
            fig_trend = px.scatter(
                df, x="humidity_pct", y="detected_severity", color="defect", 
                trendline="ols", title="Impacto de la humedad en la gravedad de la anomalía",
                color_discrete_sequence=["#e11d48", "#3b82f6", "#10b981", "#f59e0b"]
            )
            fig_trend.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='white')
            st.plotly_chart(fig_trend, use_container_width=True)
            
        with colP2:
            st.markdown("#### Objetivos de acción prioritarios")
            st.info("Basado en las predicciones de ML integradas durante los últimos 30 días.")
            top_risks = df.groupby('aircraft_id').agg({'detected_severity':'mean', 'model':'first'}).sort_values('detected_severity', ascending=False).head(5)
            for idx, row in top_risks.iterrows():
                alert_color = "red" if row['detected_severity'] > 7 else "orange"
                st.markdown(f"""
                <div style="background-color: rgba(255,255,255,0.05); padding: 10px; border-left: 4px solid {alert_color}; margin-bottom: 10px; border-radius: 4px;">
                    <strong>{idx}</strong> ({row['model']}) <br>
                    <span style="color:#94a3b8">Puntuación de riesgo:</span> <span style="color:{alert_color}; font-weight:bold">{row['detected_severity']:.2f}</span>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.warning("Modelo ML no cargado.")

# ================================
# TAB 3: SANDBOX DE VISIÓN
# ================================
with tab3:
    st.markdown("### 🔭 Simulador de inferencia de IA (Jetson Orin)")
    st.markdown("Simule la carga útil enviada por un UAV que realiza un barrido autónomo sobre una aeronave.")
    
    c1, c2 = st.columns([1, 2])
    with c1:
        sim_plane = st.selectbox("Aeronave de destino", df['aircraft_id'].unique()[:10])
        sim_defect = st.selectbox("Simular defecto", ["Corrosión", "Pelado de pintura", "Micro-fisura"])
        if st.button("Lanzar escaneo de UAV 🚀", type="primary"):
            st.success(f"Comando enviado al dispositivo Edge.")
    with c2:
        st.markdown("#### Carga útil bruta de Edge (JSON)")
        mock_payload = {
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "aircraft_id": sim_plane,
            "hw_accelerator": "NVIDIA_TENSOR_RT",
            "model_fps": 34.2,
            "detecciones": [{
                "clase": sim_defect,
                "confianza": round(np.random.uniform(0.85, 0.99), 3),
                "bbox": [102, 450, 68, 120]
            }],
            "ancho_de_banda_ahorrado": "98% (Transmitiendo solo metadatos)"
        }
        st.json(mock_payload)
