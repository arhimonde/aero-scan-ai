import pandas as pd
import json
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

def train_predictive_model():
    print("[IA ENGINE] Iniciando Pipeline de Entrenamiento ML...")
    
    # 1. Carga de Datos
    weather_path = "/Users/george/.gemini/antigravity/scratch/aero_scan_ai/backend/weather_history_pro.csv"
    inspections_path = "/Users/george/.gemini/antigravity/scratch/aero_scan_ai/backend/fleet_history_pro.jsonl"
    
    if not os.path.exists(weather_path) or not os.path.exists(inspections_path):
        print("[ERROR] Faltan conjuntos de datos. Ejecuta los simuladores primero.")
        return

    weather_df = pd.read_csv(weather_path)
    
    inspect_data = []
    with open(inspections_path, "r") as f:
        for line in f:
            inspect_data.append(json.loads(line))
            
    inspect_df = pd.DataFrame(inspect_data)
    
    # 2. Unión de conjuntos de datos
    df = pd.merge(inspect_df, weather_df, on='date_str')
    
    # 3. Ingeniería de Atributos (Features)
    print("[IA ENGINE] Preparando ingeniería de atributos...")
    features = ['age_years', 'flight_cycles', 'temp_c', 'humidity_pct', 'uv_index', 'dust_pm10']
    
    # [BUG FIX/OPTIMIZACIÓN] Limpieza de Datos
    initial_len = len(df)
    df = df.dropna(subset=['detected_severity'] + features)
    if len(df) < initial_len:
        print(f"[IA ENGINE] Eliminadas {initial_len - len(df)} filas inválidas.")
    
    # Codificación de variables categóricas
    df_encoded = pd.get_dummies(df, columns=['model', 'defect'], drop_first=False)
    
    # Obtener todas las columnas de atributos dinámicamente
    feature_cols = [c for c in df_encoded.columns if c in features or c.startswith('model_') or c.startswith('defect_')]
    
    X = df_encoded[feature_cols]
    y = df_encoded['detected_severity']
    
    # 4. División Entrenamiento/Prueba
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 5. Entrenamiento del Random Forest
    print("[IA ENGINE] Entrenando Regresor Random Forest (100 estimadores)...")
    model = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # 6. Evaluación
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    reporte_eval = f"""
    Reporte de Rendimiento:
    MSE (Error Cuadrático Medio): {mse:.4f}
    R2 (Precisión): {r2:.4f}
    Registros utilizados: {len(df)}
    """
    
    print("-" * 50)
    print(f"✅ MODELO ENTRENADO CON ÉXITO")
    print(reporte_eval)
    print("-" * 50)
    
    # Importancia de Atributos
    importancias = pd.DataFrame({'feature': feature_cols, 'importance': model.feature_importances_})
    importancias = importancias.sort_values('importance', ascending=False)
    print(importancias.head(5))
    
    # 7. Guardar Modelo y Datos para el Dashboard
    model_dir = "/Users/george/.gemini/antigravity/scratch/aero_scan_ai/backend/model"
    os.makedirs(model_dir, exist_ok=True)
    
    joblib.dump(model, f"{model_dir}/rf_severity_predictor.pkl")
    joblib.dump(feature_cols, f"{model_dir}/feature_columns.pkl")
    
    # Preparar CSV final para visualización
    out_data = "/Users/george/.gemini/antigravity/scratch/aero_scan_ai/backend/analyzed_fleet_data.csv"
    df.to_csv(out_data, index=False)
    print(f"[IA ENGINE] Artefactos guardados. Datos listos para el dashboard.")

if __name__ == "__main__":
    train_predictive_model()
