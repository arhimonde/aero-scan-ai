import pandas as pd
import numpy as np
import datetime
import os

def generate_teruel_weather_pro(days=1000):
    """
    Genera un conjunto de datos meteorológicos realistas para el Aeropuerto de Teruel (PLATA).
    Extendido a 1000 días para proporcionar suficientes datos de entrenamiento al modelo ML.
    """
    date_start = datetime.datetime.utcnow() - datetime.timedelta(days=days)
    dates = [date_start + datetime.timedelta(days=i) for i in range(days)]
    
    # Perfil de Teruel con variación estacional
    days_array = np.arange(days)
    
    # Temperatura: Veranos calurosos, inviernos fríos
    temps = 15 + 20 * np.sin(2 * np.pi * days_array / 365) + np.random.normal(0, 3, days)
    
    # Humedad: Generalmente seca (Teruel plateau)
    humidity = 25 + 10 * np.cos(2 * np.pi * days_array / 365) + np.random.normal(0, 5, days)
    humidity = np.clip(humidity, 5, 80)
    
    # Índice UV: Muy alto en verano
    uv_index = 5 + 4 * np.sin(2 * np.pi * days_array / 365) + np.random.normal(0, 1, days)
    uv_index = np.clip(uv_index, 0.5, 11)
    
    # Partículas de Polvo (PM10): Los vientos fuertes en época seca lo aumentan
    wind_kmh = 10 + 15 * np.random.rand(days) + (temps > 30) * 10
    dust_pm10 = wind_kmh * 1.5 + np.random.normal(10, 5, days)
    
    weather_df = pd.DataFrame({
        "timestamp": dates,
        "date_str": [d.strftime('%Y-%m-%d') for d in dates],
        "temp_c": temps,
        "humidity_pct": humidity,
        "uv_index": uv_index,
        "wind_kmh": wind_kmh,
        "dust_pm10": dust_pm10,
        "location": "TERUEL_PLATA"
    })
    
    output_path = "/Users/george/.gemini/antigravity/scratch/aero_scan_ai/backend/weather_history_pro.csv"
    weather_df.to_csv(output_path, index=False)
    print(f"[INGENIERÍA DATOS] Generados {days} días de registros meteorológicos para Teruel. Ruta: {output_path}")

if __name__ == "__main__":
    generate_teruel_weather_pro()
