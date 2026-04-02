import json
import random
import datetime
import os
import pandas as pd
import numpy as np

def generate_fleet_history_pro(aircraft_count=100, days=1000):
    """
    Genera un historial de inspección IoT complejo con patrones ocultos:
    - Aviones más antiguos tienen mayor riesgo base.
    - La corrosión correlaciona con la humedad acumulada.
    - Pelado de pintura correlaciona con el Índice UV y el Polvo.
    """
    aircraft_models = [{"type": "A320", "corrosion_factor": 1.2}, 
                       {"type": "B737", "corrosion_factor": 1.0}, 
                       {"type": "A380", "corrosion_factor": 1.5}, 
                       {"type": "A350", "corrosion_factor": 0.8}]
                       
    defect_types = ["Corrosión", "Micro-fisura", "Pelado-Pintura", "Sujeción-Suelta"]
    
    # Necesitamos los datos meteorológicos para crear correlación
    weather_path = "/Users/george/.gemini/antigravity/scratch/aero_scan_ai/backend/weather_history_pro.csv"
    if not os.path.exists(weather_path):
        print("Ejecuta el generador meteorológico primero.")
        return
        
    weather_df = pd.read_csv(weather_path)
    output_path = "/Users/george/.gemini/antigravity/scratch/aero_scan_ai/backend/fleet_history_pro.jsonl"
    
    fleet = []
    # Inicializar atributos de la flota
    for i in range(aircraft_count):
        model_info = random.choice(aircraft_models)
        fleet.append({
            "id": f"EC-{random.randint(1000, 9999)}",
            "model": model_info["type"],
            "corrosion_factor": model_info["corrosion_factor"],
            "age_years": random.uniform(1, 25),
            "flight_cycles": random.randint(1000, 30000)
        })

    print(f"[INGENIERÍA DATOS] Generando historial para {aircraft_count} aeronaves...")
    
    with open(output_path, "w") as f:
        for _ in range(5000):
            plane = random.choice(fleet)
            
            # Día aleatorio del conjunto de datos meteorológicos
            day_idx = random.randint(0, days-1)
            weather_day = weather_df.iloc[day_idx]
            
            defect = random.choice(defect_types)
            
            # PATRÓN MATEMÁTICO:
            base_sev = (plane["age_years"] / 25.0) * 3 + (plane["flight_cycles"] / 30000.0) * 2
            
            severity = base_sev
            if defect == "Corrosión":
                severity += (weather_day["humidity_pct"] / 80.0) * 4 * plane["corrosion_factor"]
            elif defect == "Pelado-Pintura":
                severity += (weather_day["uv_index"] / 11.0) * 3 + (weather_day["dust_pm10"] / 50.0) * 2
            elif defect == "Micro-fisura":
                severity += (plane["flight_cycles"] / 30000.0) * 5 
                
            # Ruido estocástico
            severity += np.random.normal(0, 1.5)
            severity = np.clip(severity, 0, 10)
            
            # Estructura del JSON de Edge (Simulado)
            payload = {
                "timestamp": weather_day["timestamp"],
                "date_str": weather_day["date_str"],
                "aircraft_id": plane["id"],
                "model": plane["model"],
                "age_years": round(plane["age_years"], 1),
                "flight_cycles": plane["flight_cycles"],
                "defect": defect,
                "detected_severity": round(severity, 2),
                "location_on_fuselage": random.choice(["Ala-Izquierda", "Cola", "Motor-Derecho", "Fuselaje-Superior"]),
                "camera_confidence": round(random.uniform(0.85, 0.99), 2),
                "edge_device": f"JETSON_PRO_{random.randint(1, 10)}"
            }
            f.write(json.dumps(payload) + "\n")

    print(f"[INGENIERÍA DATOS] Generados 5000 eventos de inspección para entrenamiento ML.")

if __name__ == "__main__":
    generate_fleet_history_pro()
