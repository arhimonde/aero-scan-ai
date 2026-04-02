import pandas as pd
import numpy as np
import datetime
import os

def generate_teruel_weather(days=365):
    """
    Generates a realistic set of weather data for Teruel Airport (PLATA).
    Teruel is known for: High UV, low humidity, extreme temperature swings.
    """
    start_date = datetime.datetime.utcnow() - datetime.timedelta(days=days)
    dates = [start_date + datetime.timedelta(days=i) for i in range(days)]
    
    # Teruel profile: 
    # Temp: -10 to 40 C
    # Humidity: 15% to 50%
    # UV Index: 1 to 11
    
    temps = np.random.uniform(-5, 38, days)
    humidity = np.random.uniform(10, 45, days)
    uv_index = np.random.uniform(2, 11, days)
    wind_speed = np.random.uniform(5, 60, days) # Wind is a factor for dust/abrasion
    
    weather_df = pd.DataFrame({
        "timestamp": dates,
        "temp_c": temps,
        "humidity_pct": humidity,
        "uv_index": uv_index,
        "wind_kmh": wind_speed,
        "location": "TERUEL_PLATA"
    })
    
    output_path = "/Users/george/.gemini/antigravity/scratch/aero_scan_ai/backend/weather_history.csv"
    weather_df.to_csv(output_path, index=False)
    print(f"[BIG DATA] Generated {days} days of weather logs for Teruel. Path: {output_path}")

if __name__ == "__main__":
    generate_teruel_weather()
