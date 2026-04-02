import pandas as pd
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns

def run_aero_analysis():
    # 1. Load Data (Simulating a Spark DataFrame read)
    weather_path = "/Users/george/.gemini/antigravity/scratch/aero_scan_ai/backend/weather_history.csv"
    inspections_path = "/Users/george/.gemini/antigravity/scratch/aero_scan_ai/backend/fleet_inspection_history.jsonl"
    
    if not os.path.exists(weather_path) or not os.path.exists(inspections_path):
        print("[ERROR] Data files missing. Run simulators first.")
        return

    weather_df = pd.read_csv(weather_path)
    weather_df['date'] = pd.to_datetime(weather_df['timestamp']).dt.date
    
    # Load JSONL into DataFrame
    inspect_data = []
    with open(inspections_path, "r") as f:
        for line in f:
            inspect_data.append(json.loads(line))
    inspect_df = pd.DataFrame(inspect_data)
    inspect_df['date'] = pd.to_datetime(inspect_df['timestamp']).dt.date
    
    # 2. Big Data Join (Connecting Edge Vision results with Environment Context)
    merged_df = pd.merge(inspect_df, weather_df, on='date')
    
    print(f"\n[ANALYSIS] Total events analyzed: {len(merged_df)}")
    
    # 3. Analyze Patterns
    # Does UV high index correlate with Paint-Peel?
    paint_peel_analysis = merged_df[merged_df['defect'] == 'Paint-Peel'].copy()
    correlation_uv = paint_peel_analysis[['severity', 'uv_index']].corr().iloc[0,1]
    
    # Does Humidity correlate with Corrosion?
    corrosion_analysis = merged_df[merged_df['defect'] == 'Corrosion'].copy()
    correlation_humidity = corrosion_analysis[['severity', 'humidity_pct']].corr().iloc[0,1]
    
    print("-" * 40)
    print(f"[*] Statistical Insight: Corrosion vs Humidity Corr: {correlation_humidity:.2f}")
    print(f"[*] Statistical Insight: Paint-Peel vs UV-Index Corr: {correlation_uv:.2f}")
    print("-" * 40)
    
    # 4. Predictive Maintenance Alert (Top 5 At-Risk Aircraft)
    at_risk = merged_df.groupby('aircraft_id')['severity'].sum().sort_values(ascending=False).head(5)
    print("\n[PREDICTIVE ALERT] Aircraft requiring immediate maintenance:")
    for a_id, score in at_risk.items():
        print(f"  -> Tail ID: {a_id} | Risk Score: {score}")

    # (Note: In a real dashboard, we'd export these to a visual format)
    merged_df.to_csv("/Users/george/.gemini/antigravity/scratch/aero_scan_ai/backend/final_analytics_results.csv", index=False)
    print(f"\n[INFO] Comprehensive report exported to: /backend/final_analytics_results.csv")

if __name__ == "__main__":
    run_aero_analysis()
