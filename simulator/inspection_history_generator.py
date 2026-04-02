import json
import random
import datetime
import os

def generate_fleet_history(aircraft_count=50, events_per_aircraft=200):
    """
    Generates a large-scale Big Data dataset:
    - 50 aircraft (Airbus A320, Boeing 737, A380 etc.)
    - 200 inspections per aircraft
    - Detailed metadata for Big Data analysis
    """
    aircraft_models = ["A320", "B737", "A380", "A350", "B777"]
    defect_types = ["Corrosion", "Micro-Crack", "Paint-Peel", "Bird-Nest", "Fastener-Loose"]
    
    output_path = "/Users/george/.gemini/antigravity/scratch/aero_scan_ai/backend/fleet_inspection_history.jsonl"
    
    start_date = datetime.datetime.utcnow() - datetime.timedelta(days=365)
    
    print(f"[BIG DATA] Generating historical logs for {aircraft_count} aircraft...")
    
    with open(output_path, "w") as f:
        for a_id in range(aircraft_count):
            model = random.choice(aircraft_models)
            registration = f"EC-{random.randint(100, 999)}"
            
            for ev in range(events_per_aircraft):
                # Date for this inspection event
                event_date = start_date + datetime.timedelta(days=random.randint(0, 365), hours=random.randint(0, 23))
                
                # Check for defects with logic: some models are more prone to certain defects
                if random.random() > 0.8: # 20% detection rate
                    defect = random.choice(defect_types)
                    # Artificially increase corrosion for A320s stored longer
                    severity = random.randint(1, 5)
                    if model == "A320" and defect == "Corrosion":
                        severity += 2 # Simulation bias for analysis
                    
                    payload = {
                        "timestamp": event_date.isoformat(),
                        "aircraft_id": registration,
                        "model": model,
                        "defect": defect,
                        "severity": severity,
                        "location_on_fuselage": random.choice(["Wing-Left", "Tail", "Engine-Right", "Nose"]),
                        "captured_by": f"JETSON_{random.randint(1, 5)}"
                    }
                    f.write(json.dumps(payload) + "\n")

    print(f"[BIG DATA] Done! Generated ~{aircraft_count * events_per_aircraft * 0.2} detection events in: {output_path}")

if __name__ == "__main__":
    generate_fleet_history()
