# Aero-Scan AI 🛩️ | Teruel PLATA Hub

**Autonomous Aircraft Inspection & Predictive Maintenance using Edge AI and Machine Learning.**

Designed for the **Tarmac Aerosave (Teruel)** context, this project demonstrates a high-performance MRO (Maintenance, Repair, and Overhaul) automation system, built completely from scratch using Modern Data Engineering and Machine Learning practices.

## 🚀 Key Innovations
1. **Edge-to-Cloud Pipeline**: Simulates NVIDIA Jetson Orin Nano devices performing object detection (corrosion, paint-peeling) on the edge to minimize bandwidth.
2. **Machine Learning Predictive Analytics**: Uses `scikit-learn` (Random Forest Regressor) applied to the specific environmental dataset from Teruel (UV Index, Humidity, Dust PM10) to accurately predict future defect severity.
3. **Complex Telemetry Simulation**: Mathematical generation of flight cycles, aircraft age, and composite material response to environmental factors.
4. **Premium Control Dashboard**: A highly polished, multi-tab Streamlit dashboard with custom glassmorphism styling and Plotly mapbox integrations, ready for industrial control rooms.

## 🛠 Tech Stack
- **Edge AI Computer**: NVIDIA Jetson Orin Nano Super (40 TOPS) for real-time video processing.
- **Machine Learning**: `scikit-learn` (RandomForest), `pandas`, `numpy`.
- **Visualization**: `streamlit`, `plotly` (MapBox & Interactive Charts), Custom CSS.

## 🚁 Proposed Hardware Integration (UAV/Drone Setup)
While this repository simulates the data feed to demonstrate the Big Data backend, the physical hardware deployment is designed as follows:
- **Drone Platform**: Holybro S500 V2 / X500 V2 Development Kit (stable 450mm frame).
- **Flight Controller**: Pixhawk 4 / 6C running **PX4 Autopilot**.
- **Computer Vision Hardware**: Arducam IMX477 MIPI-CSI camera connected directly to the Jetson Orin Nano.
- **Protocol**: The Jetson Orin acts as the Companion Computer, processing the video stream via TensorRT and sending MAVLink positioning data and defect metadata to the central Big Data cluster.

## ⚙️ How to Run
1. Generate the complex environmental and fleet data:
   ```bash
   python3 simulator/weather_generator_pro.py
   python3 simulator/inspection_history_generator_pro.py
   ```
2. Train the Machine Learning Model (Predictive Engine):
   ```bash
   python3 backend/train_ml_model.py
   ```
3. Launch the Control Center Dashboard:
   ```bash
   streamlit run dashboard/app_pro.py
   ```

## 📈 Business Value for Tarmac Teruel
- Transitioning from **Reactive Maintenance** to **Predictive Analytics**.
- Correlating the unique arid conditions of the Teruel plateau with aircraft aging cycles.
- Automated defect prioritization based on real AI models, reducing downtime and optimizing the recycling workflow.

---
*Created as a capstone engineering project demonstrating full-stack IoT and AI integrations for the aviation sector.*
