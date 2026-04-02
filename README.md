# Aero-Scan AI 🛩️ | Hub Teruel PLATA

**Inspección Autónoma de Aeronaves y Mantenimiento Predictivo mediante IA de Borde (Edge AI) y Machine Learning.**

Diseñado específicamente para el contexto de **Tarmac Aerosave (Aeropuerto de Teruel)**, este proyecto demuestra un sistema de automatización MRO (Mantenimiento, Reparación y Revisión) de alto rendimiento, optimizado para la gestión de activos en almacenamiento de larga duración.

## 🚀 Innovaciones Clave
1.  **Pipeline Edge-to-Cloud**: Simulación de dispositivos **NVIDIA Jetson Orin Nano** realizando detección de objetos (corrosión, pelado de pintura, micro-fisuras) en tiempo real para minimizar el ancho de banda y latencia.
2.  **Análisis Predictivo con Machine Learning**: Utiliza `scikit-learn` (Random Forest) aplicado a los datos ambientales específicos de la plataforma PLATA (Índice UV, Humedad, Polvo en suspensión PM10) para predecir la severidad de defectos futuros.
3.  **Simulación de Telemetría IoT**: Generación matemática de ciclos de vuelo, edad de la aeronave y respuesta de materiales compuestos a la exposición prolongada en el clima árido de Teruel.
4.  **Panel de Control Premium**: Un dashboard avanzado en Streamlit con estilo "Glassmorphism" e integración de mapas Plotly, listo para centros de control operativos.

## 🛠 Stack Tecnológico
- **Computación IA**: NVIDIA Jetson Orin Nano Super (40 TOPS).
- **Machine Learning**: `scikit-learn` (Random Forest), `pandas`, `numpy`.
- **Visualización**: `streamlit`, `plotly` (MapBox & Gráficos Interactivos), CSS Personalizado.

## 🚁 Integración de Hardware Propuesta (UAV/Drones)
Aunque este repositorio simula el flujo de datos para demostrar el backend de Big Data, el hardware físico está diseñado para:
- **Plataforma Drone**: Kit de desarrollo Holybro X500 (chasis estable de 450mm).
- **Controlador de Vuelo**: Pixhawk 4 / 6C operando con **PX4 Autopilot**.
- **Sensores de Visión**: Cámara Arducam IMX477 MIPI-CSI conectada directamente a la Jetson para procesamiento sin latencia.
- **Protocolo**: MAVLink para el intercambio de datos de posición y telemetría entre el dron y el núcleo central de datos.

## ⚙️ Cómo Ejecutar
1. Generar los datos complejos de flota y entorno:
   ```bash
   python3 simulator/weather_generator_pro.py
   python3 simulator/inspection_history_generator_pro.py
   ```
2. Entrenar el Motor de IA (Predictivo):
   ```bash
   python3 backend/train_ml_model.py
   ```
3. Lanzar el Centro de Control:
   ```bash
   python3 -m streamlit run dashboard/app_pro.py
   ```

## 📈 Valor de Negocio para Tarmac Teruel
- **Transición del Mantenimiento Reactivo al Predictivo**: Ahorro de miles de euros al anticipar fallos estructurales antes de que ocurran.
- **Optimización de Recursos**: Priorización automática de inspecciones basada en el riesgo real calculado por IA.
- **Eficiencia en Reciclaje "Verde"**: Identificación automatizada de componentes reutilizables durante el desmantelamiento de aeronaves.

---
*Proyecto final de carrera enfocado en la automatización y digitalización del sector aeronáutico.*
