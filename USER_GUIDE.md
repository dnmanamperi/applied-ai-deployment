# 📖 Smart Grid Transformer Diagnostics — User & API Guide

This guide explains how to interact with the Transformer Oil Temperature Forecasting and Autoencoder Anomaly Detection system, both via the interactive graphical dashboard and the REST API.

---

## 🌐 1. Interactive Graphical Web Dashboard (`/dashboard` or `/`)

The service provides a modern web interface with real-time Chart.js visualizations, preloaded sample telemetry, and one-click inference.

### How to Run:
```bash
uv run uvicorn src.serve:app --host 127.0.0.1 --port 8000 --reload
```
Open your browser at: **[http://127.0.0.1:8000](http://127.0.0.1:8000)** (or `http://127.0.0.1:8000/dashboard`).

### Features:
1. **Interactive Timeline Chart**: Displays the past 24 hours of actual oil temperature ($OT$) connected smoothly to the deep learning Transformer's 6-hour forward predictions.
2. **Diagnostic KPI Cards**:
   - **Operational Status**: `NORMAL`, `THERMAL_WARNING`, or `CRITICAL_OVERHEAT_EMERGENCY`.
   - **Max Peak Forecast**: Displays the maximum predicted temperature across the forecast horizon.
   - **Autoencoder Anomaly Score**: Shows telemetry reconstruction Mean Squared Error (MSE) compared against the dynamic 95th-percentile anomaly threshold.
   - **Active Model Version**: Confirms the active checkpoint (`v2.0.0`).
3. **Preloaded Diagnostic Scenarios**:
   - **Scenario 1: Normal Base Load**: Standard operating conditions (~32°C–38°C).
   - **Scenario 2: Overheat Thermal Spike**: Severe high electrical loading telemetry that pushes oil temperature into critical warning regimes.
   - **Scenario 3: Sensor Drift Anomaly**: Telemetry containing sequence abnormalities that trigger Autoencoder reconstruction flags.
   - **Scenario 4: Critical Peak Emergency**: Extreme load escalation breaching safe transformer thermal limits ($>85^\circ\text{C}$).
4. **Dynamic Active Forecaster Selection**:
   - Toggle between **Transformer Forecaster** (Multi-Head Self-Attention, Week 7) and **LSTM Forecaster** (Recurrent Sequence, Week 6) in real time directly from the dropdown selector.
5. **Custom Substation & Transformer IDs**: Test multi-asset dispatching on the fly.

---

## 📑 2. Swagger / OpenAPI Documentation (`/docs`)

For programmatic inspection and raw REST requests:
- URL: **[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)**

### Authentication:
The API is secured with token verification:
- Click the green **Authorize 🔓** button at the top right.
- In the `APIKeyHeader (apiKey)` box, enter:
  ```text
  substation-secret-key-2026
  ```
- Click **Authorize**, then **Close**.

### Available Endpoints:
1. **`GET /health`**:
   - Returns service health, active forecaster type, and model version.
   - Requires no authentication.
2. **`POST /predict`**:
   - Ingests a 24-hour sliding window of ETTh1 load and oil temperature records.
   - Computes cyclical time embeddings (`hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`), standardizes inputs, and runs Transformer multi-horizon forecasting alongside LSTM Autoencoder anomaly evaluation.
   - Returns predicted temperature trajectory, peak temperature, reconstruction MSE, and operational status.

---

## 💻 3. Direct Terminal / cURL Example

You can query the authenticated endpoint from PowerShell or Bash:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: substation-secret-key-2026" \
  -d '{
    "substation_id": "SUB-HV-401",
    "transformer_id": "TR-TX-02",
    "window": [
      {"date": "2018-06-26 00:00:00", "HUFL": 6.2, "HULL": 2.3, "MUFL": 4.4, "MULL": 1.8, "LUFL": 2.2, "LULL": 0.9, "OT": 33.9},
      {"date": "2018-06-26 01:00:00", "HUFL": 6.3, "HULL": 2.3, "MUFL": 4.5, "MULL": 1.8, "LUFL": 2.2, "LULL": 0.9, "OT": 34.2},
      {"date": "2018-06-26 02:00:00", "HUFL": 6.4, "HULL": 2.3, "MUFL": 4.6, "MULL": 1.8, "LUFL": 2.2, "LULL": 0.9, "OT": 34.5},
      {"date": "2018-06-26 03:00:00", "HUFL": 6.4, "HULL": 2.4, "MUFL": 4.6, "MULL": 1.9, "LUFL": 2.3, "LULL": 0.9, "OT": 34.8},
      {"date": "2018-06-26 04:00:00", "HUFL": 6.5, "HULL": 2.4, "MUFL": 4.7, "MULL": 1.9, "LUFL": 2.3, "LULL": 1.0, "OT": 35.1},
      {"date": "2018-06-26 05:00:00", "HUFL": 6.6, "HULL": 2.4, "MUFL": 4.8, "MULL": 1.9, "LUFL": 2.3, "LULL": 1.0, "OT": 35.3},
      {"date": "2018-06-26 06:00:00", "HUFL": 6.7, "HULL": 2.5, "MUFL": 4.8, "MULL": 2.0, "LUFL": 2.4, "LULL": 1.0, "OT": 35.6},
      {"date": "2018-06-26 07:00:00", "HUFL": 6.7, "HULL": 2.5, "MUFL": 4.9, "MULL": 2.0, "LUFL": 2.4, "LULL": 1.0, "OT": 35.9},
      {"date": "2018-06-26 08:00:00", "HUFL": 6.8, "HULL": 2.6, "MUFL": 4.9, "MULL": 2.0, "LUFL": 2.4, "LULL": 1.0, "OT": 36.1},
      {"date": "2018-06-26 09:00:00", "HUFL": 6.9, "HULL": 2.6, "MUFL": 5.0, "MULL": 2.1, "LUFL": 2.4, "LULL": 1.1, "OT": 36.4},
      {"date": "2018-06-26 10:00:00", "HUFL": 7.0, "HULL": 2.6, "MUFL": 5.1, "MULL": 2.1, "LUFL": 2.5, "LULL": 1.1, "OT": 36.7},
      {"date": "2018-06-26 11:00:00", "HUFL": 7.0, "HULL": 2.7, "MUFL": 5.1, "MULL": 2.1, "LUFL": 2.5, "LULL": 1.1, "OT": 37.0},
      {"date": "2018-06-26 12:00:00", "HUFL": 7.1, "HULL": 2.7, "MUFL": 5.2, "MULL": 2.2, "LUFL": 2.5, "LULL": 1.1, "OT": 37.3},
      {"date": "2018-06-26 13:00:00", "HUFL": 7.2, "HULL": 2.7, "MUFL": 5.3, "MULL": 2.2, "LUFL": 2.6, "LULL": 1.1, "OT": 37.5},
      {"date": "2018-06-26 14:00:00", "HUFL": 7.3, "HULL": 2.8, "MUFL": 5.3, "MULL": 2.2, "LUFL": 2.6, "LULL": 1.2, "OT": 37.8},
      {"date": "2018-06-26 15:00:00", "HUFL": 7.3, "HULL": 2.8, "MUFL": 5.4, "MULL": 2.3, "LUFL": 2.6, "LULL": 1.2, "OT": 38.0},
      {"date": "2018-06-26 16:00:00", "HUFL": 7.4, "HULL": 2.8, "MUFL": 5.5, "MULL": 2.3, "LUFL": 2.7, "LULL": 1.2, "OT": 38.3},
      {"date": "2018-06-26 17:00:00", "HUFL": 7.5, "HULL": 2.9, "MUFL": 5.5, "MULL": 2.3, "LUFL": 2.7, "LULL": 1.2, "OT": 38.5},
      {"date": "2018-06-26 18:00:00", "HUFL": 7.6, "HULL": 2.9, "MUFL": 5.6, "MULL": 2.4, "LUFL": 2.7, "LULL": 1.2, "OT": 38.8},
      {"date": "2018-06-26 19:00:00", "HUFL": 7.6, "HULL": 2.9, "MUFL": 5.7, "MULL": 2.4, "LUFL": 2.7, "LULL": 1.3, "OT": 39.0},
      {"date": "2018-06-26 20:00:00", "HUFL": 7.7, "HULL": 3.0, "MUFL": 5.7, "MULL": 2.4, "LUFL": 2.8, "LULL": 1.3, "OT": 39.2},
      {"date": "2018-06-26 21:00:00", "HUFL": 7.7, "HULL": 3.0, "MUFL": 5.8, "MULL": 2.5, "LUFL": 2.8, "LULL": 1.3, "OT": 39.4},
      {"date": "2018-06-26 22:00:00", "HUFL": 7.8, "HULL": 3.1, "MUFL": 5.8, "MULL": 2.5, "LUFL": 2.8, "LULL": 1.3, "OT": 39.6},
      {"date": "2018-06-26 23:00:00", "HUFL": 7.8, "HULL": 3.1, "MUFL": 5.9, "MULL": 2.5, "LUFL": 2.9, "LULL": 1.4, "OT": 39.8}
    ]
  }'
```
