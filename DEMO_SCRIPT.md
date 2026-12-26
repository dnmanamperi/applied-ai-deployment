# 5-Minute Demonstration Playbook & Presentation Script

**Project:** Smart Grid Transformer Temperature Forecasting with Autoencoder Anomaly Detection & AI Dispatch  
**Course:** Continuous Assessment in Applied AI Deployment (MSc in Data Science and AI, University of Moratuwa)  
**Dataset:** Real-world benchmark ETDataset (`ETTh1.csv`) — 17,420 hourly observations  
**Target Video Duration:** $\le 5$ Minutes  

---

## 🕒 Timestamp Breakdown & Script

### 0:00 – 0:45 | Introduction & Problem Overview
- **What to show on screen:** Open the repository `README.md` and display the **Architecture Diagram**.
- **Spoken script:**
  > *"Hello, this is my demonstration for the Continuous Assessment in Applied AI Deployment. My project implements a Smart Grid Transformer Temperature Forecasting and Anomaly Detection System using the benchmark ETTh1 dataset.*  
  > *In transmission grids, preventing transformer overheating and sudden insulation breakdown requires accurate continuous multi-step forecasting and unsupervised anomaly detection. Our pipeline implements PyTorch Multi-Head Self-Attention Transformers and LSTMs for 6-hour oil temperature forecasting, an LSTM Autoencoder for sequence anomaly scoring, automated evaluation gates, model registry governance, authenticated FastAPI serving, and an LLM dispatch engine with PII masking and safety guardrails."*

---

### 0:45 – 1:45 | Deep Learning Pipeline, Evaluation Gate & Failure Handling
- **What to show on screen:** Terminal showing execution of the training and evaluation gate.
- **Commands to run / show:**
  ```bash
  # 1. Train the deep learning models (Transformer, LSTM, Autoencoder)
  uv run python src/train.py --version 2.0.0

  # 2. Evaluate against quality gate thresholds (MAE <= 2.5 C, RMSE <= 3.5 C, R2 >= 0.50)
  uv run python src/evaluate.py --version 2.0.0 --enforce-gate
  ```
- **Spoken script:**
  > *"Here is our evaluation-based model registration gate. For our deep learning models on held-out test data, our Transformer Forecaster achieves an MAE of 1.037°C, an RMSE of 1.408°C, and an R-squared of 0.7538, decisively outperforming the baseline and comfortably passing our evaluation gate thresholds of MAE under 2.5°C and R-squared above 0.50.*  
  > *The Autoencoder flags 130 anomalous sequence windows above the 95th percentile reconstruction error threshold. If a candidate fails any gate metric, the pipeline terminates with exit code 1 to block registration."*

---

### 1:45 – 2:45 | Model Registry Approval & CI/CD Deployment
- **What to show on screen:** GitHub repository `.github/workflows/ci.yml` and `.github/workflows/deploy.yml`, and the Registry manifest (`artifacts/registry/registry_manifest.json`).
- **Commands to run / show:**
  ```bash
  # Register, approve, and promote
  uv run python src/registry.py register --version 2.0.0 --artifact artifacts/checkpoints/transformer_v2.0.0.pt --eval-report results/evaluation/dl_evaluation_report_v2.0.0.json
  uv run python src/registry.py approve --version 2.0.0 --approver "Lead-Grid-Operations-Engineer"
  uv run python src/registry.py promote --version 2.0.0
  uv run python src/registry.py status
  ```
- **Spoken script:**
  > *"Upon passing the gate, the model enters the registry in `PENDING_MANUAL_APPROVAL` status. A designated lead engineer reviews and signs off approval. Our separate GitHub Actions CD workflow triggers independently to promote and deploy only approved versions to production."*

---

### 2:45 – 3:45 | Web Dashboard & Authenticated API Serving
- **What to show on screen:** Open [http://127.0.0.1:8000](http://127.0.0.1:8000) (Dashboard) in the browser, demonstrate selecting presets (Normal, Overheat, Sensor Anomaly), toggle active forecaster between Transformer and LSTM, run inference to show live Chart.js trajectory, then show Swagger UI at `/docs` with API key authorization.
- **Commands to run / show:**
  ```bash
  # Start the web dashboard and API server
  uv run uvicorn src.serve:app --host 127.0.0.1 --port 8000 --reload

  # Optional CLI test: Unauthenticated request (demonstrating 401 Unauthorized rejection)
  curl -i -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{}"
  ```
- **Spoken script:**
  > *"The deployed API features an interactive diagnostic dashboard and Swagger documentation at `/docs`. In the dashboard, operators can switch active deep learning forecasters between our Multi-Head Attention Transformer and LSTM, choose from preloaded telemetry scenarios, and run one-click real-time inference with interactive Chart.js trajectory visualization.*  
  > *All endpoints enforce strict API key authentication—unauthenticated calls are rejected with HTTP 401. If a rollback is ever needed, the registry switches pointers to a previously approved version and verifies response via smoke probes."*

---

### 3:45 – 5:00 | Foundation Model Integration, PII Sanitization & Failure Handling
- **What to show on screen:** Run the integrated diagnosis pipeline:
  ```bash
  uv run python src/pipeline.py
  ```
- **Spoken script:**
  > *"Finally, we observe downstream Foundation Model integration for incident dispatch.*  
  > *Before sending telemetry and operator notes to the LLM, our sensitive data sanitization engine strips all technician names, operator phone numbers, substation passwords, and exact GPS coordinates to protect critical grid security.*  
  > *The LLM generates structured IEEE C57 switching orders, verified by Pydantic schema validation and electrical safety guardrails.*  
  > *In the event of an upstream API outage or timeout, our safe dependency circuit breaker automatically catches the fault and serves a deterministic, certified IEEE emergency isolation plan, ensuring zero downtime for field safety crews. Thank you!"*
