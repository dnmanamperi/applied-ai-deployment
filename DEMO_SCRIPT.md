# 5-Minute Demonstration Playbook & Presentation Script

**Project:** Smart Grid Transformer Load & Temperature Forecasting with Autoencoder Anomaly Detection & AI Dispatch  
**Course:** Continuous Assessment in Applied AI Deployment (MSc in Data Science and AI, University of Moratuwa)  
**Dataset:** Real-world benchmark ETDataset (`ETTh1.csv`) — 17,420 hourly observations  
**Target Video Duration:** $\le 5$ Minutes  

---

## 🕒 Timestamp Breakdown & Script

### 0:00 – 0:45 | Introduction & Problem Overview
- **What to show on screen:** Open the repository `README.md` and display the **Architecture Diagram**.
- **Spoken script:**
  > *"Hello, this is my demonstration for the Continuous Assessment in Applied AI Deployment. My project implements a Smart Grid Transformer Load & Temperature Forecasting and Anomaly Detection System using the benchmark ETTh1 dataset.*  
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

### 2:45 – 3:45 | Authenticated API Inference & Rollback Verification
- **What to show on screen:** FastAPI server running and curl requests in terminal.
- **Commands to run / show:**
  ```bash
  # Unauthenticated request (demonstrating rejection)
  curl -i -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{}"

  # Authenticated request (demonstrating valid 24-step window inference)
  uv run python -c "
  import requests
  url = 'http://127.0.0.1:8000/predict'
  headers = {'X-API-Key': 'substation-secret-key-2026'}
  window = [{'date': f'2018-06-26 {i:02d}:00:00', 'HUFL': 5.8, 'HULL': 2.1, 'MUFL': 4.5, 'MULL': 1.8, 'LUFL': 2.2, 'LULL': 0.9, 'OT': 35.0} for i in range(24)]
  payload = {'substation_id': 'SUB-HV-401', 'transformer_id': 'TR-01', 'window': window}
  r = requests.post(url, json=payload, headers=headers)
  print(r.json())
  "
  ```
- **Spoken script:**
  > *"The deployed API enforces authentication. When an unauthenticated request is sent, it is immediately rejected with HTTP 401 Unauthorized. When authenticated with our API key, it ingests a 24-hour sequence and returns the 6-hour oil temperature forecast alongside the autoencoder anomaly detection flag. If a rollback is ever needed, the registry switches pointers to a previously approved version and verifies response via smoke probes."*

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
