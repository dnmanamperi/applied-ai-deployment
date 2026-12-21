# 5-Minute Demonstration Playbook & Presentation Script

**Project:** Substation Transformer Fault Diagnostic & AI Dispatch  
**Course:** Continuous Assessment in Applied AI Deployment (MSc in Data Science and AI, University of Moratuwa)  
**Target Video Duration:** $\le 5$ Minutes  

---

## 🕒 Timestamp Breakdown & Script

### 0:00 – 0:45 | Introduction & Problem Overview
- **What to show on screen:** Open the repository `README.md` and display the **Architecture Diagram**.
- **Spoken script:**
  > *"Hello, this is my demonstration for the Continuous Assessment in Applied AI Deployment. My project implements an Automated Substation Transformer Fault Diagnostic and AI Dispatch System for electrical transmission grids.*  
  > *In high-voltage substations, early detection of transformer degradation—such as arcing, partial discharge, and thermal overheating—is critical to prevent explosions. Our system features a custom ML classification pipeline, an automated quality gate with strict safety thresholds, a versioned model registry, separate CI/CD workflows, authenticated API serving, and a guardrailed foundation model with PII sanitization and deterministic fallback handling."*

---

### 0:45 – 1:45 | Pipeline, Quality Gate & Degraded Model Failure Test
- **What to show on screen:** Terminal showing execution of the pipeline and the gate failure test.
- **Commands to run / show:**
  ```bash
  # 1. Train and evaluate a healthy candidate
  python src/train.py --version 1.0.0
  python src/evaluate.py --model artifacts/models/transformer_fault_v1.0.0.joblib --enforce-gate

  # 2. Demonstrate how the pipeline rejects a degraded model
  python src/train.py --version 0.9.0-degraded --fail-mode
  python src/evaluate.py --model artifacts/models/transformer_fault_v0.9.0-degraded.joblib --enforce-gate
  ```
- **Spoken script:**
  > *"Here is our evaluation-based model registration gate. For a healthy candidate, the model achieves 100% accuracy and 100% recall on safety-critical arcing faults, passing our thresholds of 88% accuracy and 90% arcing recall.*  
  > *Next, we demonstrate how the pipeline handles a model that fails criteria: running an intentionally degraded model triggers the quality gate, logging clear rejection reasons and terminating with exit code 1 to protect the registry from regressions."*

---

### 1:45 – 2:45 | Model Registry Approval & CI/CD Deployment
- **What to show on screen:** GitHub repository `.github/workflows/ci.yml` and `.github/workflows/deploy.yml`, then terminal or Registry manifest (`artifacts/registry/registry_manifest.json`).
- **Commands to run / show:**
  ```bash
  # Register, approve, and promote
  python src/registry.py register --version 1.0.0 --artifact artifacts/models/transformer_fault_v1.0.0.joblib
  python src/registry.py approve --version 1.0.0 --approver "Lead-Grid-Operations-Engineer"
  python src/registry.py promote --version 1.0.0
  python src/registry.py status
  ```
- **Spoken script:**
  > *"Upon passing the gate, the model enters the registry in `PENDING_MANUAL_APPROVAL` status. A lead engineer conducts audit review and signs off approval. Our separate GitHub Actions CD workflow triggers independently to promote and deploy only approved versions to production."*

---

### 2:45 – 3:45 | Authenticated API Inference & Rollback Verification
- **What to show on screen:** FastAPI server running and curl requests in terminal.
- **Commands to run / show:**
  ```bash
  # Unauthenticated request (demonstrating rejection)
  curl -i -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{}"

  # Authenticated request (demonstrating valid inference)
  curl -X POST http://127.0.0.1:8000/predict \
    -H "Content-Type: application/json" \
    -H "X-API-Key: substation-secret-key-2026" \
    -d '{
      "substation_id": "SUB-HV-401",
      "transformer_id": "TR-01",
      "voltage_kv": 125.0,
      "current_load_amps": 650.0,
      "thd_voltage_pct": 5.2,
      "neutral_current_amps": 22.0,
      "winding_temp_c": 91.0,
      "oil_temp_c": 76.0,
      "h2_ppm": 320.0,
      "ch4_ppm": 110.0,
      "c2h2_ppm": 55.0,
      "vibration_mms": 4.8
    }'
  ```
- **Spoken script:**
  > *"The deployed API enforces authentication. When an unauthenticated request is sent, it is immediately rejected with HTTP 401 Unauthorized. When authenticated using our API key, it returns the real-time prediction `ARCING_FAULT` along with the deployed `model_version: 1.0.0`. If a rollback is needed, the registry switches pointers to a previously approved version and verifies the response via a smoke probe."*

---

### 3:45 – 5:00 | Foundation Model Integration, PII Sanitization & Failure Handling
- **What to show on screen:** Run the integrated diagnosis script:
  ```bash
  python src/pipeline.py
  ```
- **Spoken script:**
  > *"Finally, we observe downstream Foundation Model integration for operational dispatch.*  
  > *Before sending telemetry and operator notes to the LLM, our sensitive data sanitization engine strips all technician names, operator phone numbers, substation passwords, and exact GPS coordinates to protect grid security.*  
  > *The LLM generates structured IEEE C57 switching orders, verified by Pydantic schema validation and electrical safety guardrails.*  
  > *In the event of an upstream API outage or timeout, our safe dependency circuit breaker automatically catches the fault and serves a deterministic, certified IEEE emergency isolation plan, ensuring zero downtime for field safety crews. Thank you!"*
