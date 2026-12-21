# Grid Substation Transformer Fault Diagnostic & AI Dispatch

[![Continuous Assessment](https://img.shields.io/badge/Course-MSc%20in%20Data%20Science%20%26%20AI-blue)](https://uom.lk)
[![Module](https://img.shields.io/badge/Assessment-Applied%20AI%20Deployment-green)]()
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

An end-to-end production AI deployment architecture combining a custom machine learning model for high-voltage substation transformer fault classification with a guardrailed foundation model for automated electrical switching orders, safety protocol handovers, and failure-resilient incident dispatch.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph Data & Training Pipeline
        A[Synthetic Telemetry Generator\nIEEE C57 Standard] --> B[Model Training Pipeline\nStandardScaler + Random Forest]
        B --> C[Candidate Model Artifact\nv1.0.0]
        C --> D{Evaluation Gate\nF1 >= 0.85\nArcing Recall >= 0.90\nAccuracy >= 0.88}
        D -- Reject --> E[Block Registration & Terminate CI]
        D -- Pass --> F[Model Registry\nPENDING_MANUAL_APPROVAL]
    end

    subgraph Governance & CI/CD
        F --> G[Lead Engineer Manual Review]
        G --> H[Model Status: APPROVED]
        H --> I[CD Workflow\nDeploy Approved Model]
    end

    subgraph Serving & Authenticated Inference
        I --> J[Containerized FastAPI Service]
        K[Grid Telemetry Client] -->|X-API-Key / Bearer Token| J
        J --> L[Real-Time Fault Prediction\ne.g., ARCING_FAULT]
    end

    subgraph Foundation Model Safety & Dispatch
        L --> M[Operator Handover Notes]
        M --> N[Sensitive Data Sanitizer\nPII, Passwords, Coordinates Redaction]
        N --> O[Managed Foundation Model\nGemini API]
        O --> P[Pydantic Schema Validation]
        P --> Q[IEEE Electrical Guardrails Check]
        Q -- Passed --> R[Structured Switching Dispatch Plan]
        O -. Network Timeout / Outage .-> S[Circuit Breaker Fallback]
        Q -. Guardrail Violation .-> S
        S --> T[Deterministic IEEE Offline Template]
    end
```

---

## 📋 Rubric Mapping & Verification Checklist

| Assessment Criteria | Marks | Implementation & Evidence File |
|---|---|---|
| **Automated cloud ML pipeline** | 10 | [`src/train.py`](file:///C:/Users/User/Documents/GitHub/grid-fault-applied-ai-deployment/src/train.py), [`src/evaluate.py`](file:///C:/Users/User/Documents/GitHub/grid-fault-applied-ai-deployment/src/evaluate.py), [`.github/workflows/ci.yml`](file:///C:/Users/User/Documents/GitHub/grid-fault-applied-ai-deployment/.github/workflows/ci.yml) |
| **Evaluation gate & failure test** | 10 | [`src/evaluate.py`](file:///C:/Users/User/Documents/GitHub/grid-fault-applied-ai-deployment/src/evaluate.py) (blocks degraded candidates with exit code 1) |
| **Model registry, versioning & approval** | 10 | [`src/registry.py`](file:///C:/Users/User/Documents/GitHub/grid-fault-applied-ai-deployment/src/registry.py), [`artifacts/registry/registry_manifest.json`](file:///C:/Users/User/Documents/GitHub/grid-fault-applied-ai-deployment/artifacts/registry/registry_manifest.json) |
| **Separate CI/CD deployment workflow** | 10 | [`.github/workflows/deploy.yml`](file:///C:/Users/User/Documents/GitHub/grid-fault-applied-ai-deployment/.github/workflows/deploy.yml) (dispatches only for `APPROVED` packages) |
| **Authenticated inference & verification** | 7 | [`src/serve.py`](file:///C:/Users/User/Documents/GitHub/grid-fault-applied-ai-deployment/src/serve.py) (verifies `X-API-Key` & rejects 401s) |
| **Rollback strategy & verification** | 3 | [`src/registry.py`](file:///C:/Users/User/Documents/GitHub/grid-fault-applied-ai-deployment/src/registry.py) (`rollback` command & verification smoke test) |
| **Foundation model integration** | 10 | [`src/foundation_model/client.py`](file:///C:/Users/User/Documents/GitHub/grid-fault-applied-ai-deployment/src/foundation_model/client.py) (IEEE C57 switching dispatch) |
| **Output validation** | 8 | [`src/foundation_model/schema.py`](file:///C:/Users/User/Documents/GitHub/grid-fault-applied-ai-deployment/src/foundation_model/schema.py) (Strict Pydantic schema validation) |
| **Sensitive data protection & PII** | 8 | [`src/foundation_model/pii_sanitizer.py`](file:///C:/Users/User/Documents/GitHub/grid-fault-applied-ai-deployment/src/foundation_model/pii_sanitizer.py) (redacts names, phones, credentials) |
| **Output safety & guardrails** | 8 | [`src/foundation_model/guardrails.py`](file:///C:/Users/User/Documents/GitHub/grid-fault-applied-ai-deployment/src/foundation_model/guardrails.py) (IEEE interlocking & PPE rules) |
| **Safe dependency failure handling** | 6 | [`src/foundation_model/fallback.py`](file:///C:/Users/User/Documents/GitHub/grid-fault-applied-ai-deployment/src/foundation_model/fallback.py) (Circuit breaker to deterministic template) |
| **Documentation & reproducibility** | 10 | [`PROPOSAL.md`](file:///C:/Users/User/Documents/GitHub/grid-fault-applied-ai-deployment/PROPOSAL.md), [`TECHNICAL_NOTE.md`](file:///C:/Users/User/Documents/GitHub/grid-fault-applied-ai-deployment/TECHNICAL_NOTE.md), [`DEMO_SCRIPT.md`](file:///C:/Users/User/Documents/GitHub/grid-fault-applied-ai-deployment/DEMO_SCRIPT.md) |

---

## 🚀 Quickstart & Reproduction Guide

### 1. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/User/grid-fault-applied-ai-deployment.git
cd grid-fault-applied-ai-deployment
pip install -r requirements.txt
cp .env.example .env
```

### 2. Generate Synthetic Telemetry Dataset
```bash
python src/dataset.py --samples 3000 --output data/transformer_telemetry.csv
```

### 3. Run Training and Evaluation Gate
```bash
# Train healthy candidate v1.0.0
python src/train.py --version 1.0.0

# Evaluate against quality thresholds (F1 >= 0.85, Arcing Recall >= 0.90)
python src/evaluate.py --model artifacts/models/transformer_fault_v1.0.0.joblib --enforce-gate
```

### 4. Verify Quality Gate Failure Handling (Local Test)
```bash
# Train an intentionally crippled model
python src/train.py --version 0.9.0-degraded --fail-mode

# Gate halts pipeline and returns exit code 1
python src/evaluate.py --model artifacts/models/transformer_fault_v0.9.0-degraded.joblib --enforce-gate
```

### 5. Model Registry & Release Lifecycle
```bash
# Register candidate package
python src/registry.py register --version 1.0.0 --artifact artifacts/models/transformer_fault_v1.0.0.joblib

# Lead Engineer approval transition
python src/registry.py approve --version 1.0.0 --approver "Lead-Grid-Operations-Engineer"

# Promote to active production
python src/registry.py promote --version 1.0.0

# Inspect registry state
python src/registry.py status
```

### 6. Start Authenticated API Service
```bash
uvicorn src.serve:app --host 127.0.0.1 --port 8000
```

### 7. Run Authenticated Inference
```bash
# Negative test: Unauthenticated request (returns 401 Unauthorized)
curl -i -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{}"

# Positive test: Authenticated request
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

### 8. Run End-to-End Incident Diagnosis with Guardrailed FM
```bash
python src/pipeline.py
```

---

## 🔒 Attribution & Ethics
- All datasets in `data/` are 100% synthetically simulated following IEEE C57 electrical engineering principles.
- No actual utility infrastructure or personally identifiable information (PII) is included.
- All code was authored specifically for the MSc in Data Science and AI Applied AI Deployment assessment.
