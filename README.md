# Grid Substation Transformer Temperature Forecasting with Autoencoder Anomaly Detection & AI Dispatch

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9?logo=astral&logoColor=white)](https://github.com/astral-sh/uv)
[![PyTorch](https://img.shields.io/badge/Deep%20Learning-PyTorch%202.0+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/API%20Framework-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Pydantic](https://img.shields.io/badge/Validation-Pydantic%20v2-E92063?logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![GitHub Actions](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](https://github.com/features/actions)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

An end-to-end production AI deployment architecture combining PyTorch Deep Learning models (Multi-Head Self-Attention Transformer, LSTM Forecaster, and LSTM Autoencoder) trained on the real-world **ETTh1** benchmark (17,420 hourly records) with an automated evaluation gate, model registry governance, authenticated FastAPI serving, and a guardrailed foundation model for electrical switching orders and failure-resilient incident dispatch.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph Data & Training Pipeline
        A[ETTh1 Benchmark Dataset\nPublic Time Series] --> B[Sliding-Window Pipeline\nStandardScaler + Time Features]
        B --> C[Candidate DL Forecaster\nTransformer & Autoencoder v2.0.0]
        D{Evaluation Gate\nMAE <= 2.5 C\nRMSE <= 3.5 C\nR2 >= 0.50}
        C --> D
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
        J --> L[Real-Time 6h Oil Temp Forecast\n& Autoencoder Anomaly Flag]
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

### 1. MLOps Core & CI/CD Pipelines
- **Automated Cloud ML Pipeline**
  - **Source Path**: [`src/train.py`](src/train.py), [`src/evaluate.py`](src/evaluate.py), [`.github/workflows/ci.yml`](.github/workflows/ci.yml)
  - **Implementation**: Automated ingestion of ETTh1 data, deep learning model training (Transformer & LSTM), autoencoder anomaly detection, and artifact generation.
- **Evaluation Gate & Quality Threshold Verification**
  - **Source Path**: [`src/evaluate.py`](src/evaluate.py)
  - **Implementation**: Enforces quality gates ($MAE \le 2.0^\circ\text{C}$, $R^2 \ge 0.60$); blocks degraded candidate models by terminating with exit code 1.
- **Separate CI/CD Deployment Workflow**
  - **Source Path**: [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml)
  - **Implementation**: Isolated CD pipeline triggering strictly when a candidate model package is marked `APPROVED`.

### 2. Model Governance & Production Inference
- **Model Registry, Versioning & Release Governance**
  - **Source Path**: [`src/registry.py`](src/registry.py), [`artifacts/registry/registry_manifest.json`](artifacts/registry/registry_manifest.json)
  - **Implementation**: Immutable state machine governing lifecycle stages (`PENDING_MANUAL_APPROVAL` $\rightarrow$ `APPROVED` $\rightarrow$ `ACTIVE_PRODUCTION`).
- **Rollback Strategy & Health Verification**
  - **Source Path**: [`src/registry.py`](src/registry.py)
  - **Implementation**: Automated rollback mechanism to instantly re-promote previous stable production models with post-rollback smoke tests.
- **Secure Authenticated Inference Service**
  - **Source Path**: [`src/serve.py`](src/serve.py)
  - **Implementation**: High-performance FastAPI endpoint with mandatory `X-API-Key` authentication rejecting unauthorized access (HTTP 401).

### 3. Foundation Model & LLM System Reliability
- **Domain-Specific Foundation Model Integration**
  - **Source Path**: [`src/foundation_model/client.py`](src/foundation_model/client.py)
  - **Implementation**: Generates structured, emergency electrical switching procedure dispatches compliant with IEEE C57.
- **Strict Output Schema Validation**
  - **Source Path**: [`src/foundation_model/schema.py`](src/foundation_model/schema.py)
  - **Implementation**: Strongly-typed Pydantic schemas validating nested switching steps, safety requirements, and equipment identifiers.
- **Data Privacy, PII Sanitization & Security**
  - **Source Path**: [`src/foundation_model/pii_sanitizer.py`](src/foundation_model/pii_sanitizer.py)
  - **Implementation**: Pre-prompt data scrubber sanitizing engineer identities, contact numbers, and internal IP/credential details before dispatch.
- **Operational Safety Guardrails**
  - **Source Path**: [`src/foundation_model/guardrails.py`](src/foundation_model/guardrails.py)
  - **Implementation**: Automated validation enforcing IEEE electrical safety constraints, PPE requirements, and bus interlocking sequence logic.
- **Resilient Fallback & Safe Failure Handling**
  - **Source Path**: [`src/foundation_model/fallback.py`](src/foundation_model/fallback.py)
  - **Implementation**: Fault-tolerant circuit breaker pattern that instantly falls back to deterministic IEEE-compliant offline procedures on network outage or guardrail violations.

### 4. Technical Rigor & Reproducibility
- **Comprehensive Documentation & Reproduction Assets**
  - **Source Path**: [`PROPOSAL.md`](PROPOSAL.md), [`TECHNICAL_NOTE.md`](TECHNICAL_NOTE.md), [`DEMO_SCRIPT.md`](DEMO_SCRIPT.md), [`USER_GUIDE.md`](USER_GUIDE.md)
  - **Implementation**: Complete end-to-end documentation covering architecture, methodology, trade-offs, interactive web dashboard guide, and live demonstration scripts.

---

## 🚀 Quickstart & Reproduction Guide

### 1. Installation
The repository is fully managed using [`uv`](https://github.com/astral-sh/uv). Install `uv` once on your machine:
```bash
# macOS/Linux: curl -LsSf https://astral.sh/uv/install.sh | sh
# Windows: powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

git clone https://github.com/User/grid-fault-applied-ai-deployment.git
cd grid-fault-applied-ai-deployment
uv sync
```

### 2. Dataset Preparation & Training
The pipeline ingests the benchmark **ETTh1** dataset (17,420 hourly observations). To train all deep learning models (Transformer, LSTM, and LSTM Autoencoder):
```bash
uv run python src/train.py --version 2.0.0
```

### 3. Run Evaluation Gate
```bash
uv run python src/evaluate.py --version 2.0.0 --enforce-gate
```

### 4. Model Registry & Release Lifecycle
```bash
# Register candidate package
uv run python src/registry.py register --version 2.0.0 --artifact artifacts/checkpoints/transformer_v2.0.0.pt --eval-report results/evaluation/dl_evaluation_report_v2.0.0.json

# Lead Engineer approval transition
uv run python src/registry.py approve --version 2.0.0 --approver "Lead-Grid-Operations-Engineer"

# Promote to active production
uv run python src/registry.py promote --version 2.0.0

# Inspect registry state
uv run python src/registry.py status
```

### 5. Run Automated End-to-End Tests
```bash
uv run pytest tests/ -v
```

### 6. Start Authenticated API Service & Web Dashboard
```bash
uv run uvicorn src.serve:app --host 127.0.0.1 --port 8000 --reload
```
- **Interactive Visual Dashboard:** Navigate to [http://127.0.0.1:8000](http://127.0.0.1:8000) (or `/dashboard`) to test real-time 6h forecasts with Chart.js visualization, switch active forecasters (Transformer vs. LSTM), and test with preloaded telemetry scenarios.
- **Swagger / OpenAPI Documentation:** Accessible at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) (authenticated with `X-API-Key: substation-secret-key-2026`).
- Refer to [`USER_GUIDE.md`](USER_GUIDE.md) for full walkthrough and scenario examples.

### 7. Run Authenticated Inference
```bash
# Negative test: Unauthenticated request (returns 401 Unauthorized)
curl -i -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{}"

# Positive test: Authenticated request with 24-step sequence window
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: substation-secret-key-2026" \
  -d '{
    "substation_id": "SUB-HV-401",
    "transformer_id": "TR-01",
    "window": [
      {"date": "2018-06-26 00:00:00", "HUFL": 5.8, "HULL": 2.1, "MUFL": 4.5, "MULL": 1.8, "LUFL": 2.2, "LULL": 0.9, "OT": 35.0}
    ]
  }'
```

### 8. Run End-to-End Incident Diagnosis with Guardrailed FM
```bash
uv run python src/pipeline.py
```

---

## 🔒 Attribution & Ethics
- Real-world benchmark time series `ETTh1.csv` is publicly sourced from the Tsinghua University ETDataset repository.
- No confidential utility infrastructure or personally identifiable information (PII) is included; PII sanitizer intercepts any operator notes before foundation model invocation.
- All code was authored specifically for the MSc in Data Science and AI Applied AI Deployment assessment.
