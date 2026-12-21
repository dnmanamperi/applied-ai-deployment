# Technical Decision Note: Grid Substation Transformer Fault Diagnostic & AI Dispatch

**Course:** MSc in Data Science and AI, University of Moratuwa  
**Module:** Continuous Assessment in Applied AI Deployment  
**Author:** Candidate Submission  
**Repository:** `grid-fault-applied-ai-deployment`  
**Date:** December 2026  

---

## 1. Architectural & Implementation Decisions
In modern high-voltage electrical grid operations, power transformer failures induce extensive blackouts and severe equipment damage. To address this, we developed a dual-tier AI architecture:
1. **Tier 1 (Operational Edge/Cloud ML Classifier):** A high-throughput scikit-learn Random Forest ensemble pipeline (StandardScaler + multi-class classifier) that ingests 10-dimensional telemetry features (voltage, load current, THD, neutral current, winding/oil temperature, DGA gases $H_2, CH_4, C_2H_2$, vibration) and delivers deterministic fault classification (`NORMAL`, `PARTIAL_DISCHARGE`, `THERMAL_OVERHEATING`, `ARCING_FAULT`, `CORE_SATURATION`) with millisecond-level latency.
2. **Tier 2 (Managed Foundation Model Dispatch Engine):** A generative foundation model (Google Gemini / managed FM adapter) integrated downstream to synthesize IEEE C57 and NFPA 70E-compliant electrical switching procedures, PPE categories, and supervisor handover logs.
3. **Decoupled CI/CD Service Architecture:** Training/evaluation, model registration, and deployment are decoupled into distinct GitHub Actions pipelines. The model is served via FastAPI with authenticated headers (`X-API-Key` or Bearer token) and strictly separated configuration environments (`.env.example`).

---

## 2. Model Registration & Release Criteria
Every newly trained model candidate must pass an automated evaluation gate (`src/evaluate.py`) before entering the Model Registry:
- **Minimum Macro F1-Score $\ge 0.85$:** Ensures balanced diagnostic precision across all fault categories.
- **Critical Arcing Fault Recall $\ge 0.90$:** High-energy electrical arcing indicates immediate catastrophic dielectric breakdown. Releasing a model with arcing recall $< 90\%$ introduces unacceptable fire and explosion risks.
- **Overall Accuracy $\ge 0.88$:** Suppresses false alarms for grid dispatchers.

**Registry & Approval Lifecycle:** Candidates meeting all gates are logged to `artifacts/registry/registry_manifest.json` with status `PENDING_MANUAL_APPROVAL`. Only designated grid operations engineers can transition the package to `APPROVED`. Unapproved or degraded candidates cannot be deployed. A local test (`test_evaluation_gate_rejects_degraded_model`) demonstrates pipeline termination when a crippled candidate is evaluated.

---

## 3. Foundation Model Safety Controls & Failure Handling
Because electrical switching orders can cause physical harm if corrupted, four safety defense layers are enforced:
1. **Sensitive Data Protection & Pre-Inference PII Sanitization:** Regex-based sanitization (`src/foundation_model/pii_sanitizer.py`) scrubs technician names, operator contact numbers, control room passcodes/auth keys, and high-voltage substation GPS coordinates before prompt construction.
2. **Strict Output Schema Validation:** Foundation model responses are validated using Pydantic (`HandoverDispatchPlan`), enforcing typed fields, valid severity levels, and mandatory structured switching step sequences.
3. **Electrical Safety Guardrails:** Deterministic safety filters check for dangerous operations (e.g., closing an earth switch before opening circuit breakers) and enforce Arc Flash Category 4 PPE for all arcing faults.
4. **Safe Dependency Failure Handling (Circuit Breaker):** When the FM API encounters rate limits, network timeouts, or schema rejections, the client automatically catches exceptions and falls back to a certified, deterministic offline IEEE template (`src/foundation_model/fallback.py`), preventing operational downtime.

---

## 4. Rollback Strategy and Verification Procedure
If a regression or performance anomaly is detected in production:
1. **Registry Pointer Reversion:** The deployment workflow (`.github/workflows/deploy.yml` with `action=rollback`) or CLI (`src/registry.py rollback --target-version <PREV_APPROVED_VERSION>`) updates the active production pointer in the registry manifest while recording rollback audit metadata (`from_version`, `to_version`, timestamp).
2. **Zero-Downtime Reload:** The serving application reloads the verified artifact via `/admin/reload` or container re-deployment without modifying underlying codebase.
3. **Rollback Verification:** Verification is confirmed by sending an authenticated smoke test probe to `/predict` and validating that the HTTP response returns `model_version: <TARGET_VERSION>`.
