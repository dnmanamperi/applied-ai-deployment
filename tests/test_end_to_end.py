"""Unit and integration test suite covering all assessment criteria:
1. Evaluation-based model registration gate and failure test
2. Model registry versioning and approval transition
3. Authenticated API inference (positive and 401 negative tests)
4. Foundation Model PII sanitization / sensitive data protection
5. Foundation Model output schema validation
6. Output safety guardrails & electrical rule enforcement
7. Safe dependency failure handling & circuit breaker fallback
8. Rollback verification mechanism
"""

import os
import pytest
from fastapi.testclient import TestClient

from src.dataset import generate_telemetry_dataset
from src.train import load_and_split_data, train_model
from src.evaluate import evaluate_model, GATE_THRESHOLDS
from src.registry import ModelRegistry
from src.serve import app, EXPECTED_API_KEY
from src.foundation_model.pii_sanitizer import sanitize_sensitive_input
from src.foundation_model.schema import HandoverDispatchPlan, SwitchingStep
from src.foundation_model.guardrails import verify_output_safety_guardrails
from src.foundation_model.client import FoundationModelDispatchEngine
from src.foundation_model.fallback import get_deterministic_fallback

client = TestClient(app)

# 1. Pipeline & Gate Rejection Test
def test_evaluation_gate_passes_healthy_model(tmp_path):
    df = generate_telemetry_dataset(num_samples=600, random_seed=42)
    csv_path = tmp_path / "telemetry.csv"
    df.to_csv(csv_path, index=False)
    
    X_train, X_val, y_train, y_val = load_and_split_data(str(csv_path))
    pipeline = train_model(X_train, y_train, fail_mode=False)
    
    model_path = tmp_path / "model.joblib"
    val_path = tmp_path / "val.joblib"
    import joblib
    joblib.dump({"model": pipeline, "version": "1.0.0", "classes": list(pipeline.classes_)}, model_path)
    joblib.dump((X_val, y_val), val_path)
    
    report = evaluate_model(str(model_path), str(val_path))
    assert report["gate_passed"] is True
    assert report["metrics"]["arcing_fault_recall"] >= GATE_THRESHOLDS["min_arcing_recall"]

def test_evaluation_gate_rejects_degraded_model(tmp_path):
    df = generate_telemetry_dataset(num_samples=600, random_seed=42)
    csv_path = tmp_path / "telemetry.csv"
    df.to_csv(csv_path, index=False)
    
    X_train, X_val, y_train, y_val = load_and_split_data(str(csv_path))
    # Train intentionally crippled model
    pipeline = train_model(X_train, y_train, fail_mode=True)
    
    model_path = tmp_path / "degraded_model.joblib"
    val_path = tmp_path / "val.joblib"
    import joblib
    joblib.dump({"model": pipeline, "version": "0.1.0-bad", "classes": list(pipeline.classes_)}, model_path)
    joblib.dump((X_val, y_val), val_path)
    
    report = evaluate_model(str(model_path), str(val_path))
    # Must fail the gate
    assert report["gate_passed"] is False
    assert len(report["rejection_reasons"]) > 0

# 2. Model Registry & Approval Transition
def test_model_registry_lifecycle(tmp_path):
    reg_file = str(tmp_path / "test_registry.json")
    reg = ModelRegistry(registry_file=reg_file)
    
    # Passing mock report
    eval_file = tmp_path / "eval.json"
    import json
    with open(eval_file, "w") as f:
        json.dump({"gate_passed": True, "metrics": {"accuracy": 0.95}}, f)
        
    pkg = reg.register_package("1.0.0", "path/to/model", str(eval_file))
    assert pkg["status"] == "PENDING_MANUAL_APPROVAL"
    
    # Cannot promote before approval
    with pytest.raises(ValueError):
        reg.promote_to_production("1.0.0")
        
    # Approve
    approved_pkg = reg.approve_package("1.0.0", approver="Chief-Grid-Engineer")
    assert approved_pkg["status"] == "APPROVED"
    assert approved_pkg["approval"]["approved_by"] == "Chief-Grid-Engineer"
    
    # Promote
    promoted = reg.promote_to_production("1.0.0")
    assert reg.manifest["active_production_version"] == "1.0.0"

# 3. Authenticated Inference & Verification
def test_authenticated_inference_success():
    payload = {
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
    }
    # Test valid API Key
    resp = client.post("/predict", json=payload, headers={"X-API-Key": EXPECTED_API_KEY})
    assert resp.status_code == 200
    data = resp.json()
    assert data["predicted_fault"] in ["ARCING_FAULT", "THERMAL_OVERHEATING", "NORMAL", "PARTIAL_DISCHARGE", "CORE_SATURATION"]
    assert "model_version" in data
    assert data["confidence"] > 0.0

def test_inference_rejects_unauthorized_request():
    payload = {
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
    }
    # Missing token -> 401
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 401

    # Bad token -> 401
    resp_bad = client.post("/predict", json=payload, headers={"X-API-Key": "invalid-token-123"})
    assert resp_bad.status_code == 401

# 4. Sensitive Data Protection & PII Sanitization
def test_pii_sanitization():
    raw_input = "Engineer Sunil Silva (phone: +94-71-4567890, email: s.silva@ceb.lk) logged in with passcode: SecretPass#2026 at coords 6.9123, 79.8541."
    sanitized, counts = sanitize_sensitive_input(raw_input)
    
    assert "[REDACTED_NAME]" in sanitized
    assert "[REDACTED_PHONE]" in sanitized
    assert "[REDACTED_EMAIL]" in sanitized
    assert "[REDACTED_CREDENTIAL]" in sanitized
    assert "[REDACTED_COORDINATES]" in sanitized
    assert counts["phones"] >= 1
    assert counts["emails"] >= 1
    assert counts["credentials"] >= 1

# 5. Output Schema Validation
def test_output_schema_validation():
    valid_plan = HandoverDispatchPlan(
        fault_classification="ARCING_FAULT",
        severity="CRITICAL_EMERGENCY",
        ppe_required="ARC_FLASH_CAT4_HOOD",
        root_cause_analysis="Dielectric breakdown detected via dissolved acetylene spike.",
        isolation_required=True,
        switching_procedure=[
            SwitchingStep(step_number=1, component="CB1", action="OPEN", safety_check="Confirm zero current")
        ],
        regulatory_handover_notes="Emergency switching dispatched to shift supervisor."
    )
    assert valid_plan.severity == "CRITICAL_EMERGENCY"

    # Invalid severity should raise validation error
    with pytest.raises(Exception):
        HandoverDispatchPlan(
            fault_classification="ARCING_FAULT",
            severity="INVALID_SEVERITY_XYZ",
            ppe_required="ARC_FLASH_CAT4_HOOD",
            root_cause_analysis="Sample explanation here exceeding twenty characters.",
            isolation_required=True,
            switching_procedure=[
                SwitchingStep(step_number=1, component="CB1", action="OPEN", safety_check="Check zero current")
            ],
            regulatory_handover_notes="Valid handover notes of sufficient length."
        )

# 6. Electrical Guardrails Enforcement
def test_electrical_guardrails():
    # Dangerous: Closing Earth switch before opening circuit breaker
    unsafe_plan = HandoverDispatchPlan(
        fault_classification="ARCING_FAULT",
        severity="CRITICAL_EMERGENCY",
        ppe_required="ARC_FLASH_CAT4_HOOD",
        root_cause_analysis="Dielectric breakdown detected via dissolved acetylene spike.",
        isolation_required=True,
        switching_procedure=[
            SwitchingStep(step_number=1, component="EARTH_SWITCH_ES1", action="APPLY_EARTH", safety_check="Apply ground immediately")
        ],
        regulatory_handover_notes="Emergency switching dispatched to shift supervisor."
    )
    is_safe, violations = verify_output_safety_guardrails(unsafe_plan)
    assert is_safe is False
    assert any("earthing switch" in v for v in violations)

# 7. Safe Dependency Failure & Fallback Handling
def test_safe_dependency_failure_handling():
    engine = FoundationModelDispatchEngine(api_key="mock_invalid_key")
    res = engine.generate_dispatch_plan(
        operator_notes="Check transformer 2",
        fault_classification="ARCING_FAULT",
        telemetry={"c2h2_ppm": 85.0},
        simulate_failure=True
    )
    assert res["execution_source"] == "SAFE_DETERMINISTIC_FALLBACK"
    assert "Simulated upstream FM network timeout" in res["failure_reason"]
    assert res["dispatch_plan"]["ppe_required"] == "ARC_FLASH_CAT4_HOOD"
    assert res["dispatch_plan"]["isolation_required"] is True

# 8. Rollback Verification
def test_rollback_verification(tmp_path):
    reg_file = str(tmp_path / "rollback_registry.json")
    reg = ModelRegistry(registry_file=reg_file)
    
    reg.manifest["packages"]["1.0.0"] = {"status": "APPROVED"}
    reg.manifest["packages"]["1.1.0"] = {"status": "APPROVED"}
    
    reg.promote_to_production("1.0.0")
    assert reg.manifest["active_production_version"] == "1.0.0"
    
    reg.promote_to_production("1.1.0")
    assert reg.manifest["active_production_version"] == "1.1.0"
    
    # Rollback to 1.0.0
    reg.rollback("1.0.0")
    assert reg.manifest["active_production_version"] == "1.0.0"
    assert reg.manifest["last_rollback"]["from_version"] == "1.1.0"
    assert reg.manifest["last_rollback"]["to_version"] == "1.0.0"
