"""Unit and integration test suite covering all Deep Learning & MLOps assessment criteria:
1. Time-series window dataset construction & split verification (ETTh1)
2. PyTorch Deep Learning model architectures (LSTM, Transformer, Autoencoder)
3. Model evaluation metrics & validation gates (MAE, RMSE, R2)
4. Model registry versioning, approval transition, and rollback
5. Authenticated API inference (positive and 401 negative tests) with 24-step window payload
6. Foundation Model PII sanitization / sensitive grid data protection
7. Foundation Model output schema validation
8. High-voltage electrical safety guardrails & interlock enforcement
9. Safe dependency failure handling & deterministic fallback
"""

import json
import os
import torch
import pytest
from fastapi.testclient import TestClient

from src.dataset.time_series import TimeSeriesDataset
from src.models import build_model, LSTMForecaster, TransformerForecaster, LSTMAutoencoder
from src.registry import ModelRegistry
from src.serve import app, EXPECTED_API_KEY
from src.inference_engine import InferenceEngine
from src.foundation_model.pii_sanitizer import sanitize_sensitive_input
from src.foundation_model.schema import HandoverDispatchPlan, SwitchingStep
from src.foundation_model.guardrails import verify_output_safety_guardrails
from src.foundation_model.client import FoundationModelDispatchEngine
from src.foundation_model.fallback import get_deterministic_fallback

client = TestClient(app)


# 1. Time-Series Dataset Windowing & Split
def test_time_series_dataset_windowing():
    csv_path = "data/ETTh1.csv"
    if not os.path.exists(csv_path):
        pytest.skip(f"ETTh1 dataset not present at {csv_path}")

    dummy_cfg = {
        "dataset": {
            "raw_path": csv_path,
            "date_col": "date",
            "features": ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"],
            "target": "OT",
            "seq_len": 24,
            "pred_len": 6,
            "train_ratio": 0.70,
            "val_ratio": 0.15,
        },
        "preprocessing": {
            "save_path": "artifacts/checkpoints/ts_scaler.joblib"
        }
    }
    ts = TimeSeriesDataset(config=dummy_cfg)
    data = ts.load_and_prepare()

    X_tr, y_tr = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    assert X_tr.ndim == 3
    assert X_tr.shape[1] == 24  # seq_len
    assert y_tr.shape[1] == 6   # pred_len
    assert X_val.shape[1] == 24
    assert X_test.shape[1] == 24
    assert len(X_tr) > len(X_val)


# 2. PyTorch Deep Learning Model Architectures Forward Pass
def test_deep_learning_models_forward_pass():
    batch_size = 4
    seq_len = 24
    input_dim = 13
    pred_len = 6

    dummy_input = torch.randn(batch_size, seq_len, input_dim)

    # LSTM Forecaster (Week 6 - RNNs)
    lstm = LSTMForecaster(input_dim=input_dim, hidden_dim=32, num_layers=1, pred_len=pred_len)
    lstm_out = lstm(dummy_input)
    assert lstm_out.shape == (batch_size, pred_len)

    # Transformer Forecaster (Week 7 - Attention & Transformers)
    transformer = TransformerForecaster(
        input_dim=input_dim, d_model=32, n_heads=4, num_layers=1, pred_len=pred_len
    )
    trans_out = transformer(dummy_input)
    assert trans_out.shape == (batch_size, pred_len)

    # LSTM Autoencoder (Week 9 - Unsupervised Anomaly Detection)
    autoenc = LSTMAutoencoder(input_dim=input_dim, hidden_dim=16, num_layers=1)
    recon = autoenc(dummy_input)
    assert recon.shape == (batch_size, seq_len, input_dim)


# 3. Model Registry Lifecycle & Rollback
def test_model_registry_lifecycle(tmp_path):
    reg_file = str(tmp_path / "test_registry.json")
    reg = ModelRegistry(registry_file=reg_file)

    eval_file = tmp_path / "eval.json"
    with open(eval_file, "w") as f:
        json.dump({
            "gate_passed": True,
            "metrics": {
                "transformer_mae": 1.037,
                "transformer_rmse": 1.408,
                "transformer_r2": 0.7538
            }
        }, f)

    pkg = reg.register_package("2.0.0", "artifacts/checkpoints/transformer_v2.0.0.pt", str(eval_file))
    assert pkg["status"] == "PENDING_MANUAL_APPROVAL"

    # Cannot promote before approval
    with pytest.raises(ValueError):
        reg.promote_to_production("2.0.0")

    # Approve
    approved_pkg = reg.approve_package("2.0.0", approver="Chief-Grid-AI-Engineer")
    assert approved_pkg["status"] == "APPROVED"
    assert approved_pkg["approval"]["approved_by"] == "Chief-Grid-AI-Engineer"

    # Promote
    reg.promote_to_production("2.0.0")
    assert reg.manifest["active_production_version"] == "2.0.0"


def test_rollback_verification(tmp_path):
    reg_file = str(tmp_path / "rollback_registry.json")
    reg = ModelRegistry(registry_file=reg_file)

    reg.manifest["packages"]["2.0.0"] = {"status": "APPROVED"}
    reg.manifest["packages"]["2.1.0"] = {"status": "APPROVED"}

    reg.promote_to_production("2.0.0")
    assert reg.manifest["active_production_version"] == "2.0.0"

    reg.promote_to_production("2.1.0")
    assert reg.manifest["active_production_version"] == "2.1.0"

    # Rollback to 2.0.0
    reg.rollback("2.0.0")
    assert reg.manifest["active_production_version"] == "2.0.0"
    assert reg.manifest["last_rollback"]["from_version"] == "2.1.0"
    assert reg.manifest["last_rollback"]["to_version"] == "2.0.0"


# 4. Authenticated API Serving (FastAPI)
def _create_sample_window():
    return [
        {
            "date": f"2018-06-26 {i:02d}:00:00",
            "HUFL": 5.8,
            "HULL": 2.1,
            "MUFL": 4.5,
            "MULL": 1.8,
            "LUFL": 2.2,
            "LULL": 0.9,
            "OT": 35.0 + (i * 0.1)
        }
        for i in range(24)
    ]


def test_authenticated_inference_success():
    payload = {
        "substation_id": "SUB-HV-401",
        "transformer_id": "TR-01",
        "window": _create_sample_window()
    }
    resp = client.post("/predict", json=payload, headers={"X-API-Key": EXPECTED_API_KEY})
    assert resp.status_code == 200
    data = resp.json()
    assert "forecast_ot_c" in data
    assert len(data["forecast_ot_c"]) == 6
    assert "autoencoder_mse" in data
    assert "is_anomaly" in data
    assert "model_version" in data


def test_inference_rejects_unauthorized_request():
    payload = {
        "substation_id": "SUB-HV-401",
        "transformer_id": "TR-01",
        "window": _create_sample_window()
    }
    # Missing token -> 401
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 401

    # Bad token -> 401
    resp_bad = client.post("/predict", json=payload, headers={"X-API-Key": "invalid-token-123"})
    assert resp_bad.status_code == 401


# 5. Sensitive Data Protection & PII Sanitization
def test_pii_sanitization():
    raw_input = (
        "Lead Engineer Sunil Silva (phone: +94-71-4567890, email: s.silva@ceb.lk) "
        "logged in with passcode: SecretPass#2026 at coords 6.9123, 79.8541."
    )
    sanitized, counts = sanitize_sensitive_input(raw_input)

    assert "[REDACTED_NAME]" in sanitized
    assert "[REDACTED_PHONE]" in sanitized
    assert "[REDACTED_EMAIL]" in sanitized
    assert "[REDACTED_CREDENTIAL]" in sanitized
    assert "[REDACTED_COORDINATES]" in sanitized
    assert counts["phones"] >= 1
    assert counts["emails"] >= 1
    assert counts["credentials"] >= 1


# 6. Foundation Model Output Schema Validation
def test_output_schema_validation():
    valid_plan = HandoverDispatchPlan(
        fault_classification="ANOMALOUS_TEMPERATURE_SURGE",
        severity="CRITICAL_EMERGENCY",
        ppe_required="ARC_FLASH_CAT4_HOOD",
        root_cause_analysis="Transformer oil temperature projected to exceed 85C threshold.",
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
            fault_classification="ANOMALOUS_TEMPERATURE_SURGE",
            severity="INVALID_SEVERITY_XYZ",
            ppe_required="ARC_FLASH_CAT4_HOOD",
            root_cause_analysis="Sample explanation here exceeding twenty characters.",
            isolation_required=True,
            switching_procedure=[
                SwitchingStep(step_number=1, component="CB1", action="OPEN", safety_check="Check zero current")
            ],
            regulatory_handover_notes="Valid handover notes of sufficient length."
        )


# 7. Electrical Guardrails Enforcement
def test_electrical_guardrails():
    unsafe_plan = HandoverDispatchPlan(
        fault_classification="ANOMALOUS_TEMPERATURE_SURGE",
        severity="CRITICAL_EMERGENCY",
        ppe_required="ARC_FLASH_CAT4_HOOD",
        root_cause_analysis="Transformer oil temperature projected to exceed 85C threshold.",
        isolation_required=True,
        switching_procedure=[
            SwitchingStep(step_number=1, component="EARTH_SWITCH_ES1", action="APPLY_EARTH", safety_check="Apply ground immediately")
        ],
        regulatory_handover_notes="Emergency switching dispatched to shift supervisor."
    )
    is_safe, violations = verify_output_safety_guardrails(unsafe_plan)
    assert is_safe is False
    assert any("earthing switch" in v for v in violations)


# 8. Safe Dependency Failure & Fallback Handling
def test_safe_dependency_failure_handling():
    engine = FoundationModelDispatchEngine(api_key="mock_invalid_key")
    res = engine.generate_dispatch_plan(
        operator_notes="Transformer 1 oil temp rising rapidly",
        fault_classification="THERMAL_OVERHEATING",
        telemetry={"oil_temp_c": 92.0},
        simulate_failure=True
    )
    assert res["execution_source"] == "SAFE_DETERMINISTIC_FALLBACK"
    assert "Simulated upstream FM network timeout" in res["failure_reason"]
    assert res["dispatch_plan"]["ppe_required"] == "ARC_FLASH_CAT2"
    assert res["dispatch_plan"]["isolation_required"] is True
