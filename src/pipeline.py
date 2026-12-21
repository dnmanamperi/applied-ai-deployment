"""Integrated end-to-end diagnostic and dispatch pipeline."""

import argparse
import json
from src.registry import ModelRegistry
from src.foundation_model.client import FoundationModelDispatchEngine
import joblib

def run_incident_diagnosis(telemetry: dict, operator_notes: str, simulate_fm_failure: bool = False):
    registry = ModelRegistry()
    active_version = registry.manifest.get("active_production_version", "1.0.0")
    model_path = f"artifacts/models/transformer_fault_v{active_version}.joblib"
    
    artifact = joblib.load(model_path)
    pipeline = artifact["model"]
    
    input_data = [[
        telemetry["voltage_kv"],
        telemetry["current_load_amps"],
        telemetry["thd_voltage_pct"],
        telemetry["neutral_current_amps"],
        telemetry["winding_temp_c"],
        telemetry["oil_temp_c"],
        telemetry["h2_ppm"],
        telemetry["ch4_ppm"],
        telemetry["c2h2_ppm"],
        telemetry["vibration_mms"],
    ]]
    
    predicted_fault = str(pipeline.predict(input_data)[0])
    probs = pipeline.predict_proba(input_data)[0]
    confidence = float(max(probs))
    
    fm_client = FoundationModelDispatchEngine()
    dispatch_result = fm_client.generate_dispatch_plan(
        operator_notes=operator_notes,
        fault_classification=predicted_fault,
        telemetry=telemetry,
        simulate_failure=simulate_fm_failure
    )
    
    return {
        "incident_id": "INC-TX-2026-9041",
        "ml_diagnosis": {
            "predicted_fault": predicted_fault,
            "confidence": round(confidence, 4),
            "model_version": active_version,
        },
        "fm_dispatch": dispatch_result
    }

if __name__ == "__main__":
    sample_telemetry = {
        "voltage_kv": 124.5,
        "current_load_amps": 680.0,
        "thd_voltage_pct": 6.8,
        "neutral_current_amps": 28.5,
        "winding_temp_c": 92.0,
        "oil_temp_c": 79.0,
        "h2_ppm": 380.0,
        "ch4_ppm": 140.0,
        "c2h2_ppm": 65.0, # High Acetylene -> Arcing
        "vibration_mms": 5.2,
    }
    
    notes_with_pii = "Technician David Perera (phone +94-77-1234567, email david.p@ceb.lk) observed audible buzzing at Substation 401. Terminal auth passcode is SEC-8921. Coordinates: 6.9271, 79.8612."
    
    res = run_incident_diagnosis(sample_telemetry, notes_with_pii)
    print(json.dumps(res, indent=2))
