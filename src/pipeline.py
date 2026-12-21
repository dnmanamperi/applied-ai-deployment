"""Integrated end-to-end diagnostic and dispatch pipeline.

Saves dispatch records to results/fm_dispatch.
"""

import json
import os
import sys

# Ensure repository root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.configs import load_config
from src.inference_engine import InferenceEngine
from src.foundation_model.client import FoundationModelDispatchEngine

def run_incident_diagnosis(telemetry: dict, operator_notes: str, simulate_fm_failure: bool = False, config_path: str = "configs/config.yaml"):
    config = load_config(config_path)
    engine = InferenceEngine(config_path)

    predicted_fault, confidence, prob_dict, active_version = engine.predict(telemetry)

    fm_client = FoundationModelDispatchEngine()
    dispatch_result = fm_client.generate_dispatch_plan(
        operator_notes=operator_notes,
        fault_classification=predicted_fault,
        telemetry=telemetry,
        simulate_failure=simulate_fm_failure
    )

    full_record = {
        "incident_id": "INC-TX-2026-9041",
        "ml_diagnosis": {
            "predicted_fault": predicted_fault,
            "confidence": round(confidence, 4),
            "model_version": active_version,
            "probabilities": prob_dict
        },
        "fm_dispatch": dispatch_result
    }

    # Save to results/fm_dispatch
    fm_results_dir = config.get("results", {}).get("fm_dispatch_dir", "results/fm_dispatch")
    os.makedirs(fm_results_dir, exist_ok=True)
    out_file = os.path.join(fm_results_dir, "incident_dispatch_INC-TX-2026-9041.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(full_record, f, indent=2)

    return full_record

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

    res = run_incident_diagnosis(sample_telemetry, notes_with_pii, simulate_fm_failure=True)
    print(json.dumps(res, indent=2))
