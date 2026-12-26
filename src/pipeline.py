"""Integrated end-to-end Deep Learning Forecasting + Anomaly Detection + FM Dispatch pipeline."""

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.configs import load_config
from src.inference_engine import InferenceEngine
from src.foundation_model.client import FoundationModelDispatchEngine


def run_incident_diagnosis(window_records: list, operator_notes: str, simulate_fm_failure: bool = False, config_path: str = "configs/config.yaml"):
    config = load_config(config_path)
    engine = InferenceEngine(config_path)

    dl_result = engine.predict_window(window_records)
    latest_telemetry = window_records[-1]

    fm_client = FoundationModelDispatchEngine()
    dispatch_result = fm_client.generate_dispatch_plan(
        operator_notes=operator_notes,
        fault_classification=dl_result["status"],
        telemetry=latest_telemetry,
        simulate_failure=simulate_fm_failure,
    )

    full_record = {
        "incident_id": "INC-ETTH1-2026-001",
        "dl_forecast_and_anomaly": dl_result,
        "fm_dispatch": dispatch_result,
    }

    fm_results_dir = config.get("results", {}).get("fm_dispatch_dir", "results/fm_dispatch")
    os.makedirs(fm_results_dir, exist_ok=True)
    out_file = os.path.join(fm_results_dir, "incident_dispatch_ETTh1.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(full_record, f, indent=2)

    return full_record
