"""High-performance Inference Engine for Real-Time ETTh1 Forecasting & Anomaly Detection."""

import json
import os
from typing import Dict, List
import joblib
import numpy as np
import pandas as pd
import torch

from src.configs import load_config
from src.dataset.time_series import TimeSeriesDataset
from src.models import build_model


class InferenceEngine:
    def __init__(self, config_path: str = "configs/config.yaml"):
        self.config = load_config(config_path)
        self.version = self.config.get("project", {}).get("version", "2.0.0")
        self.ckpt_dir = self.config.get("checkpoints", {}).get("directory", "artifacts/checkpoints")
        self.scaler_path = self.config.get("preprocessing", {}).get("save_path", "artifacts/checkpoints/ts_scaler.joblib")
        self.results_dir = self.config.get("results", {}).get("inference_dir", "results/inference")
        os.makedirs(self.results_dir, exist_ok=True)

        self.ts_helper = TimeSeriesDataset(self.config)
        scaler_bundle = joblib.load(self.scaler_path)
        self.scaler = scaler_bundle["scaler"]
        self.feature_cols = scaler_bundle["feature_cols"]
        self.target_idx = scaler_bundle["target_idx"]

        self.forecaster_type = self.config.get("trainer", {}).get("model_type", "transformer").lower()
        if self.forecaster_type == "autoencoder":
            self.forecaster_type = "transformer"

        self.forecaster = self._load_pt_model(self.forecaster_type)
        self.autoencoder = self._load_pt_model("autoencoder")

    def _load_pt_model(self, model_type: str):
        path = os.path.join(self.ckpt_dir, f"{model_type}_v{self.version}.pt")
        if not os.path.exists(path):
            return None
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = build_model(model_type, ckpt["input_dim"], ckpt["pred_len"], ckpt["trainer_cfg"])
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        return model

    def set_forecaster(self, forecaster_type: str) -> str:
        """Dynamically switch active forecaster between 'transformer' and 'lstm'."""
        target = forecaster_type.lower().strip()
        if target not in ["transformer", "lstm"]:
            raise ValueError(f"Unsupported forecaster '{forecaster_type}'. Choose 'transformer' or 'lstm'.")
        model = self._load_pt_model(target)
        if model is None:
            raise FileNotFoundError(f"Checkpoint for '{target}' not found in {self.ckpt_dir}.")
        self.forecaster = model
        self.forecaster_type = target
        return self.forecaster_type

    def predict_window(self, window_records: List[dict], forecaster_override: str = None) -> Dict[str, object]:
        if forecaster_override and forecaster_override.lower() in ["transformer", "lstm"]:
            if forecaster_override.lower() != self.forecaster_type:
                self.set_forecaster(forecaster_override)

        df = pd.DataFrame(window_records)
        df = self.ts_helper.add_time_features(df)
        X_scaled = self.scaler.transform(df[self.feature_cols].values).astype(np.float32)
        X_tensor = torch.tensor(X_scaled).unsqueeze(0)  # (1, seq_len, 13)

        ot_mean = self.scaler.mean_[self.target_idx]
        ot_scale = self.scaler.scale_[self.target_idx]

        with torch.no_grad():
            pred_scaled = self.forecaster(X_tensor).squeeze(0).numpy()
            forecast_ot_c = [round(float(v * ot_scale + ot_mean), 3) for v in pred_scaled]

            anomaly_mse = 0.0
            if self.autoencoder is not None:
                recon = self.autoencoder(X_tensor).squeeze(0).numpy()
                anomaly_mse = float(np.mean((X_scaled - recon) ** 2))

        is_anomaly = anomaly_mse > 0.2073
        max_forecast_ot = max(forecast_ot_c)
        if is_anomaly and max_forecast_ot > 35.0:
            status = "CRITICAL_OVERHEATING_ANOMALY"
        elif is_anomaly:
            status = "ANOMALOUS_LOAD_DRIFT"
        elif max_forecast_ot > 35.0:
            status = "THERMAL_WARNING"
        else:
            status = "NORMAL"

        record = {
            "model_version": self.version,
            "forecaster": self.forecaster_type,
            "forecast_ot_c": forecast_ot_c,
            "max_forecast_ot_c": max_forecast_ot,
            "autoencoder_mse": round(anomaly_mse, 4),
            "is_anomaly": is_anomaly,
            "status": status,
        }
        log_path = os.path.join(self.results_dir, "recent_predictions.jsonl")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return record
