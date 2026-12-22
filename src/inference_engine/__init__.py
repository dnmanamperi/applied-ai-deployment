"""High-performance Inference Engine for Real-Time Telemetry Diagnosis with Feature Engineering."""

import json
import os
from typing import Dict, List, Tuple
import joblib
import pandas as pd

from src.configs import load_config
from src.feature_engineering import FeatureEngineer
from src.preprocessing import TelemetryPreprocessor
from src.checkpoints import CheckpointManager

class InferenceEngine:
    def __init__(self, config_path: str = "configs/config.yaml"):
        self.config = load_config(config_path)
        self.feature_engineer = FeatureEngineer(self.config)
        self.preprocessor = TelemetryPreprocessor(self.config)
        self.checkpoint_mgr = CheckpointManager(self.config)
        self.results_dir = self.config.get("results", {}).get("inference_dir", "results/inference")
        os.makedirs(self.results_dir, exist_ok=True)

        self._active_version = None
        self._model = None
        self._load_active_model()

    def _load_active_model(self):
        reg_file = "artifacts/registry/registry_manifest.json"
        v = None
        if os.path.exists(reg_file):
            try:
                with open(reg_file, "r", encoding="utf-8") as f:
                    manifest = json.load(f)
                    v = manifest.get("active_production_version")
            except Exception:
                pass

        if not v:
            v = self.config.get("inference_engine", {}).get("active_version", "1.0.0")

        self._active_version = v
        ckpt = self.checkpoint_mgr.load_checkpoint(v)
        self._model = ckpt["model"]

    def predict(self, telemetry_dict: dict) -> Tuple[str, float, Dict[str, float], str]:
        features = self.config.get("dataset", {}).get("features", [])
        input_raw_df = pd.DataFrame([{f: telemetry_dict[f] for f in features}])

        # Apply feature engineering
        input_feat_df = self.feature_engineer.transform(input_raw_df, is_training=False)

        # Scale features
        input_scaled = self.preprocessor.transform(input_feat_df)

        preds = self._model.predict(input_scaled)
        probs = self._model.predict_proba(input_scaled)[0]
        classes = list(self._model.classes_)

        prob_dict = {cls_name: round(float(probs[i]), 4) for i, cls_name in enumerate(classes)}
        predicted_label = str(preds[0])
        confidence = prob_dict[predicted_label]

        log_entry = {
            "predicted_fault": predicted_label,
            "confidence": confidence,
            "model_version": self._active_version,
            "probabilities": prob_dict,
            "inputs": telemetry_dict
        }
        log_file = os.path.join(self.results_dir, "recent_predictions.jsonl")
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")

        return predicted_label, confidence, prob_dict, self._active_version

    def reload(self):
        self._load_active_model()
        return self._active_version
