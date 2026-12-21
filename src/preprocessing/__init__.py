"""Feature preprocessing and scaler pipeline module."""

import json
import os
from pathlib import Path
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

class TelemetryPreprocessor:
    def __init__(self, config: dict):
        self.config = config
        self.preproc_cfg = config.get("preprocessing", {})
        self.save_path = self.preproc_cfg.get("save_path", "artifacts/checkpoints/scaler.joblib")
        self.results_dir = config.get("results", {}).get("preprocessing_dir", "results/preprocessing")
        self.scaler = StandardScaler()

    def fit_transform(self, X_train: pd.DataFrame) -> pd.DataFrame:
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)

        X_scaled = self.scaler.fit_transform(X_train)
        joblib.dump(self.scaler, self.save_path)

        # Save feature statistics report in results/preprocessing
        stats = {
            "features": list(X_train.columns),
            "means": {col: float(m) for col, m in zip(X_train.columns, self.scaler.mean_)},
            "scales": {col: float(s) for col, s in zip(X_train.columns, self.scaler.scale_)},
            "num_samples": len(X_train)
        }
        stats_path = os.path.join(self.results_dir, "feature_scaling_stats.json")
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)

        return pd.DataFrame(X_scaled, columns=X_train.columns, index=X_train.index)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self.scaler, "mean_"):
            if os.path.exists(self.save_path):
                self.scaler = joblib.load(self.save_path)
            else:
                raise RuntimeError(f"Scaler not fitted and checkpoint not found at {self.save_path}")
        X_scaled = self.scaler.transform(X)
        return pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
