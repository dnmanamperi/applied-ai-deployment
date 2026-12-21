"""Train electrical fault classification model for substation transformers."""

import argparse
import json
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES = [
    "voltage_kv",
    "current_load_amps",
    "thd_voltage_pct",
    "neutral_current_amps",
    "winding_temp_c",
    "oil_temp_c",
    "h2_ppm",
    "ch4_ppm",
    "c2h2_ppm",
    "vibration_mms",
]

def load_and_split_data(data_path: str, test_size: float = 0.25, random_state: int = 42):
    df = pd.read_csv(data_path)
    X = df[FEATURE_NAMES]
    y = df["fault_label"]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

def train_model(X_train, y_train, model_type: str = "random_forest", fail_mode: bool = False):
    """
    Train model pipeline. If fail_mode is True, trains an intentionally weak model
    to test the evaluation gate rejection behavior.
    """
    scaler = StandardScaler()
    
    if fail_mode:
        # Intentionally crippled classifier for evaluation gate failure test
        clf = RandomForestClassifier(n_estimators=1, max_depth=1, random_state=42)
    else:
        clf = RandomForestClassifier(
            n_estimators=120,
            max_depth=14,
            min_samples_split=3,
            class_weight="balanced",
            random_state=42,
        )
        
    pipeline = Pipeline([
        ("scaler", scaler),
        ("classifier", clf),
    ])
    
    pipeline.fit(X_train, y_train)
    return pipeline

def main():
    parser = argparse.ArgumentParser(description="Train transformer fault classifier")
    parser.add_argument("--data", type=str, default="data/transformer_telemetry.csv")
    parser.add_argument("--output-dir", type=str, default="artifacts/models")
    parser.add_argument("--version", type=str, default="1.0.0")
    parser.add_argument("--fail-mode", action="store_true", help="Simulate a degraded model that fails evaluation")
    args = parser.parse_args()
    
    X_train, X_val, y_train, y_val = load_and_split_data(args.data)
    
    pipeline = train_model(X_train, y_train, fail_mode=args.fail_mode)
    
    os.makedirs(args.output_dir, exist_ok=True)
    model_artifact_path = os.path.join(args.output_dir, f"transformer_fault_v{args.version}.joblib")
    val_data_path = os.path.join(args.output_dir, "validation_split.joblib")
    
    artifact = {
        "model": pipeline,
        "features": FEATURE_NAMES,
        "classes": list(pipeline.classes_),
        "version": args.version,
        "fail_mode": args.fail_mode,
    }
    
    joblib.dump(artifact, model_artifact_path)
    joblib.dump((X_val, y_val), val_data_path)
    
    print(f"Model successfully trained and saved: {model_artifact_path}")
    print(f"Validation split saved: {val_data_path}")

if __name__ == "__main__":
    main()
