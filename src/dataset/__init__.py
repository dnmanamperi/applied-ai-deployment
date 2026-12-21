"""Dataset generation, validation and splitting module."""

import json
import os
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

class TelemetryDataset:
    def __init__(self, config: dict):
        self.config = config
        self.ds_cfg = config.get("dataset", {})
        self.raw_path = self.ds_cfg.get("raw_path", "data/transformer_telemetry.csv")
        self.features = self.ds_cfg.get("features", [])
        self.target = self.ds_cfg.get("target", "fault_label")
        self.classes = self.ds_cfg.get("classes", [])

    def generate(self, num_samples: int = None, seed: int = None) -> pd.DataFrame:
        samples = num_samples or self.ds_cfg.get("samples", 3000)
        random_seed = seed or self.config.get("project", {}).get("seed", 42)
        np.random.seed(random_seed)

        class_probs = [0.45, 0.15, 0.15, 0.12, 0.13]
        labels = np.random.choice(self.classes, size=samples, p=class_probs)

        data = []
        for label in labels:
            if label == "NORMAL":
                data.append({
                    "voltage_kv": round(np.random.normal(132.0, 1.5), 2),
                    "current_load_amps": round(np.random.uniform(250.0, 650.0), 1),
                    "thd_voltage_pct": round(np.random.uniform(0.8, 2.5), 2),
                    "neutral_current_amps": round(np.random.uniform(0.2, 3.5), 2),
                    "winding_temp_c": round(np.random.normal(65.0, 5.0), 1),
                    "oil_temp_c": round(np.random.normal(55.0, 4.0), 1),
                    "h2_ppm": round(np.random.uniform(10.0, 45.0), 1),
                    "ch4_ppm": round(np.random.uniform(5.0, 25.0), 1),
                    "c2_h2_ppm": round(np.random.uniform(0.0, 1.5), 1),
                    "vibration_mms": round(np.random.uniform(0.5, 2.2), 2),
                    "fault_label": label,
                })
            elif label == "PARTIAL_DISCHARGE":
                data.append({
                    "voltage_kv": round(np.random.normal(131.5, 2.0), 2),
                    "current_load_amps": round(np.random.uniform(300.0, 700.0), 1),
                    "thd_voltage_pct": round(np.random.uniform(2.5, 4.8), 2),
                    "neutral_current_amps": round(np.random.uniform(3.0, 8.0), 2),
                    "winding_temp_c": round(np.random.normal(72.0, 6.0), 1),
                    "oil_temp_c": round(np.random.normal(60.0, 5.0), 1),
                    "h2_ppm": round(np.random.uniform(150.0, 500.0), 1),
                    "ch4_ppm": round(np.random.uniform(30.0, 75.0), 1),
                    "c2h2_ppm": round(np.random.uniform(1.0, 4.0), 1),
                    "vibration_mms": round(np.random.uniform(2.0, 4.5), 2),
                    "fault_label": label,
                })
            elif label == "THERMAL_OVERHEATING":
                data.append({
                    "voltage_kv": round(np.random.normal(130.0, 2.5), 2),
                    "current_load_amps": round(np.random.uniform(650.0, 950.0), 1),
                    "thd_voltage_pct": round(np.random.uniform(2.0, 5.0), 2),
                    "neutral_current_amps": round(np.random.uniform(2.0, 6.5), 2),
                    "winding_temp_c": round(np.random.normal(108.0, 8.0), 1),
                    "oil_temp_c": round(np.random.normal(92.0, 6.0), 1),
                    "h2_ppm": round(np.random.uniform(60.0, 180.0), 1),
                    "ch4_ppm": round(np.random.uniform(120.0, 450.0), 1),
                    "c2h2_ppm": round(np.random.uniform(0.5, 3.0), 1),
                    "vibration_mms": round(np.random.uniform(1.8, 3.8), 2),
                    "fault_label": label,
                })
            elif label == "ARCING_FAULT":
                data.append({
                    "voltage_kv": round(np.random.normal(126.0, 4.5), 2),
                    "current_load_amps": round(np.random.uniform(400.0, 900.0), 1),
                    "thd_voltage_pct": round(np.random.uniform(4.5, 9.5), 2),
                    "neutral_current_amps": round(np.random.uniform(12.0, 35.0), 2),
                    "winding_temp_c": round(np.random.normal(88.0, 9.0), 1),
                    "oil_temp_c": round(np.random.normal(75.0, 7.0), 1),
                    "h2_ppm": round(np.random.uniform(200.0, 600.0), 1),
                    "ch4_ppm": round(np.random.uniform(80.0, 220.0), 1),
                    "c2h2_ppm": round(np.random.uniform(25.0, 120.0), 1),
                    "vibration_mms": round(np.random.uniform(3.5, 7.5), 2),
                    "fault_label": label,
                })
            elif label == "CORE_SATURATION":
                data.append({
                    "voltage_kv": round(np.random.normal(138.0, 3.0), 2),
                    "current_load_amps": round(np.random.uniform(350.0, 750.0), 1),
                    "thd_voltage_pct": round(np.random.uniform(7.5, 16.0), 2),
                    "neutral_current_amps": round(np.random.uniform(8.0, 22.0), 2),
                    "winding_temp_c": round(np.random.normal(82.0, 7.0), 1),
                    "oil_temp_c": round(np.random.normal(68.0, 5.0), 1),
                    "h2_ppm": round(np.random.uniform(40.0, 110.0), 1),
                    "ch4_ppm": round(np.random.uniform(40.0, 100.0), 1),
                    "c2h2_ppm": round(np.random.uniform(0.5, 2.5), 1),
                    "vibration_mms": round(np.random.uniform(5.5, 11.0), 2),
                    "fault_label": label,
                })

        df = pd.DataFrame(data)
        # Ensure c2h2_ppm naming is uniform
        if "c2_h2_ppm" in df.columns:
            df.rename(columns={"c2_h2_ppm": "c2h2_ppm"}, inplace=True)

        os.makedirs(os.path.dirname(self.raw_path), exist_ok=True)
        df.to_csv(self.raw_path, index=False)
        return df

    def load_and_split(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        if not os.path.exists(self.raw_path):
            self.generate()

        df = pd.read_csv(self.raw_path)
        X = df[self.features]
        y = df[self.target]

        test_size = self.ds_cfg.get("test_size", 0.25)
        seed = self.config.get("project", {}).get("seed", 42)
        stratify = y if self.ds_cfg.get("stratify", True) else None

        return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=stratify)

def generate_telemetry_dataset(num_samples: int = 3000, random_seed: int = 42) -> pd.DataFrame:
    """Standalone generator for test suite backwards-compatibility."""
    dummy_cfg = {
        "project": {"seed": random_seed},
        "dataset": {
            "samples": num_samples,
            "classes": ["NORMAL", "PARTIAL_DISCHARGE", "THERMAL_OVERHEATING", "ARCING_FAULT", "CORE_SATURATION"],
            "raw_path": "data/transformer_telemetry.csv"
        }
    }
    return TelemetryDataset(dummy_cfg).generate(num_samples=num_samples, seed=random_seed)

if __name__ == "__main__":
    import argparse
    import sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
    from src.configs import load_config

    parser = argparse.ArgumentParser(description="Generate synthetic electrical substation telemetry data")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config file")
    parser.add_argument("--samples", type=int, default=None, help="Override sample count")
    parser.add_argument("--output", type=str, default=None, help="Override output CSV path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.output:
        cfg["dataset"]["raw_path"] = args.output
    if args.samples:
        cfg["dataset"]["samples"] = args.samples

    ds = TelemetryDataset(cfg)
    df = ds.generate()
    print(f"[DATASET] Generated {len(df)} synthetic telemetry records -> {cfg['dataset']['raw_path']}")
    print("Class distribution:\n", df["fault_label"].value_counts())

