"""Domain-specific electrical transformer feature engineering module.

Derives electrical and thermal diagnostic ratios based on IEEE C57 standards:
1. temp_differential_c = winding_temp_c - oil_temp_c (Thermal stress on cellulose insulation)
2. neutral_ratio = neutral_current_amps / (current_load_amps + 1e-5) (Phase unbalance indicator)
3. total_combustible_gas_ppm = h2_ppm + ch4_ppm + c2h2_ppm (Total Dissolved Combustible Gas - TDCG)
4. rogers_ch4_h2_ratio = ch4_ppm / (h2_ppm + 1e-5) (Thermal overheating vs corona ionization)
5. rogers_c2h2_ch4_ratio = c2h2_ppm / (ch4_ppm + 1e-5) (Arcing discharge indicator)
6. power_loss_estimate = (current_load_amps ** 2) * (thd_voltage_pct / 100.0) (Harmonic losses)
"""

import json
import os
from typing import List, Tuple
import pandas as pd

ENGINEERED_FEATURE_NAMES = [
    "temp_differential_c",
    "neutral_ratio",
    "total_combustible_gas_ppm",
    "rogers_ch4_h2_ratio",
    "rogers_c2h2_ch4_ratio",
    "power_loss_estimate",
]

class FeatureEngineer:
    def __init__(self, config: dict):
        self.config = config
        self.fe_cfg = config.get("feature_engineering", {})
        self.enabled = self.fe_cfg.get("enabled", True)
        self.results_dir = config.get("results", {}).get("feature_engineering_dir", "results/feature_engineering")
        os.makedirs(self.results_dir, exist_ok=True)

    def transform(self, df: pd.DataFrame, is_training: bool = False) -> pd.DataFrame:
        """
        Calculates domain-specific features and appends them to the telemetry dataframe.
        """
        if not self.enabled:
            return df.copy()

        df_out = df.copy()

        # 1. Thermal Stress: Winding temperature minus Top Oil temperature
        df_out["temp_differential_c"] = df_out["winding_temp_c"] - df_out["oil_temp_c"]

        # 2. Phase Unbalance: Ratio of neutral current to total load current
        df_out["neutral_ratio"] = df_out["neutral_current_amps"] / (df_out["current_load_amps"] + 1e-5)

        # 3. Total Dissolved Combustible Gas (TDCG)
        df_out["total_combustible_gas_ppm"] = df_out["h2_ppm"] + df_out["ch4_ppm"] + df_out["c2h2_ppm"]

        # 4. Rogers / Doernenburg DGA Ratios
        df_out["rogers_ch4_h2_ratio"] = df_out["ch4_ppm"] / (df_out["h2_ppm"] + 1e-5)
        df_out["rogers_c2h2_ch4_ratio"] = df_out["c2h2_ppm"] / (df_out["ch4_ppm"] + 1e-5)

        # 5. Harmonic Power Loss Estimate
        df_out["power_loss_estimate"] = (df_out["current_load_amps"] ** 2) * (df_out["thd_voltage_pct"] / 100.0) / 1000.0

        if is_training:
            summary = {
                "num_samples": len(df_out),
                "original_features": [c for c in df.columns if c not in ENGINEERED_FEATURE_NAMES and c != "fault_label"],
                "engineered_features": ENGINEERED_FEATURE_NAMES,
                "engineered_feature_stats": {
                    col: {
                        "mean": float(df_out[col].mean()),
                        "std": float(df_out[col].std()),
                        "min": float(df_out[col].min()),
                        "max": float(df_out[col].max()),
                    }
                    for col in ENGINEERED_FEATURE_NAMES
                }
            }
            summary_path = os.path.join(self.results_dir, "feature_engineering_summary.json")
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)

        return df_out
