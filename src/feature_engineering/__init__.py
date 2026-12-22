"""Feature Engineering Analytics and Visualization Module.

Generates:
1. Engineered features distribution and pair relationships
2. feature_schema.json detailing exact inputs to the ML model
3. Visual comparison plots between raw signals and engineered indices
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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
        self.dpi = config.get("results", {}).get("dpi", 200)
        os.makedirs(self.results_dir, exist_ok=True)

    def transform(self, df: pd.DataFrame, is_training: bool = False) -> pd.DataFrame:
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
            self._generate_artifacts(df, df_out)

        return df_out

    def _generate_artifacts(self, raw_df: pd.DataFrame, engineered_df: pd.DataFrame):
        raw_cols = [c for c in raw_df.columns if c != "fault_label"]
        engineered_cols = ENGINEERED_FEATURE_NAMES
        final_input_features = raw_cols + engineered_cols

        # 1. Save detailed Feature Schema (Exact Input & Output definition)
        schema = {
            "model_input_schema": {
                "total_input_features_count": len(final_input_features),
                "raw_telemetry_features": raw_cols,
                "engineered_features": engineered_cols,
                "feature_descriptions": {
                    "voltage_kv": "Substation line voltage (kV)",
                    "current_load_amps": "Transformer primary continuous load current (A)",
                    "thd_voltage_pct": "Voltage Total Harmonic Distortion percentage (%)",
                    "neutral_current_amps": "Unbalanced neutral earth return current (A)",
                    "winding_temp_c": "Hotspot internal copper winding temperature (C)",
                    "oil_temp_c": "Top insulating oil temperature (C)",
                    "h2_ppm": "Dissolved Hydrogen gas in dielectric oil (ppm)",
                    "ch4_ppm": "Dissolved Methane gas in dielectric oil (ppm)",
                    "c2h2_ppm": "Dissolved Acetylene gas in oil - signature arcing indicator (ppm)",
                    "vibration_mms": "Tank/core mechanical vibration RMS velocity (mm/s)",
                    "temp_differential_c": "Winding-to-oil temperature differential indicator (C)",
                    "neutral_ratio": "Ratio of neutral current to continuous load current",
                    "total_combustible_gas_ppm": "Total Dissolved Combustible Gas (TDCG = H2 + CH4 + C2H2)",
                    "rogers_ch4_h2_ratio": "Rogers ratio (CH4/H2) separating thermal from corona faults",
                    "rogers_c2h2_ch4_ratio": "Rogers ratio (C2H2/CH4) identifying severe arcing faults",
                    "power_loss_estimate": "Estimated harmonic loss dissipation index (kW)"
                }
            },
            "model_output_schema": {
                "target_column": "fault_label",
                "classes_count": len(self.config.get("dataset", {}).get("classes", [])),
                "classes": self.config.get("dataset", {}).get("classes", []),
                "class_descriptions": {
                    "NORMAL": "Transformer operating within nominal IEEE thresholds",
                    "PARTIAL_DISCHARGE": "Localized dielectric breakdown and corona ionization",
                    "THERMAL_OVERHEATING": "Excessive cellulose insulation and oil thermal degradation",
                    "ARCING_FAULT": "High-energy electrical arcing breakdown across windings",
                    "CORE_SATURATION": "Magnetic core overexcitation and harmonic distortion"
                }
            }
        }
        schema_path = os.path.join(self.results_dir, "feature_schema.json")
        with open(schema_path, "w", encoding="utf-8") as f:
            json.dump(schema, f, indent=2)

        # 2. Save summary statistics
        summary = {
            "num_samples": len(engineered_df),
            "engineered_features_statistics": {
                col: {
                    "mean": float(engineered_df[col].mean()),
                    "std": float(engineered_df[col].std()),
                    "min": float(engineered_df[col].min()),
                    "max": float(engineered_df[col].max()),
                }
                for col in ENGINEERED_FEATURE_NAMES
            }
        }
        summary_path = os.path.join(self.results_dir, "feature_engineering_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        # 3. Plot Engineered Feature Distributions
        fig, axes = plt.subplots(2, 3, figsize=(15, 9))
        axes = axes.flatten()

        for idx, col in enumerate(ENGINEERED_FEATURE_NAMES):
            ax = axes[idx]
            ax.hist(engineered_df[col], bins=30, color="#1f77b4", edgecolor="black", alpha=0.75)
            ax.set_title(col, fontsize=11, fontweight="bold")
            ax.grid(axis="y", linestyle="--", alpha=0.5)

        plt.suptitle("Distributions of Engineered Electrical Diagnostic Features", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plot_path = os.path.join(self.results_dir, "engineered_features_distribution.png")
        plt.savefig(plot_path, dpi=self.dpi)
        plt.close()
