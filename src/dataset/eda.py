"""Exploratory Data Analysis and Correlation Analytics Module.

Generates:
1. Feature correlation matrix (Pearson)
2. Target vs feature boxplots / distributions
3. High-resolution publication plots in results/eda/
4. correlation_matrix.json containing exact numeric pairwise correlations
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.dataset import TelemetryDataset

class EDAService:
    def __init__(self, config: dict):
        self.config = config
        self.eda_dir = config.get("results", {}).get("eda_dir", "results/eda")
        self.dpi = config.get("results", {}).get("dpi", 200)
        os.makedirs(self.eda_dir, exist_ok=True)

    def analyze(self, df: pd.DataFrame = None) -> dict:
        if df is None:
            dataset_handler = TelemetryDataset(self.config)
            df = pd.read_csv(dataset_handler.raw_path)

        numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns]
        corr_matrix = df[numeric_cols].corr()

        # 1. Save correlation JSON
        corr_dict = {col: corr_matrix[col].to_dict() for col in numeric_cols}
        corr_json_path = os.path.join(self.eda_dir, "correlation_matrix.json")
        with open(corr_json_path, "w", encoding="utf-8") as f:
            json.dump(corr_dict, f, indent=2)

        # 2. Plot Correlation Heatmap
        plt.figure(figsize=(10, 8))
        im = plt.imshow(corr_matrix.values, cmap="coolwarm", vmin=-1, vmax=1)
        plt.colorbar(im, fraction=0.046, pad=0.04, label="Pearson Correlation")
        plt.xticks(range(len(numeric_cols)), numeric_cols, rotation=45, ha="right", fontsize=9)
        plt.yticks(range(len(numeric_cols)), numeric_cols, fontsize=9)
        plt.title("Electrical Telemetry Feature Correlation Matrix", fontsize=12, fontweight="bold", pad=12)

        # Annotate text
        for i in range(len(numeric_cols)):
            for j in range(len(numeric_cols)):
                val = corr_matrix.iloc[i, j]
                plt.text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if abs(val) > 0.5 else "black", fontsize=8)

        plt.tight_layout()
        heatmap_path = os.path.join(self.eda_dir, "correlation_heatmap.png")
        plt.savefig(heatmap_path, dpi=self.dpi)
        plt.close()

        # 3. Class Distribution Bar Chart
        if "fault_label" in df.columns:
            counts = df["fault_label"].value_counts()
            plt.figure(figsize=(9, 5))
            colors = ["#2b5c8f", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]
            bars = plt.bar(counts.index, counts.values, color=colors[:len(counts)], edgecolor="black", alpha=0.85)
            plt.title("Transformer Fault Class Distribution (Synthetic IEEE C57 Telemetry)", fontsize=12, fontweight="bold")
            plt.xlabel("Fault Category", fontsize=10)
            plt.ylabel("Number of Samples", fontsize=10)
            plt.xticks(rotation=15, ha="right")
            plt.grid(axis="y", linestyle="--", alpha=0.5)

            for bar in bars:
                yval = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2.0, yval + 20, int(yval), ha="center", va="bottom", fontsize=9, fontweight="bold")

            plt.tight_layout()
            dist_path = os.path.join(self.eda_dir, "class_distribution.png")
            plt.savefig(dist_path, dpi=self.dpi)
            plt.close()

        # 4. Time-Series Split & Oil Temperature Trend (for ETTh1)
        if "OT" in df.columns and "date" in df.columns:
            ds_cfg = self.config.get("dataset", {})
            n = len(df)
            train_end = int(n * ds_cfg.get("train_ratio", 0.70))
            val_end = int(n * (ds_cfg.get("train_ratio", 0.70) + ds_cfg.get("val_ratio", 0.15)))

            plt.figure(figsize=(12, 4.5))
            plt.plot(range(0, train_end), df["OT"].iloc[:train_end], label="Train (70%)", color="#2b5c8f", linewidth=0.8)
            plt.plot(range(train_end, val_end), df["OT"].iloc[train_end:val_end], label="Validation (15%)", color="#d95f02", linewidth=0.8)
            plt.plot(range(val_end, n), df["OT"].iloc[val_end:], label="Test (15%)", color="#66a61e", linewidth=0.8)
            plt.title("ETTh1 Transformer Oil Temperature (OT) — Chronological Split", fontsize=12, fontweight="bold")
            plt.xlabel("Hourly Time Step", fontsize=10)
            plt.ylabel("Oil Temperature (°C)", fontsize=10)
            plt.legend(loc="upper right")
            plt.grid(True, linestyle="--", alpha=0.4)
            plt.tight_layout()
            ts_path = os.path.join(self.eda_dir, "etth1_oil_temp_timeseries.png")
            plt.savefig(ts_path, dpi=self.dpi)
            plt.close()

        print(f"[EDA] Correlation matrix & heatmap saved -> {self.eda_dir}")
        return corr_dict
