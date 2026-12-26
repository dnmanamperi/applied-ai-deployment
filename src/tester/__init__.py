"""Model testing and evaluation module for ETTh1 Deep Learning forecasting & anomaly detection."""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.dataset.time_series import TimeSeriesDataset
from src.checkpoints import CheckpointManager
from src.models import build_model


class ModelTester:
    def __init__(self, config: dict):
        self.config = config
        self.tester_cfg = config.get("tester", {})
        self.thresholds = self.tester_cfg.get("gate_thresholds", {
            "max_mae": 2.0,
            "min_r2": 0.60,
        })
        self.results_dir = config.get("results", {}).get("evaluation_dir", "results/evaluation")
        self.dpi = config.get("results", {}).get("dpi", 200)
        os.makedirs(self.results_dir, exist_ok=True)

        self.checkpoint_mgr = CheckpointManager(config)

    def test(self, version: str = None, enforce_gate: bool = False) -> dict:
        v = version or self.config.get("project", {}).get("version", "2.0.0")
        ts_data = TimeSeriesDataset(self.config).load_and_prepare()
        X_test, y_test = ts_data["X_test"], ts_data["y_test"]
        scaler = ts_data["scaler"]
        target_idx = ts_data["target_idx"]
        ot_mean = scaler.mean_[target_idx]
        ot_scale = scaler.scale_[target_idx]

        y_true_c = y_test * ot_scale + ot_mean
        report = {"model_version": v, "dataset": "ETTh1", "models": {}}
        preds_for_plot = {}

        for m_type in ["lstm", "transformer"]:
            ckpt_path = os.path.join(self.checkpoint_mgr.directory, f"{m_type}_v{v}.pt")
            if not os.path.exists(ckpt_path):
                continue
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = build_model(m_type, ckpt["input_dim"], ckpt["pred_len"], ckpt["trainer_cfg"])
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            with torch.no_grad():
                y_pred_scaled = model(torch.tensor(X_test)).numpy()
            y_pred_c = y_pred_scaled * ot_scale + ot_mean
            preds_for_plot[m_type] = y_pred_c

            mae = float(mean_absolute_error(y_true_c, y_pred_c))
            rmse = float(np.sqrt(mean_squared_error(y_true_c, y_pred_c)))
            r2 = float(r2_score(y_true_c.flatten(), y_pred_c.flatten()))
            report["models"][m_type] = {"mae_c": mae, "rmse_c": rmse, "r2": r2}
            print(f"[TESTER] {m_type.upper()} Test -> MAE: {mae:.3f}°C | RMSE: {rmse:.3f}°C | R²: {r2:.4f}")

        if preds_for_plot:
            plt.figure(figsize=(11, 4.5))
            plt.plot(y_true_c[:150, 0], label="Actual OT (°C)", color="black", linewidth=1.5)
            colors = {"lstm": "#2b5c8f", "transformer": "#d95f02"}
            for m_type, y_pred_c in preds_for_plot.items():
                plt.plot(y_pred_c[:150, 0], label=f"{m_type.upper()} (t+1h)", color=colors.get(m_type, "blue"), linestyle="--")
            plt.title(f"ETTh1 Test Set: Oil Temperature Forecast Comparison (v{v})", fontsize=12, fontweight="bold")
            plt.xlabel("Test Hour")
            plt.ylabel("Oil Temperature (°C)")
            plt.legend()
            plt.grid(True, linestyle="--", alpha=0.4)
            plt.tight_layout()
            plt.savefig(os.path.join(self.results_dir, f"forecast_comparison_v{v}.png"), dpi=self.dpi)
            plt.close()

        ae_ckpt = os.path.join(self.checkpoint_mgr.directory, f"autoencoder_v{v}.pt")
        if os.path.exists(ae_ckpt):
            ckpt = torch.load(ae_ckpt, map_location="cpu", weights_only=False)
            ae = build_model("autoencoder", ckpt["input_dim"], ckpt["pred_len"], ckpt["trainer_cfg"])
            ae.load_state_dict(ckpt["model_state_dict"])
            ae.eval()
            with torch.no_grad():
                recon = ae(torch.tensor(X_test)).numpy()
            mse_per_win = np.mean((X_test - recon) ** 2, axis=(1, 2))
            thresh = float(np.percentile(mse_per_win, 95))
            anomalies = int(np.sum(mse_per_win > thresh))
            report["models"]["autoencoder"] = {
                "mean_recon_mse": float(np.mean(mse_per_win)),
                "p95_threshold": thresh,
                "flagged_test_windows": anomalies,
                "total_test_windows": int(len(mse_per_win)),
            }
            print(f"[TESTER] AUTOENCODER Test -> Mean MSE: {np.mean(mse_per_win):.4f} | P95 Threshold: {thresh:.4f} | Flagged: {anomalies}/{len(mse_per_win)}")

            plt.figure(figsize=(8, 4.5))
            plt.hist(mse_per_win, bins=50, color="#7570b3", edgecolor="black", alpha=0.8)
            plt.axvline(thresh, color="red", linestyle="--", linewidth=1.8, label=f"95th Percentile Threshold ({thresh:.4f})")
            plt.title(f"LSTM-Autoencoder Reconstruction Error Distribution (v{v})", fontsize=12, fontweight="bold")
            plt.xlabel("Reconstruction MSE")
            plt.ylabel("Window Count")
            plt.legend()
            plt.grid(axis="y", linestyle="--", alpha=0.4)
            plt.tight_layout()
            plt.savefig(os.path.join(self.results_dir, f"autoencoder_anomaly_dist_v{v}.png"), dpi=self.dpi)
            plt.close()

        out_path = os.path.join(self.results_dir, f"dl_evaluation_report_v{v}.json")
        gate_passed = True
        rejections = []

        max_mae = self.thresholds.get("max_mae", 2.5)
        min_r2 = self.thresholds.get("min_r2", 0.50)

        if "transformer" in report["models"]:
            t_mae = report["models"]["transformer"]["mae_c"]
            t_r2 = report["models"]["transformer"]["r2"]
            if t_mae > max_mae:
                gate_passed = False
                rejections.append(f"Transformer MAE {t_mae:.3f} exceeds max threshold {max_mae}")
            if t_r2 < min_r2:
                gate_passed = False
                rejections.append(f"Transformer R2 {t_r2:.4f} is below min threshold {min_r2}")

        report["gate_passed"] = gate_passed
        report["rejection_reasons"] = rejections

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        if enforce_gate and not gate_passed:
            print(f"[QUALITY GATE FAILED] Candidate version {v} rejected: {rejections}")
            sys.exit(1)
        elif enforce_gate:
            print(f"[QUALITY GATE PASSED] Candidate version {v} passed all thresholds (MAE <= {max_mae}, R2 >= {min_r2}).")

        return report
