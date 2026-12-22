"""Model testing and evaluation gate module."""

import json
import os
import sys
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.feature_engineering import FeatureEngineer
from src.preprocessing import TelemetryPreprocessor
from src.checkpoints import CheckpointManager

class ModelTester:
    def __init__(self, config: dict):
        self.config = config
        self.tester_cfg = config.get("tester", {})
        self.thresholds = self.tester_cfg.get("gate_thresholds", {
            "min_accuracy": 0.88,
            "min_macro_f1": 0.85,
            "min_arcing_recall": 0.90,
        })
        self.results_dir = config.get("results", {}).get("evaluation_dir", "results/evaluation")
        self.dpi = config.get("results", {}).get("dpi", 200)
        os.makedirs(self.results_dir, exist_ok=True)

        self.feature_engineer = FeatureEngineer(config)
        self.preprocessor = TelemetryPreprocessor(config)
        self.checkpoint_mgr = CheckpointManager(config)

    def _generate_evaluation_plots(self, y_true, y_pred, classes: list, version: str):
        # 1. Confusion Matrix
        cm = confusion_matrix(y_true, y_pred, labels=classes)
        plt.figure(figsize=(8, 7))
        im = plt.imshow(cm, interpolation="nearest", cmap="Blues")
        plt.title(f"Confusion Matrix (Model Version {version})", fontsize=12, fontweight="bold", pad=12)
        plt.colorbar(im, fraction=0.046, pad=0.04)
        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes, rotation=40, ha="right", fontsize=9)
        plt.yticks(tick_marks, classes, fontsize=9)

        # Annotate counts inside cells
        thresh = cm.max() / 2.0
        for i in range(len(classes)):
            for j in range(len(classes)):
                plt.text(j, i, format(cm[i, j], "d"),
                         ha="center", va="center",
                         color="white" if cm[i, j] > thresh else "black",
                         fontsize=10, fontweight="bold")

        plt.ylabel("True Fault Label", fontsize=10, fontweight="bold")
        plt.xlabel("Predicted Fault Label", fontsize=10, fontweight="bold")
        plt.tight_layout()
        cm_path = os.path.join(self.results_dir, f"confusion_matrix_v{version}.png")
        plt.savefig(cm_path, dpi=self.dpi)
        plt.close()

        # 2. Per-class Recall Bar Chart with Safety Gate Threshold line
        _, rec, _, _ = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
        plt.figure(figsize=(9, 5))
        colors = ["#2b5c8f" if c != "ARCING_FAULT" else "#d95f02" for c in classes]
        bars = plt.bar(classes, rec, color=colors, edgecolor="black", alpha=0.85)
        plt.axhline(y=self.thresholds.get("min_arcing_recall", 0.90), color="red", linestyle="--", linewidth=1.5,
                    label=f"Min Arcing Recall Gate ({self.thresholds.get('min_arcing_recall', 0.90):.2f})")
        plt.title(f"Per-Class Validation Recall (Model Version {version})", fontsize=12, fontweight="bold")
        plt.ylabel("Recall Score", fontsize=10)
        plt.ylim(0, 1.1)
        plt.xticks(rotation=20, ha="right", fontsize=9)
        plt.grid(axis="y", linestyle="--", alpha=0.5)
        plt.legend(loc="lower right")

        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.02, f"{yval:.2f}",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")

        plt.tight_layout()
        recall_path = os.path.join(self.results_dir, f"per_class_recall_v{version}.png")
        plt.savefig(recall_path, dpi=self.dpi)
        plt.close()

    def test(self, version: str = None, enforce_gate: bool = False) -> dict:
        v = version or self.config.get("project", {}).get("version", "1.0.0")
        ckpt = self.checkpoint_mgr.load_checkpoint(v)
        model = ckpt["model"]

        val_cache_path = os.path.join(self.checkpoint_mgr.directory, "validation_split.joblib")
        if not os.path.exists(val_cache_path):
            raise FileNotFoundError(f"Validation split not found at {val_cache_path}")

        X_val_raw, y_val = joblib.load(val_cache_path)

        # 1. Apply feature engineering to validation split
        X_val_feat = self.feature_engineer.transform(X_val_raw, is_training=False)

        # 2. Preprocess / Scale using fitted scaler
        X_val_scaled = self.preprocessor.transform(X_val_feat)

        y_pred = model.predict(X_val_scaled)

        # Generate visual evaluation plots (confusion matrix & per-class recall)
        self._generate_evaluation_plots(y_val, y_pred, list(model.classes_), v)

        acc = float(accuracy_score(y_val, y_pred))
        prec, rec, f1, _ = precision_recall_fscore_support(y_val, y_pred, average="macro", zero_division=0)

        # Per-class metrics
        class_prec, class_rec, class_f1, _ = precision_recall_fscore_support(
            y_val, y_pred, labels=model.classes_, zero_division=0
        )
        per_class_metrics = {}
        for i, cls_name in enumerate(model.classes_):
            per_class_metrics[cls_name] = {
                "precision": float(class_prec[i]),
                "recall": float(class_rec[i]),
                "f1_score": float(class_f1[i]),
            }

        arcing_recall = per_class_metrics.get("ARCING_FAULT", {}).get("recall", 0.0)

        passed_gate = (
            acc >= self.thresholds["min_accuracy"]
            and f1 >= self.thresholds["min_macro_f1"]
            and arcing_recall >= self.thresholds["min_arcing_recall"]
        )

        reasons = []
        if acc < self.thresholds["min_accuracy"]:
            reasons.append(f"Accuracy {acc:.4f} < {self.thresholds['min_accuracy']}")
        if f1 < self.thresholds["min_macro_f1"]:
            reasons.append(f"Macro F1 {f1:.4f} < {self.thresholds['min_macro_f1']}")
        if arcing_recall < self.thresholds["min_arcing_recall"]:
            reasons.append(f"Arcing Fault Recall {arcing_recall:.4f} < {self.thresholds['min_arcing_recall']}")

        report = {
            "model_version": v,
            "metrics": {
                "accuracy": acc,
                "macro_precision": float(prec),
                "macro_recall": float(rec),
                "macro_f1": float(f1),
                "arcing_fault_recall": float(arcing_recall),
            },
            "per_class": per_class_metrics,
            "thresholds": self.thresholds,
            "gate_passed": passed_gate,
            "rejection_reasons": reasons,
        }

        output_path = os.path.join(self.results_dir, f"evaluation_report_v{v}.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        print(f"=== [TESTER REPORT] Version {v} ===")
        print(f"Accuracy:            {acc:.4f} (Threshold >= {self.thresholds['min_accuracy']})")
        print(f"Macro F1-score:      {f1:.4f} (Threshold >= {self.thresholds['min_macro_f1']})")
        print(f"Arcing Fault Recall: {arcing_recall:.4f} (Threshold >= {self.thresholds['min_arcing_recall']})")
        print(f"Registration Gate:   {'PASSED [APPROVED TO REGISTER]' if passed_gate else 'FAILED [REJECTED]'}")

        if not passed_gate:
            print("Rejection reasons:")
            for r in reasons:
                print(f" - {r}")
            if enforce_gate:
                print("Registration gate enforced: Halting pipeline.")
                sys.exit(1)

        return report
