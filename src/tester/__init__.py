"""Model testing and evaluation gate module."""

import json
import os
import sys
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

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
        os.makedirs(self.results_dir, exist_ok=True)

        self.feature_engineer = FeatureEngineer(config)
        self.preprocessor = TelemetryPreprocessor(config)
        self.checkpoint_mgr = CheckpointManager(config)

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
