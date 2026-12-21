"""Evaluation and registration gate for transformer fault model."""

import argparse
import json
import os
import sys
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report

# Gating Thresholds Justification (Rubric requirement):
# 1. Macro F1-score >= 0.85: Balanced operational effectiveness across all fault types.
# 2. Arcing Fault Recall >= 0.90: Arcing is safety-critical; missing an arcing fault causes fire or explosion.
# 3. Overall Accuracy >= 0.88: Ensures low false alarm rates for grid control center operators.
GATE_THRESHOLDS = {
    "min_accuracy": 0.88,
    "min_macro_f1": 0.85,
    "min_arcing_recall": 0.90,
}

def evaluate_model(model_path: str, val_path: str) -> dict:
    artifact = joblib.load(model_path)
    pipeline = artifact["model"]
    version = artifact.get("version", "unknown")
    
    X_val, y_val = joblib.load(val_path)
    y_pred = pipeline.predict(X_val)
    
    acc = float(accuracy_score(y_val, y_pred))
    prec, rec, f1, support = precision_recall_fscore_support(y_val, y_pred, average="macro", zero_division=0)
    
    # Per-class metrics
    class_prec, class_rec, class_f1, _ = precision_recall_fscore_support(
        y_val, y_pred, labels=pipeline.classes_, zero_division=0
    )
    per_class_metrics = {}
    for i, cls_name in enumerate(pipeline.classes_):
        per_class_metrics[cls_name] = {
            "precision": float(class_prec[i]),
            "recall": float(class_rec[i]),
            "f1_score": float(class_f1[i]),
        }
        
    arcing_recall = per_class_metrics.get("ARCING_FAULT", {}).get("recall", 0.0)
    
    passed_gate = (
        acc >= GATE_THRESHOLDS["min_accuracy"]
        and f1 >= GATE_THRESHOLDS["min_macro_f1"]
        and arcing_recall >= GATE_THRESHOLDS["min_arcing_recall"]
    )
    
    reasons = []
    if acc < GATE_THRESHOLDS["min_accuracy"]:
        reasons.append(f"Accuracy {acc:.4f} < {GATE_THRESHOLDS['min_accuracy']}")
    if f1 < GATE_THRESHOLDS["min_macro_f1"]:
        reasons.append(f"Macro F1 {f1:.4f} < {GATE_THRESHOLDS['min_macro_f1']}")
    if arcing_recall < GATE_THRESHOLDS["min_arcing_recall"]:
        reasons.append(f"Arcing Fault Recall {arcing_recall:.4f} < {GATE_THRESHOLDS['min_arcing_recall']}")
        
    report = {
        "model_version": version,
        "metrics": {
            "accuracy": acc,
            "macro_precision": float(prec),
            "macro_recall": float(rec),
            "macro_f1": float(f1),
            "arcing_fault_recall": float(arcing_recall),
        },
        "per_class": per_class_metrics,
        "thresholds": GATE_THRESHOLDS,
        "gate_passed": passed_gate,
        "rejection_reasons": reasons,
    }
    
    return report

def main():
    parser = argparse.ArgumentParser(description="Evaluate model and test registration gate")
    parser.add_argument("--model", type=str, required=True, help="Path to trained model artifact")
    parser.add_argument("--val-data", type=str, default="artifacts/models/validation_split.joblib")
    parser.add_argument("--report-out", type=str, default="artifacts/evaluation_report.json")
    parser.add_argument("--enforce-gate", action="store_true", help="Exit with code 1 if gate fails")
    args = parser.parse_args()
    
    report = evaluate_model(args.model, args.val_data)
    
    os.makedirs(os.path.dirname(args.report_out), exist_ok=True)
    with open(args.report_out, "w") as f:
        json.dump(report, f, indent=2)
        
    print(f"=== EVALUATION REPORT for Version {report['model_version']} ===")
    print(f"Accuracy:            {report['metrics']['accuracy']:.4f} (Threshold >= {GATE_THRESHOLDS['min_accuracy']})")
    print(f"Macro F1-score:      {report['metrics']['macro_f1']:.4f} (Threshold >= {GATE_THRESHOLDS['min_macro_f1']})")
    print(f"Arcing Fault Recall: {report['metrics']['arcing_fault_recall']:.4f} (Threshold >= {GATE_THRESHOLDS['min_arcing_recall']})")
    print(f"Registration Gate Status: {'PASSED [APPROVED TO REGISTER]' if report['gate_passed'] else 'FAILED [REJECTED]'}")
    
    if not report["gate_passed"]:
        print("Rejection reasons:")
        for r in report["rejection_reasons"]:
            print(f" - {r}")
        if args.enforce_gate:
            print("Enforcing registration gate: Pipeline terminated due to quality regression.")
            sys.exit(1)

if __name__ == "__main__":
    main()
