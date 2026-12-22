# Results: Model Evaluation & Automated Quality Gate

This directory contains comprehensive evaluation reports, performance metrics, confusion matrices, and safety gate validation outputs.

---

## 1. Overview of Artifacts

| File Name | Format | Description |
| :--- | :--- | :--- |
| `evaluation_report_v1.0.0.json` | JSON | Formal evaluation metrics report for production candidate v1.0.0 detailing overall accuracy, macro F1, per-class recall, and gate decision. |
| `evaluation_report_v0.9.0-degraded.json` | JSON | Rejection audit report for degraded test model v0.9.0, demonstrating safety gate enforcement. |
| `confusion_matrix_v1.0.0.png` | Image (PNG) | Multiclass confusion matrix heatmap illustrating true vs predicted class distributions. |
| `per_class_recall_v1.0.0.png` | Image (PNG) | Per-class validation recall bar chart with the minimum arcing recall safety threshold line ($90\%$). |

---

## 2. Automated Quality Gate Policy

Before any model checkpoint can be promoted to the production model registry (`artifacts/registry/registered_models.json`), it must pass the evaluation gate configured in `configs/config.yaml`:

| Metric Name | Minimum Threshold | Production Candidate v1.0.0 | Gate Status |
| :--- | :--- | :--- | :--- |
| **Overall Accuracy** | $\ge 0.88$ ($88.0\%$) | $\approx 0.99+$ | **PASSED** |
| **Macro F1-Score** | $\ge 0.85$ ($85.0\%$) | $\approx 0.99+$ | **PASSED** |
| **Arcing Fault Recall** | $\ge 0.90$ ($90.0\%$) | $\approx 1.00$ ($100.0\%$) | **PASSED** |

### Safety-Critical Rationale for Arcing Fault Recall:
Arcing faults in power substations cause catastrophic oil vapor explosions and violent tank ruptures within milliseconds. A false negative (failing to detect an active arc) can cause grid collapse and multi-million-dollar asset destruction. Therefore, the gate requires **$\ge 90.0\%$ recall** specifically on `ARCING_FAULT` regardless of general accuracy.

---

## 3. Negative Testing & Gate Rejection Audit

To verify that the evaluation gate actively prevents faulty models from deploying:
- A degraded model (`v0.9.0-degraded`) trained with $N=1$ weak decision stump is evaluated against the gate.
- The gate detects sub-threshold performance (e.g., accuracy $< 88\%$, macro F1 $< 85\%$) and exits with non-zero exit code (`sys.exit(1)`), blocking registration and preventing silent regression in production pipelines.
