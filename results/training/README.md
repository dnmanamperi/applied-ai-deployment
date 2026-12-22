# Results: Model Training & Checkpointing

This directory stores execution summaries, hyperparameter configurations, and loss metrics from model training runs.

---

## 1. Overview of Artifacts

| File Name | Format | Description |
| :--- | :--- | :--- |
| `training_summary_v1.0.0.json` | JSON | Primary production training run summary including sample counts, feature dimensions, validation log loss, and checkpoint path. |
| `training_summary_v0.9.0-degraded.json` | JSON | Degraded test model training run summary used for negative-testing the automated evaluation gate. |

---

## 2. Training Convergence & Early Stopping

- **Model Architecture:** Balanced Random Forest Classifier (`RandomForestClassifier` with $120$ estimators, maximum tree depth of $14$, and balanced class weighting).
- **Optimization Criterion:** Multi-class cross-entropy / Log Loss evaluated on the held-out validation set.
- **Early Stopping Monitor:** Tracks validation log loss with patience threshold $P = 3$ and minimum delta $\delta = 0.001$.
- **Checkpoint Serialization:** Fitted model weights and feature contracts are bundled into `artifacts/checkpoints/transformer_fault_v{version}.joblib`.
