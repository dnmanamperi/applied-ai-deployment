# Results: Model Training & Checkpointing

This directory stores execution summaries, hyperparameter configurations, and loss metrics from model training runs.

---

## 1. Overview of Artifacts

| File Name | Format | Description |
| :--- | :--- | :--- |
| `training_summary_v1.0.0.json` | JSON | Primary production training run summary including sample counts, feature dimensions, validation log loss, and checkpoint path. |
| `training_summary_v0.9.0-degraded.json` | JSON | Degraded test model training run summary used for negative-testing the automated evaluation gate. |

---

## 2. Deep Learning Models (ETTh1 Time-Series)

All models are selectable via `trainer.model_type` in `configs/config.yaml` and trained with `AdamW`, `CosineAnnealingLR`, `LayerNorm`, `Dropout`, and `EarlyStopper`:

| Model | Syllabus Week | Checkpoint | Best Val MSE |
| :--- | :--- | :--- | :--- |
| **LSTMForecaster** | Week 6 (RNNs) | `artifacts/checkpoints/lstm_v2.0.0.pt` | `0.0319` |
| **TransformerForecaster** | Week 7 (Attention & Transformers) | `artifacts/checkpoints/transformer_v2.0.0.pt` | `0.0205` |
| **LSTMAutoencoder** | Week 9 (Autoencoders) | `artifacts/checkpoints/autoencoder_v2.0.0.pt` | `0.1237` |

Loss curves (`loss_curve_<model>_v2.0.0.png`) and JSON histories (`training_history_<model>_v2.0.0.json`) are saved in this directory.
