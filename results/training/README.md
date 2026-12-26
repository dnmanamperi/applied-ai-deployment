# Results: Model Training & Checkpointing

This directory stores loss history curves, hyperparameter configurations, and epoch logs for the Deep Learning models trained on the **ETTh1** dataset.

---

## 1. Overview of Artifacts

| File Name | Format | Description |
| :--- | :--- | :--- |
| `training_history_transformer_v2.0.0.json` | JSON | Epoch-by-epoch training and validation loss history for the Transformer forecaster. |
| `training_history_lstm_v2.0.0.json` | JSON | Training and validation loss history for the LSTM forecaster. |
| `training_history_autoencoder_v2.0.0.json` | JSON | Reconstruction training and validation loss history for the LSTM Autoencoder. |
| `loss_curve_*_v2.0.0.png` | Image (PNG) | Training vs. validation convergence curves confirming regularized training without overfitting. |

---

## 2. Deep Learning Models (ETTh1 Time-Series)

All models are selectable via `trainer.model_type` in `configs/config.yaml` and trained with `AdamW`, `CosineAnnealingLR`, `LayerNorm`, `Dropout`, and `EarlyStopper`:

| Model | Syllabus Week | Checkpoint | Best Val MSE |
| :--- | :--- | :--- | :--- |
| **TransformerForecaster** | Week 7 (Attention & Transformers) | `artifacts/checkpoints/transformer_v2.0.0.pt` | `0.0207` |
| **LSTMForecaster** | Week 6 (RNNs) | `artifacts/checkpoints/lstm_v2.0.0.pt` | `0.0319` |
| **LSTMAutoencoder** | Week 9 (Autoencoders) | `artifacts/checkpoints/autoencoder_v2.0.0.pt` | `0.1237` |
