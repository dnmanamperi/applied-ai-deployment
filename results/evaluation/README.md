# Results: Deep Learning Model Evaluation (`ETTh1`)

This directory contains held-out test-set evaluation metrics and comparison plots for the PyTorch Deep Learning models trained on the **ETTh1** real-world electricity transformer dataset.

---

## 1. Overview of Artifacts

| File Name | Format | Description |
| :--- | :--- | :--- |
| `dl_evaluation_report_v2.0.0.json` | JSON | Test-set MAE ($^\circ\text{C}$), RMSE ($^\circ\text{C}$), $R^2$, and Autoencoder anomaly thresholds. |
| `forecast_comparison_v2.0.0.png` | Image (PNG) | Actual vs. LSTM vs. Transformer 6-hour-ahead Oil Temperature (`OT`) forecast comparison. |
| `autoencoder_anomaly_dist_v2.0.0.png` | Image (PNG) | LSTM-Autoencoder reconstruction MSE distribution with 95th-percentile anomaly threshold. |

---

## 2. Test-Set Benchmark Results (`v2.0.0`)

| Model | Syllabus Topic | MAE ($^\circ\text{C}$) | RMSE ($^\circ\text{C}$) | $R^2$ |
| :--- | :--- | :--- | :--- | :--- |
| **LSTMForecaster** | Week 6 (RNNs) | `1.323` | `1.769` | `0.6115` |
| **TransformerForecaster** | Week 7 (Attention & Transformers) | **`1.037`** | **`1.408`** | **`0.7538`** |

- **LSTM-Autoencoder (Week 9):** Mean Reconstruction MSE = `0.1437`, 95th-Percentile Anomaly Threshold = `0.2073` (`130 / 2,584` test windows flagged).
