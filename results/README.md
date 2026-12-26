# Results: Central Directory

This directory stores all experimental outputs, evaluation reports, visual diagnostic plots, and serving audit logs for the **ETTh1 Deep Learning Transformer Load & Oil Temperature Forecasting + Autoencoder Anomaly Detection** project.

---

## Directory Organization

```
results/
├── eda/                    # Correlation matrix, heatmaps & chronological train/val/test splits
│   ├── correlation_matrix.json
│   ├── correlation_heatmap.png
│   ├── etth1_oil_temp_timeseries.png
│   └── README.md
│
├── training/               # Neural network loss curves and training histories
│   ├── training_history_transformer_v2.0.0.json
│   ├── training_history_lstm_v2.0.0.json
│   ├── training_history_autoencoder_v2.0.0.json
│   ├── loss_curve_transformer_v2.0.0.png
│   ├── loss_curve_lstm_v2.0.0.png
│   ├── loss_curve_autoencoder_v2.0.0.png
│   └── README.md
│
├── evaluation/             # Held-out test-set quality gate report and comparative plots
│   ├── dl_evaluation_report_v2.0.0.json
│   ├── forecast_comparison_v2.0.0.png
│   ├── autoencoder_anomaly_dist_v2.0.0.png
│   └── README.md
│
├── inference/              # Real-time FastAPI serving logs and 24-step window predictions
│   ├── recent_predictions.jsonl
│   └── README.md
│
└── fm_dispatch/            # Foundation Model incident action plans and IEEE safety dispatches
    ├── incident_dispatch_ETTh1.json
    └── README.md
```

Each subfolder contains its own dedicated `README.md` providing domain rationale, metrics breakdown, and operational interpretation.
