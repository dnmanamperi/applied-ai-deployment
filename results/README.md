# Experimental & Operational Results Directory

This directory serves as the centralized repository for all experimental metrics, data analytics, diagnostic plots, evaluation gates, and serving audit logs across the Applied AI deployment lifecycle.

---

## Directory Organization & Lifecycle Mapping

```
results/
├── eda/                    # Exploratory data analysis, correlations & class distribution
│   ├── correlation_matrix.json
│   ├── correlation_heatmap.png
│   ├── class_distribution.png
│   └── README.md
│
├── feature_engineering/    # IEEE C57 diagnostic feature ratios & input/output schema
│   ├── feature_schema.json
│   ├── feature_engineering_summary.json
│   ├── engineered_features_distribution.png
│   └── README.md
│
├── preprocessing/          # StandardScaler parameters & normalization statistics
│   ├── feature_scaling_stats.json
│   └── README.md
│
├── training/               # Model training run summaries, log loss & early stopping
│   ├── training_summary_v1.0.0.json
│   ├── training_summary_v0.9.0-degraded.json
│   └── README.md
│
├── evaluation/             # Quality gate verification, confusion matrix & recall metrics
│   ├── evaluation_report_v1.0.0.json
│   ├── evaluation_report_v0.9.0-degraded.json
│   ├── confusion_matrix_v1.0.0.png
│   ├── per_class_recall_v1.0.0.png
│   └── README.md
│
├── inference/              # Real-time API telemetry audit logs & latency records
│   ├── recent_predictions.jsonl
│   └── README.md
│
└── fm_dispatch/            # Foundation Model incident action plans & switching orders
    ├── incident_dispatch_INC-TX-2026-9021.json
    └── README.md
```

Each subfolder contains its own dedicated `README.md` providing in-depth technical documentation, domain rationale, and interpretation guidelines.
