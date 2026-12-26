# Results: Exploratory Data Analysis (EDA)

This directory contains exploratory data analysis artifacts, correlation metrics, and time-series target visualizations generated from the real-world benchmark **ETDataset (`ETTh1.csv`)**.

---

## 1. Overview of Artifacts

| File Name | Format | Description |
| :--- | :--- | :--- |
| `correlation_matrix.json` | JSON | Pairwise Pearson correlation coefficients across ETTh1 electrical load and oil temperature features. |
| `correlation_heatmap.png` | Image (PNG) | Correlation matrix heatmap of load variables (`HUFL`, `HULL`, `MUFL`, `MULL`, `LUFL`, `LULL`) and target (`OT`). |
| `etth1_oil_temp_timeseries.png` | Image (PNG) | Chronological Train (70%) / Validation (15%) / Test (15%) split visualization of Oil Temperature (`OT`). |

---

## 2. ETTh1 Correlation & Dynamics

1. **Load vs. Temperature Correlation:**
   - Useful and useless loads across high, middle, and low voltage tiers demonstrate strong diurnal and seasonal cyclic behavior.
   - Oil Temperature (`OT`) shows continuous thermal inertia lags relative to peak load currents.
2. **Chronological Splitting:**
   - Strict chronological ordering (Train: 12,194 records, Val: 2,613 records, Test: 2,613 records) avoids look-ahead data leakage across sequence boundaries.
