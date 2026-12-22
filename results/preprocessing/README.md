# Results: Telemetry Preprocessing & Normalization

This directory contains artifacts and statistical parameters describing the feature scaling stage of the ML pipeline.

---

## 1. Overview of Artifacts

| File Name | Format | Description |
| :--- | :--- | :--- |
| `feature_scaling_stats.json` | JSON | Exact empirical mean ($\mu$) and standard deviation ($\sigma$) fitted on the training split across all $16$ input features. |

---

## 2. Preprocessing Architecture & Leakage Prevention

To ensure strict data hygiene and prevent data leakage:
1. **Fit-Transform Boundary:**
   - The `StandardScaler` is fitted **strictly on the training partition** ($X_{\text{train}}$, $75\%$ of samples).
   - The validation split ($X_{\text{val}}$, $25\%$ of samples) and production inference payloads are transformed using the saved training parameters without re-fitting.
2. **Formula:**
   $$z = \frac{x - \mu}{\sigma}$$
   where $\mu$ is the training feature mean and $\sigma$ is the training feature standard deviation.
3. **Artifact Persistence:**
   - Preprocessing parameters are serialized as `artifacts/checkpoints/scaler.joblib` to guarantee identical scaling during real-time FastAPI serving.
