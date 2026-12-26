# Results: Exploratory Data Analysis (EDA)

This directory contains exploratory data analysis artifacts, correlation metrics, and target distribution analyses generated from the raw transformer substation telemetry dataset (`data/transformer_telemetry.csv`).

---

## 1. Overview of Artifacts

| File Name | Format | Description |
| :--- | :--- | :--- |
| `correlation_matrix.json` | JSON | Machine-readable pairwise Pearson correlation coefficients across all numerical telemetry features. |
| `correlation_heatmap.png` | Image (PNG) | High-resolution publication-quality correlation matrix heatmap highlighting feature interactions. |
| `etth1_oil_temp_timeseries.png` | Image (PNG) | Chronological Train (70%) / Validation (15%) / Test (15%) split of ETTh1 Transformer Oil Temperature (`OT`). |
| `class_distribution.png` | Image (PNG) | Bar chart displaying target class frequency distribution (legacy synthetic classification mode). |

---

## 2. Telemetry Correlation Analysis

The Pearson correlation analysis evaluates relationships between electrical operating variables (`voltage_kv`, `current_load_amps`, `thd_voltage_pct`, `neutral_current_amps`, `vibration_mms`), thermal hotspot readings (`winding_temp_c`, `oil_temp_c`), and dissolved gas analysis (DGA) gases (`h2_ppm`, `ch4_ppm`, `c2h2_ppm`).

### Key Multicollinearity & Diagnostic Findings:
1. **Thermal Coupling ($r \approx 0.70 - 0.85$):**
   - Hotspot winding temperature (`winding_temp_c`) and top oil temperature (`oil_temp_c`) exhibit strong positive linear correlation, confirming physical heat transfer dynamics within oil-immersed transformers.
2. **Dissolved Gas Decomposition ($r \approx 0.65 - 0.80$):**
   - Hydrogen ($H_2$) and Methane ($CH_4$) correlate during thermal overheating and partial discharge events, as high-energy thermal decomposition degrades mineral oil hydrocarbon chains.
3. **Acetylene ($C_2H_2$) Isolation:**
   - Acetylene concentration remains near zero under normal and mild thermal conditions, but spikes dramatically during high-energy electrical arcing ($> 700^\circ\text{C}$ arc channel temperature), acting as an orthogonal, high-separation feature.
4. **Harmonic and Phase Unbalance ($r \approx 0.55 - 0.65$):**
   - Neutral current (`neutral_current_amps`) correlates with Total Harmonic Distortion (`thd_voltage_pct`) and vibration velocity (`vibration_mms`) due to magnetostrictive forces during core saturation.

---

## 3. Class Balance & Sampling Strategy

The dataset contains $3,000$ telemetry samples balanced across 5 primary operational categories:
- `NORMAL` (nominal IEEE C57 baseline)
- `PARTIAL_DISCHARGE` (corona and localized dielectric failure)
- `THERMAL_OVERHEATING` (cellulose and oil degradation)
- `ARCING_FAULT` (high-energy spark breakdown)
- `CORE_SATURATION` (overexcitation and harmonic flux leakage)

Stratified 75/25 train-validation splitting ensures class proportions are preserved identically across training and validation splits.
