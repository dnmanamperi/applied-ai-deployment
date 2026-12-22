# Results: Feature Engineering & Schema Specification

This directory documents the domain-specific electrical feature engineering pipeline implemented according to **IEEE Std C57.104** (Guide for the Interpretation of Gases Generated in Oil-Immersed Transformers) and electrical substation diagnostic principles.

---

## 1. Overview of Artifacts

| File Name | Format | Description |
| :--- | :--- | :--- |
| `feature_schema.json` | JSON | Complete contract defining the $16$ input features, their physical units, descriptions, and the $5$ target output classes. |
| `feature_engineering_summary.json` | JSON | Descriptive summary statistics (mean, std, min, max) for all derived engineering ratios. |
| `engineered_features_distribution.png` | Image (PNG) | Histograms detailing the empirical distribution of each engineered diagnostic feature. |

---

## 2. Model Input & Output Contract

### A. Final Model Input Features ($16$ Features Total)

The trained classifier takes a 16-dimensional continuous feature vector:

#### 1. Raw Telemetry Features ($10$ Signals):
1. `voltage_kv`: Substation line voltage ($kV$).
2. `current_load_amps`: Transformer primary continuous load current ($A$).
3. `thd_voltage_pct`: Voltage Total Harmonic Distortion percentage ($\%$).
4. `neutral_current_amps`: Unbalanced neutral earth return current ($A$).
5. `winding_temp_c`: Hotspot internal copper winding temperature ($^\circ C$).
6. `oil_temp_c`: Top insulating oil temperature ($^\circ C$).
7. `h2_ppm`: Dissolved Hydrogen gas concentration ($ppm$).
8. `ch4_ppm`: Dissolved Methane gas concentration ($ppm$).
9. `c2h2_ppm`: Dissolved Acetylene gas concentration ($ppm$).
10. `vibration_mms`: Tank/core mechanical vibration RMS velocity ($mm/s$).

#### 2. Domain-Engineered Features ($6$ Ratios & Indices):
1. `temp_differential_c`: Internal thermal stress index calculated as $\Delta T = T_{\text{winding}} - T_{\text{oil}}$. Captures blocked cooling ducts or localized hotspot overheating before top oil reaches equilibrium.
2. `neutral_ratio`: Phase unbalance index calculated as $I_{\text{neutral}} / (I_{\text{load}} + \epsilon)$. Detects asymmetric loading or turn-to-turn winding insulation shorts.
3. `total_combustible_gas_ppm`: Total Dissolved Combustible Gas (TDCG) calculated as $\text{TDCG} = H_2 + CH_4 + C_2H_2$. Standard IEEE C57 severity screening metric.
4. `rogers_ch4_h2_ratio`: Key Rogers gas ratio calculated as $CH_4 / (H_2 + \epsilon)$. Differentiates low-energy corona/partial discharge ($\text{ratio} < 0.1$) from thermal overheating of oil ($\text{ratio} > 1.0$).
5. `rogers_c2h2_ch4_ratio`: Rogers high-energy arcing ratio calculated as $C_2H_2 / (CH_4 + \epsilon)$. Rapidly isolates high-energy arc flashovers and switch contact failures.
6. `power_loss_estimate`: Estimated non-linear harmonic loss index calculated as $P_{\text{loss}} \propto I_{\text{load}}^2 \times (\text{THD} / 100) / 1000$. Quantifies eddy current losses during core saturation.

---

### B. Final Model Output Classes ($5$ Categorical Classes)

The classifier outputs calibrated posterior probabilities across 5 mutually exclusive operational states:

| Class Label | IEEE Diagnostic Category | Criticality | Immediate Action Required |
| :--- | :--- | :--- | :--- |
| `NORMAL` | Baseline nominal grid operation | Low | Continue standard SCADA polling |
| `PARTIAL_DISCHARGE` | Corona & void ionization | Medium | Schedule dielectric loss test |
| `THERMAL_OVERHEATING` | Cellulose insulation thermal stress | High | Throttle active load; engage auxiliary cooling |
| `ARCING_FAULT` | High-energy dielectric arc breakdown | Critical | **Trip busbar & open breakers immediately** |
| `CORE_SATURATION` | Magnetic overexcitation & harmonic flux | High | Tap changer adjustment / harmonic filtering |
