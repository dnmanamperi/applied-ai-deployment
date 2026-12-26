# Dataset Directory

## 1. Public Real-World Dataset: `ETTh1.csv` (Electricity Transformer Dataset)
- **Source:** [zhouhaoyi/ETDataset](https://github.com/zhouhaoyi/ETDataset) (`ETT-small/ETTh1.csv`)
- **Samples:** 17,420 hourly records (`2016-07-01 00:00:00` to `2018-06-26 19:00:00`)
- **Missing Values:** 0
- **Features:**
  - `date`: Timestamp (hourly)
  - `HUFL`: High UseFul Load
  - `HULL`: High UseLess Load
  - `MUFL`: Middle UseFul Load
  - `MULL`: Middle UseLess Load
  - `LUFL`: Low UseFul Load
  - `LULL`: Low UseLess Load
- **Target:**
  - `OT`: Oil Temperature ($^\circ\text{C}$)

## 2. Legacy Synthetic Dataset: `transformer_telemetry.csv`
- Retained for backward compatibility with `dataset.source: "synthetic_telemetry"` in `configs/config.yaml`.
