# Dataset Directory

## 1. Public Real-World Benchmark: `ETTh1.csv` (Electricity Transformer Dataset)
- **Source:** [zhouhaoyi/ETDataset](https://github.com/zhouhaoyi/ETDataset) (`ETT-small/ETTh1.csv`)
- **Samples:** 17,420 hourly records (`2016-07-01 00:00:00` to `2018-06-26 19:00:00`)
- **Missing Values:** 0
- **Input Variables:**
  - `date`: Hourly timestamp
  - `HUFL`: High UseFul Load
  - `HULL`: High UseLess Load
  - `MUFL`: Middle UseFul Load
  - `MULL`: Middle UseLess Load
  - `LUFL`: Low UseFul Load
  - `LULL`: Low UseLess Load
- **Target Variable:**
  - `OT`: Oil Temperature ($^\circ\text{C}$)
- **Sliding-Window Setup:**
  - Input sequence length ($L=24$ hours)
  - Forecast horizon ($H=6$ hours ahead)
