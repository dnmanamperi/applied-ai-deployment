"""Time-Series Dataset & Sliding-Window Feature Engineering for ETTh1.

Handles:
1. Chronological Train / Val / Test splitting (zero data leakage)
2. Cyclical time feature engineering (hour, day-of-week, month sin/cos)
3. StandardScaler normalization fitted strictly on the training split
4. Sliding-window sequence generation (seq_len -> pred_len)
"""

import os
from typing import Dict, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class TimeSeriesDataset:
    def __init__(self, config: dict):
        self.config = config
        ds_cfg = config.get("dataset", {})
        self.raw_path = ds_cfg.get("raw_path", "data/ETTh1.csv")
        self.date_col = ds_cfg.get("date_col", "date")
        self.base_features = ds_cfg.get("features", ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"])
        self.target = ds_cfg.get("target", "OT")
        self.seq_len = ds_cfg.get("seq_len", 24)
        self.pred_len = ds_cfg.get("pred_len", 6)
        self.train_ratio = ds_cfg.get("train_ratio", 0.70)
        self.val_ratio = ds_cfg.get("val_ratio", 0.15)
        self.scaler_path = config.get("preprocessing", {}).get("save_path", "artifacts/checkpoints/ts_scaler.joblib")

    def add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        dt = pd.to_datetime(df[self.date_col])
        df["hour_sin"] = np.sin(2 * np.pi * dt.dt.hour / 24.0)
        df["hour_cos"] = np.cos(2 * np.pi * dt.dt.hour / 24.0)
        df["dow_sin"] = np.sin(2 * np.pi * dt.dt.dayofweek / 7.0)
        df["dow_cos"] = np.cos(2 * np.pi * dt.dt.dayofweek / 7.0)
        df["month_sin"] = np.sin(2 * np.pi * (dt.dt.month - 1) / 12.0)
        df["month_cos"] = np.cos(2 * np.pi * (dt.dt.month - 1) / 12.0)
        return df

    def _create_windows(self, data: np.ndarray, target_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        X, y = [], []
        total_len = len(data)
        for i in range(total_len - self.seq_len - self.pred_len + 1):
            X.append(data[i : i + self.seq_len])
            y.append(data[i + self.seq_len : i + self.seq_len + self.pred_len, target_idx])
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    def load_and_prepare(self) -> Dict[str, object]:
        df = pd.read_csv(self.raw_path)
        df = self.add_time_features(df)

        time_cols = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"]
        feature_cols = self.base_features + [self.target] + time_cols
        target_idx = feature_cols.index(self.target)

        n = len(df)
        train_end = int(n * self.train_ratio)
        val_end = int(n * (self.train_ratio + self.val_ratio))

        train_df = df.iloc[:train_end]
        val_df = df.iloc[train_end:val_end]
        test_df = df.iloc[val_end:]

        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(train_df[feature_cols].values)
        val_scaled = scaler.transform(val_df[feature_cols].values)
        test_scaled = scaler.transform(test_df[feature_cols].values)

        os.makedirs(os.path.dirname(self.scaler_path), exist_ok=True)
        joblib.dump({"scaler": scaler, "feature_cols": feature_cols, "target_idx": target_idx}, self.scaler_path)

        X_train, y_train = self._create_windows(train_scaled, target_idx)
        X_val, y_val = self._create_windows(val_scaled, target_idx)
        X_test, y_test = self._create_windows(test_scaled, target_idx)

        return {
            "X_train": X_train,
            "y_train": y_train,
            "X_val": X_val,
            "y_val": y_val,
            "X_test": X_test,
            "y_test": y_test,
            "feature_cols": feature_cols,
            "target_idx": target_idx,
            "scaler": scaler,
        }
