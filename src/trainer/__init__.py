"""Model trainer module driven by YAML configuration and modular components:
Dataset -> Feature Engineering -> Preprocessing -> Model Fitting -> Early Stopping -> Checkpoint
"""

import json
import os
from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestClassifier

from src.dataset import TelemetryDataset
from src.dataset.eda import EDAService
from src.feature_engineering import FeatureEngineer
from src.preprocessing import TelemetryPreprocessor
from src.loss import LossCalculator
from src.early_stopper import EarlyStopper
from src.checkpoints import CheckpointManager

class ModelTrainer:
    def __init__(self, config: dict):
        self.config = config
        self.trainer_cfg = config.get("trainer", {})
        self.version = config.get("project", {}).get("version", "1.0.0")
        self.training_results_dir = config.get("results", {}).get("training_dir", "results/training")
        os.makedirs(self.training_results_dir, exist_ok=True)

        self.dataset_handler = TelemetryDataset(config)
        self.eda_service = EDAService(config)
        self.feature_engineer = FeatureEngineer(config)
        self.preprocessor = TelemetryPreprocessor(config)
        self.loss_calc = LossCalculator(config)
        self.early_stopper = EarlyStopper(config)
        self.checkpoint_mgr = CheckpointManager(config)

    def train(self):
        fail_mode = self.trainer_cfg.get("fail_mode", False)

        # 0. Exploratory Data Analysis & Correlation Analysis
        self.eda_service.analyze()

        # 1. Dataset: Load and stratified split
        X_train_raw, X_val_raw, y_train, y_val = self.dataset_handler.load_and_split()

        # 2. Feature Engineering: Compute IEEE electrical ratios and indices
        X_train_feat = self.feature_engineer.transform(X_train_raw, is_training=True)
        X_val_feat = self.feature_engineer.transform(X_val_raw, is_training=False)

        # 3. Preprocessing: Fit scaler on engineered training features and transform validation
        X_train_scaled = self.preprocessor.fit_transform(X_train_feat)
        X_val_scaled = self.preprocessor.transform(X_val_feat)

        # 4. Model Construction
        if fail_mode:
            clf = RandomForestClassifier(
                n_estimators=self.trainer_cfg.get("fail_n_estimators", 1),
                max_depth=self.trainer_cfg.get("fail_max_depth", 1),
                random_state=self.config.get("project", {}).get("seed", 42),
            )
        else:
            clf = RandomForestClassifier(
                n_estimators=self.trainer_cfg.get("n_estimators", 120),
                max_depth=self.trainer_cfg.get("max_depth", 14),
                min_samples_split=self.trainer_cfg.get("min_samples_split", 3),
                class_weight=self.trainer_cfg.get("class_weight", "balanced"),
                random_state=self.config.get("project", {}).get("seed", 42),
            )

        # Fit model
        clf.fit(X_train_scaled, y_train)

        # 5. Loss computation
        val_probs = clf.predict_proba(X_val_scaled)
        val_loss = self.loss_calc.compute(y_val, val_probs, labels=clf.classes_)

        # 6. Early stopper check
        stopped_early = self.early_stopper.step(val_loss)

        # 7. Save raw validation split & Checkpoint
        val_cache_path = os.path.join(self.checkpoint_mgr.directory, "validation_split.joblib")
        joblib.dump((X_val_raw, y_val), val_cache_path)

        metadata = {
            "version": self.version,
            "fail_mode": fail_mode,
            "val_loss": val_loss,
            "stopped_early": stopped_early,
            "features": list(X_train_feat.columns),
            "classes": list(clf.classes_)
        }
        ckpt_path = self.checkpoint_mgr.save_checkpoint(clf, self.version, metadata)

        # Save training summary in results/training
        train_summary = {
            "version": self.version,
            "fail_mode": fail_mode,
            "train_samples": len(X_train_raw),
            "val_samples": len(X_val_raw),
            "num_features": len(X_train_feat.columns),
            "val_loss": val_loss,
            "checkpoint_path": ckpt_path,
        }
        summary_path = os.path.join(self.training_results_dir, f"training_summary_v{self.version}.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(train_summary, f, indent=2)

        print(f"[TRAINER] Model v{self.version} training complete -> {ckpt_path}")
        print(f"[TRAINER] Input Features: {len(X_train_feat.columns)} (Original: {len(X_train_raw.columns)}, Engineered: {len(X_train_feat.columns) - len(X_train_raw.columns)})")
        print(f"[TRAINER] Validation Loss: {val_loss}")
        return ckpt_path, val_loss
