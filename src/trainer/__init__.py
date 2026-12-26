"""PyTorch Deep Learning Trainer module for ETTh1 forecasting & anomaly detection."""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.dataset.eda import EDAService
from src.dataset.time_series import TimeSeriesDataset
from src.early_stopper import EarlyStopper
from src.checkpoints import CheckpointManager
from src.models import build_model


class ModelTrainer:
    def __init__(self, config: dict):
        self.config = config
        self.trainer_cfg = config.get("trainer", {})
        self.version = config.get("project", {}).get("version", "2.0.0")
        self.training_results_dir = config.get("results", {}).get("training_dir", "results/training")
        os.makedirs(self.training_results_dir, exist_ok=True)

        self.eda_service = EDAService(config)
        self.early_stopper = EarlyStopper(config)
        self.checkpoint_mgr = CheckpointManager(config)

    def train(self):
        seed = self.config.get("project", {}).get("seed", 42)
        torch.manual_seed(seed)
        np.random.seed(seed)

        # 0. Run EDA
        self.eda_service.analyze()

        # 1. Load Time-Series Data
        ts_data = TimeSeriesDataset(self.config).load_and_prepare()
        X_train, y_train = ts_data["X_train"], ts_data["y_train"]
        X_val, y_val = ts_data["X_val"], ts_data["y_val"]

        model_type = self.trainer_cfg.get("model_type", "transformer").lower()
        epochs = self.trainer_cfg.get("epochs", 30)
        batch_size = self.trainer_cfg.get("batch_size", 64)
        lr = self.trainer_cfg.get("learning_rate", 0.001)
        weight_decay = self.trainer_cfg.get("weight_decay", 1e-4)

        is_autoencoder = model_type == "autoencoder"
        y_tr_target = X_train if is_autoencoder else y_train
        y_val_target = X_val if is_autoencoder else y_val

        train_loader = DataLoader(
            TensorDataset(torch.tensor(X_train), torch.tensor(y_tr_target)),
            batch_size=batch_size,
            shuffle=True,
        )
        val_loader = DataLoader(
            TensorDataset(torch.tensor(X_val), torch.tensor(y_val_target)),
            batch_size=batch_size,
            shuffle=False,
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build_model(model_type, X_train.shape[2], y_train.shape[1], self.trainer_cfg).to(device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        best_val_loss = float("inf")
        ckpt_dir = self.checkpoint_mgr.directory
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(ckpt_dir, f"{model_type}_v{self.version}.pt")

        history = {"train_loss": [], "val_loss": []}
        self.early_stopper.best_loss = float("inf")
        self.early_stopper.counter = 0

        for epoch in range(1, epochs + 1):
            model.train()
            tr_losses = []
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                preds = model(xb)
                loss = criterion(preds, yb)
                loss.backward()
                optimizer.step()
                tr_losses.append(loss.item())

            model.eval()
            val_losses = []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    val_losses.append(criterion(model(xb), yb).item())

            scheduler.step()
            tr_loss = float(np.mean(tr_losses))
            val_loss = float(np.mean(val_losses))
            history["train_loss"].append(tr_loss)
            history["val_loss"].append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "model_type": model_type,
                        "input_dim": X_train.shape[2],
                        "pred_len": y_train.shape[1],
                        "trainer_cfg": self.trainer_cfg,
                        "val_loss": best_val_loss,
                        "version": self.version,
                    },
                    ckpt_path,
                )

            if self.early_stopper.step(val_loss):
                print(f"[TRAINER] Early stopping triggered at epoch {epoch}")
                break

        hist_path = os.path.join(self.training_results_dir, f"training_history_{model_type}_v{self.version}.json")
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        plt.figure(figsize=(8, 4.5))
        plt.plot(history["train_loss"], label="Train MSE", color="#2b5c8f")
        plt.plot(history["val_loss"], label="Validation MSE", color="#d95f02")
        plt.title(f"{model_type.upper()} Training & Validation Loss (v{self.version})", fontsize=12, fontweight="bold")
        plt.xlabel("Epoch")
        plt.ylabel("MSE Loss")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(os.path.join(self.training_results_dir, f"loss_curve_{model_type}_v{self.version}.png"), dpi=200)
        plt.close()

        print(f"[TRAINER] {model_type.upper()} training complete -> {ckpt_path} (Best Val MSE: {best_val_loss:.4f})")
        return ckpt_path, best_val_loss
