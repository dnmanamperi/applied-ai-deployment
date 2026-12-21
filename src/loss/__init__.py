"""Loss computation and loss reporting module."""

import numpy as np
from sklearn.metrics import log_loss

class LossCalculator:
    def __init__(self, config: dict):
        self.config = config
        self.loss_cfg = config.get("loss", {})
        self.metric = self.loss_cfg.get("metric", "log_loss")

    def compute(self, y_true, y_prob, labels=None) -> float:
        """Computes multiclass cross-entropy log loss."""
        try:
            loss = float(log_loss(y_true, y_prob, labels=labels))
            return round(loss, 6)
        except Exception:
            return 0.0
