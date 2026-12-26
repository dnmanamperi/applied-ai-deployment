"""Early stopping callback module to guard against validation performance regression."""

class EarlyStopper:
    def __init__(self, config: dict):
        self.config = config
        self.es_cfg = config.get("early_stopper", {})
        self.enabled = self.es_cfg.get("enabled", True)
        self.patience = self.es_cfg.get("patience", 3)
        self.min_delta = self.es_cfg.get("min_delta", 0.001)
        self.monitor = self.es_cfg.get("monitor_metric", "val_loss")

        self.best_score = None
        self.counter = 0
        self.early_stop = False

    def step(self, val_loss: float) -> bool:
        if not self.enabled:
            return False

        if self.best_score is None:
            self.best_score = val_loss
            return False

        if val_loss < self.best_score - self.min_delta:
            self.best_score = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
        return False
