"""Model checkpoint persistence and artifact management module."""

import json
import os
from pathlib import Path
import joblib

class CheckpointManager:
    def __init__(self, config: dict):
        self.config = config
        self.ckpt_cfg = config.get("checkpoints", {})
        self.directory = self.ckpt_cfg.get("directory", "artifacts/checkpoints")
        self.prefix = self.ckpt_cfg.get("checkpoint_prefix", "transformer_fault_v")
        os.makedirs(self.directory, exist_ok=True)

    def save_checkpoint(self, model, version: str, metadata: dict = None) -> str:
        artifact_path = os.path.join(self.directory, f"{self.prefix}{version}.joblib")
        meta_path = os.path.join(self.directory, f"{self.prefix}{version}_meta.json")

        payload = {
            "model": model,
            "version": version,
            "metadata": metadata or {}
        }
        joblib.dump(payload, artifact_path)

        if metadata:
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2)

        return artifact_path

    def load_checkpoint(self, version: str):
        artifact_path = os.path.join(self.directory, f"{self.prefix}{version}.joblib")
        if not os.path.exists(artifact_path):
            raise FileNotFoundError(f"Checkpoint not found at: {artifact_path}")
        return joblib.load(artifact_path)
