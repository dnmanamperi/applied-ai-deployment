"""Train entry point for PyTorch Deep Learning models on ETTh1."""

import argparse
import os
import sys

# Ensure repository root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.configs import load_config
from src.trainer import ModelTrainer


def main():
    parser = argparse.ArgumentParser(description="Train deep learning model using YAML config")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config file")
    parser.add_argument("--version", type=str, default=None, help="Version tag for checkpoint and history")
    parser.add_argument("--model-type", type=str, default=None, help="Override model type: lstm, transformer, or autoencoder")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.version:
        config["project"]["version"] = args.version
    if args.model_type:
        config["trainer"]["model_type"] = args.model_type

    trainer = ModelTrainer(config)
    ckpt_path, val_loss = trainer.train()


if __name__ == "__main__":
    main()
