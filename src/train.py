"""Train entry point consuming YAML configs."""

import argparse
import os
import sys

# Ensure repository root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.configs import load_config
from src.trainer import ModelTrainer

def main():
    parser = argparse.ArgumentParser(description="Train model using YAML config")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config file")
    parser.add_argument("--fail-mode", action="store_true", help="Override config to run in fail-mode for testing gate")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.fail_mode:
        config["trainer"]["fail_mode"] = True
        config["project"]["version"] = "0.9.0-degraded"

    trainer = ModelTrainer(config)
    ckpt_path, val_loss = trainer.train()

if __name__ == "__main__":
    main()
