"""Evaluation entry point consuming YAML configs for ETTh1 Deep Learning models."""

import argparse
import os
import sys

# Ensure repository root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.configs import load_config
from src.tester import ModelTester


def main():
    parser = argparse.ArgumentParser(description="Evaluate deep learning models using YAML config")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config file")
    parser.add_argument("--version", type=str, default=None, help="Model version to test (defaults to config)")
    parser.add_argument("--enforce-gate", action="store_true", help="Exit with code 1 if evaluation gate fails")
    args = parser.parse_args()

    config = load_config(args.config)
    tester = ModelTester(config)
    tester.test(version=args.version, enforce_gate=args.enforce_gate)


if __name__ == "__main__":
    main()
