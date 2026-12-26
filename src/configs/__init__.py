"""Utility module to safely load and merge hierarchical YAML configurations."""

from pathlib import Path
import yaml

def load_config(config_path: str = "configs/config.yaml") -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    # Handle base config inheritance if specified
    if "_base_" in cfg:
        base_path = path.parent / cfg["_base_"]
        base_cfg = load_config(str(base_path))
        # Deep merge
        def deep_merge(base, override):
            for k, v in override.items():
                if isinstance(v, dict) and k in base and isinstance(base[k], dict):
                    deep_merge(base[k], v)
                else:
                    base[k] = v
            return base
        cfg = deep_merge(base_cfg, cfg)
        del cfg["_base_"]

    return cfg
