"""
Entry point.

Reads a YAML config, merges it on top of configs/default.yaml, and hands
the result to the runner. 

Example:
python main.py --config configs/only_wake.yaml

"""

import yaml
import argparse

from pathlib import Path
from src.runner import run_experiment

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "default.yaml"


def _deep_merge(base: dict, override: dict) -> dict:

    """
    Recursively merge `override` into `base`.
    Lists are REPLACED, not concatenated (so a condition can set
    `regularizers: []` to clear them).
    """

    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str) -> dict:

    """Load `configs/default.yaml` and overlay the condition-specific file."""

    with open(DEFAULT_CONFIG) as f:
        cfg = yaml.safe_load(f)
    with open(path) as f:
        override = yaml.safe_load(f) or {}
    return _deep_merge(cfg, override)


def main():

    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="path to a YAML config file")
    args = p.parse_args()

    cfg = load_config(args.config)
    run_experiment(cfg)


if __name__ == "__main__":
    main()
