"""
Convenience launcher for the Only Wake condition.

Equivalent to:
python main.py --config configs/only_wake.yaml

"""
import sys
from pathlib import Path

# Make the project root importable regardless of where this is launched from.

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from main import load_config
from src.runner import run_experiment


if __name__ == "__main__":

    cfg = load_config(ROOT / "configs" / "only_wake.yaml")
    run_experiment(cfg)
