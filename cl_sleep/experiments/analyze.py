"""
Post-hoc analysis of experiment results.

Reads the JSON file(s) saved by the runner and prints the continual
learning metrics, per seed and aggregated (mean ± population std).

Usage
-----
One file (FAA, BWT, Forgetting, Acquisition):
    python experiments/analyze.py results/only_wake.json

Two files — a clean baseline and a corrupted run — adds Interference
loss (FAA_clean - FAA_corrupted) paired per seed:
    python experiments/analyze.py results/only_wake.json results/only_wake_i20.json
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

# Make `src` importable regardless of where this script is launched from.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metrics.cl_metrics import (
    acquisition,
    forgetting,
    interference_loss,
)


def _r_matrix(r_list: List[List]) -> np.ndarray:
    """Turn the JSON R (nested list with None for NaN) into a float array."""
    return np.array(
        [[np.nan if v is None else v for v in row] for row in r_list],
        dtype=float,
    )


def _summarize(values: List[float]) -> str:
    """Format a list of per-seed values as 'mean ± std  (n=N)'."""
    arr = np.asarray(values, dtype=float)
    return f"{arr.mean():7.2f} ± {arr.std(ddof=0):5.2f}  (n={len(arr)})"


def load_metrics(json_path: Path) -> Tuple[str, List[int],
                                           List[float], List[float],
                                           List[float], List[float]]:
    """Return (experiment_name, seeds, FAA, BWT, Forgetting, Acquisition)."""
    with open(json_path) as f:
        data = json.load(f)

    name  = data.get("config", {}).get("experiment", {}).get("name", json_path.stem)
    runs  = data["runs"]
    seeds = [r["seed"] for r in runs]
    rs    = [_r_matrix(r["R"]) for r in runs]

    faas    = [r["FAA"] for r in runs]
    bwts    = [r["BWT"] for r in runs]
    forgets = [forgetting(r)  for r in rs]
    acqs    = [acquisition(r) for r in rs]

    return name, seeds, faas, bwts, forgets, acqs


def analyze_one(json_path: Path) -> None:
    """Pretty-print FAA, BWT, Forgetting and Acquisition for one JSON."""
    name, seeds, faas, bwts, forgets, acqs = load_metrics(json_path)

    print(f"\n=== {name}   ({json_path}) ===")
    print(f"\n{'seed':>5}  {'FAA':>7}  {'BWT':>7}  {'Forget':>7}  {'Acquis':>7}")
    for s, fa, bw, fg, ac in zip(seeds, faas, bwts, forgets, acqs):
        print(f"{s:>5}  {fa:>7.2f}  {bw:>7.2f}  {fg:>7.2f}  {ac:>7.2f}")

    print()
    print(f"  {'FAA':<13} {_summarize(faas)}")
    print(f"  {'BWT':<13} {_summarize(bwts)}")
    print(f"  {'Forgetting':<13} {_summarize(forgets)}")
    print(f"  {'Acquisition':<13} {_summarize(acqs)}")


def compare_many(clean_path: Path, corrupted_paths: List[Path]) -> None:
    """Analyze every file, then print Interference loss of each
    corrupted file against the single clean baseline."""
    analyze_one(clean_path)
    for p in corrupted_paths:
        analyze_one(p)

    _, seeds_c, faa_clean, *_ = load_metrics(clean_path)

    for p in corrupted_paths:
        _, seeds_cc, faa_corrupted, *_ = load_metrics(p)
        if seeds_c != seeds_cc:
            print(f"\n[warning] seed lists differ between "
                  f"{clean_path.stem} and {p.stem}; pairing by position.")

        losses = [interference_loss(c, cc)
                  for c, cc in zip(faa_clean, faa_corrupted)]

        print(f"\n--- Interference loss: {clean_path.stem} vs {p.stem} ---")
        print(f"\n{'seed':>5}  {'InterfLoss':>10}")
        for s, l in zip(seeds_c, losses):
            print(f"{s:>5}  {l:>+10.2f}")
        print()
        print(f"  {'Interference loss':<17} {_summarize(losses)}")


def main() -> None:
    p = argparse.ArgumentParser(description="Post-hoc metrics from result JSON(s).")
    p.add_argument("files", type=Path, nargs="+",
                   help="One or more JSON paths. With a single file, "
                        "shows FAA/BWT/Forgetting/Acquisition. With two "
                        "or more, the FIRST file is treated as the clean "
                        "baseline and each of the remaining files is "
                        "compared against it for Interference loss.")
    args = p.parse_args()

    if len(args.files) == 1:
        analyze_one(args.files[0])
    else:
        compare_many(args.files[0], args.files[1:])


if __name__ == "__main__":
    main()