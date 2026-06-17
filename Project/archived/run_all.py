"""Run the final project regeneration steps.

This script does not search for a new model. It refreshes the frozen final
candidate audit, notebooks, report, and one-slide deck from the included result
artifacts.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def _run(relative_path: str) -> None:
    print(f"Running {relative_path} ...", flush=True)
    subprocess.run([sys.executable, relative_path], cwd=ROOT, check=True)


def main() -> None:
    _run("scripts/run_robust_ensemble_final.py")
    _run("scripts/apply_ta_sliced_thresholds.py")
    _run("scripts/complete_notebooks.py")
    _run("src/report.py")
    _run("src/make_slide.py")

    comp = pd.read_csv(ROOT / "results" / "comparison_13_metrics.csv")
    improved = int(comp["improved"].fillna(False).sum())
    print(f"Done. Final TA-sliced improved count: {improved}/13")


if __name__ == "__main__":
    main()
