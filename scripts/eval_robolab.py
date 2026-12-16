#!/usr/bin/env python3
"""Run the official RoboLab evaluation with the ReHAM policy."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party" / "RoboLab")]

from reham.benchmarks.robolab.runner import main


if __name__ == "__main__":
    main()
