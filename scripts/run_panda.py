#!/usr/bin/env python3
"""Run one ReHAM Panda episode in MuJoCo."""
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from reham.benchmarks.mujoco.runner import main
    main()
