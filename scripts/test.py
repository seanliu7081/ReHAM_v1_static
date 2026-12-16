#!/usr/bin/env python3
"""Run the shared regression tests with the two simulator-specific interpreters."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reham.runtime.config import interpreter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesa", action="store_true", help="include three software-rendered MuJoCo smoke tests")
    parser.add_argument("--only", choices=("panda", "droid"))
    parser.add_argument("--gpu", metavar="INDEX_OR_UUID",
                        help="run CUDA regressions on one GPU (default is CPU only)")
    args = parser.parse_args()
    if args.gpu is not None and not re.fullmatch(r"[0-9]+|GPU-[0-9a-fA-F-]+", args.gpu):
        parser.error("--gpu expects one index or GPU UUID")
    groups = {"panda": ["core", "panda", "world", "trace"], "droid": ["droid", "core/test_general_evaluation.py"]}
    for robot, parts in groups.items():
        if args.only and args.only != robot:
            continue
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu or "", REHAM_MESA_SMOKE=str(int(args.mesa)),
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   PYTHONDONTWRITEBYTECODE="1", NUMBA_CACHE_DIR=str(ROOT / ".cache" / "numba"))
        env["PYTHONPATH"] = str(ROOT / "src")
        if args.gpu:
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            subprocess.run([str(interpreter(robot)), "-B", "-c",
                            "import torch; torch.zeros(1, device='cuda').sum().item()"],
                           env=env, cwd=ROOT, check=True)
        cmd = [str(interpreter(robot)), "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rs",
               "--tb=short", *[f"tests/{part}" for part in parts]]
        print(f"Running {robot} tests with {cmd[0]}", flush=True)
        subprocess.run(cmd, env=env, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
