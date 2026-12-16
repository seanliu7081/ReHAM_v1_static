#!/usr/bin/env python3
"""Export static episode commands for offline preflight. This script cannot run them."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reham.runtime.config import profile

MODEL = "gpt-6.2-astra"
FAST_CANARY = ("t05", "t06", "t08", "t09")
C_CANARY = ("BananaInBowlTask", "PickOrangeObjectTask", "RubiksCubeBehindBowlTask")
# ReHAM_Robolab/runs/wrist_paired_v1/reg-C/launch.json, tasks in launch order.
REG_C = (
    "BagelsOnPlateTask", "BananaInBowlTask", "ElectronicsInBinTask",
    "FoodPacking1CansTask", "FoodPacking3BoxesTask", "FoodPackingByColorTask",
    "JugsOnShelfTask", "MustardAboveRaisinTask", "OneBottleOnShelfTask",
    "PickGlassesTask", "PickOrangeObjectTask", "PutMugsOnShelfTask",
    "PutTwoMugsOnShelfTask", "RedItemsInBinTask", "ReorientRedMugTask",
    "RubiksCubeBehindBowlTask", "Stack3RubiksCubeTask", "StackWhiteMugsTask",
    "TakeMugsOffOfShelfTask", "ToolOrganizationTask", "WhiteMugInCenterOfTableTask",
    "WhiteMugsInBinTask", "WoodSpatulaToBowlTask", "YellowAndWhiteObjectsInBinTask",
)
COUNTS = {
    "canary": dict(libero=4, robolab=3),
    "development": dict(libero=10, robolab=24),
    "frozen": dict(libero=100, robolab=120),
}


def source_hash(root):
    names = [p.relative_to(root).as_posix() for d in ("src", "scripts", "configs")
             for p in (root / d).rglob("*") if p.suffix in (".py", ".json")]
    digest = sha256()
    for name in sorted(["run.py", *names]):
        digest.update(name.encode() + b"\0" + sha256((root / name).read_bytes()).digest())
    return digest.hexdigest()


def cases(suite):
    """One candidate only. The canary is a subset of the development set."""
    tasks = json.loads((ROOT / "docs/ROBO_TASKS.json").read_bytes())["tasks"]
    inventory = sha256("\n".join(tasks).encode()).hexdigest()
    if inventory != "6df7d9cea34ddf9a9aa9e76bafc53e9e443016b9c057658af1fc9ce0edc2c326" or not set(REG_C) <= set(tasks):
        raise ValueError("unexpected RoboLab manifest")
    canary = suite == "canary"
    for episode in range(10 if suite == "frozen" else 1):
        for task in FAST_CANARY if canary else (f"t{i:02d}" for i in range(10)):
            yield "libero", task, {"episode": episode}
    for task in C_CANARY if canary else tasks if suite == "frozen" else REG_C:
        yield "robolab", task, {"num-runs": 1, "seed": 0, "instruction-type": "default"}


def worker_args(name, task, settings, gpu, out):
    """Keep all per-robot caps and solver budgets in the validated profile."""
    spec = profile(name)
    args = [str(ROOT / f".venv-{spec['robot']}/bin/python"), str(ROOT / "run.py"), name, "--task", task,
            "--model", MODEL, "--effort", "high", "--service-tier", "default"]
    for flag in ("max-calls", "max-wall", "trace-budget-ms"):
        args.extend(["--" + flag, str(spec["defaults"][flag])])
    for flag, value in settings.items():
        args.extend(["--" + flag, str(value)])
    if spec["step_owner"] == "host":
        args += ["--task-dirs", "benchmark", "--device", "cuda:0", f"--kit_args=--/renderer/activeGpu={gpu}",
                 "--video-mode", "none", "--output-folder-name", str(out)]
    else:
        args += ["--gpu", str(gpu), "--out", str(out)]
    return args


def revision(root):
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def plan(gpus, out_root, suite="canary", *, resume=False):
    if not gpus or min(gpus) < 0 or len(set(gpus)) != len(gpus):
        raise ValueError("expected distinct nonnegative GPU indices")
    out_root = out_root.resolve()
    env = dict(CUDA_DEVICE_ORDER="PCI_BUS_ID", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONPATH="src",
               REHAM_SAM3_CHECKPOINT=str(ROOT / "artifacts/models/sam3.1_multiplex.pt"))
    for robot in ("panda", "droid"):
        env[f"REHAM_{robot.upper()}_PYTHON"] = str(ROOT / f".venv-{robot}/bin/python")
    jobs = []
    for i, (name, task, settings) in enumerate(cases(suite)):
        gpu = gpus[i % len(gpus)]
        label = f"{name}/{task}_" + "_".join(f"{k}{v}" for k, v in settings.items())
        out = out_root / suite / label
        if not resume and (out.exists() or out.is_symlink() or out.with_suffix(".log").exists()):
            raise FileExistsError(f"existing result path {out}")
        args = worker_args(name, task, settings, gpu, out)
        jobs.append(dict(id=label, profile=name, task=task, settings=settings, gpu=gpu, out=str(out),
                         host=profile(name)["step_owner"] == "host", cwd=str(ROOT),
                         dry_run_argv=args[:2] + ["--dry-run"] + args[2:], live_argv=args))
    counts = Counter(job["profile"] for job in jobs)
    if counts != COUNTS[suite] or len({j["id"] for j in jobs}) != len(jobs):
        raise ValueError("unexpected benchmark inventory")
    return dict(dry_run=True, executed=0, live_calls=0, suite=suite, gpus=gpus, env=env,
                out_root=str(out_root), commit=revision(ROOT), source_sha256=source_hash(ROOT),
                benchmark_commit=revision(ROOT / "third_party/Libero10-Collision"),
                model=MODEL, effort="high", service_tier="default",
                budgets={key: profile(key)["defaults"] for key in counts},
                counts=counts, planned_runs=len(jobs), jobs=jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dry-run", action="store_true", help="the only mode, also the default")
    parser.add_argument("--gpu", type=int, required=True, help="physical GPU index in PCI order")
    parser.add_argument("--also-gpu", type=int, action="append", default=[], help="additional lanes round-robin")
    parser.add_argument("--suite", choices=COUNTS, default="canary")
    parser.add_argument("--out-root", type=Path, default=ROOT / "runs/static_v1/online")
    parser.add_argument("--output", type=Path, help="create one new JSON file instead of printing to stdout")
    args = parser.parse_args()
    try:
        data = plan([args.gpu, *args.also_gpu], args.out_root, args.suite)
        if args.output:
            with args.output.open("x") as stream:
                print(json.dumps(data, indent=2), file=stream)
        else:
            print(json.dumps(data, indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
