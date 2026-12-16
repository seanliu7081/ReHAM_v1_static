#!/usr/bin/env python3
"""Replay the two local transfers and the first recorded action batch for nine static episodes."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import subprocess
from time import monotonic

from evaluation_plan import ROOT, worker_args, source_hash, revision, C_CANARY
from validate_one_system import schedule, check_run
from reham.offline.convert import convert_p22, convert_three_view
from reham.offline.evidence import require


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


FAST = ROOT.parent / "agentic_trace_fast/runs/v3_p22_gpu_libero10_full_20261206T153211Z/test"
C120 = ROOT.parent / "ReHAM_Robolab/runs/robolab120_C_698630da_seed0/slots"


def prefixes():
    for task in (*C_CANARY, "ElectronicsInBinTask"):
        yield task, "robolab", C120 / task / task / "reham_ep0/model", convert_three_view
    for task in ("t03", "t04", "t05", "t06", "t09"):
        yield task, "libero", FAST / task / "ep000/model", convert_p22


def prepare(dest, gpus, only=None):
    jobs = []
    selected = set(only or ())

    def add(label, gpu, argv, out, source):
        require(argv.count("--replay-responses") == 1, "offline only")
        wire = Path(argv[argv.index("--replay-responses")+1])
        jobs.append(dict(label=label, gpu=gpu, out=str(out), argv=argv, wire=str(wire),
                         sha256=digest(wire), responses=source))

    for name in ("robolab", "libero"):
        if selected and f"manipulation/{name}" not in selected:
            continue
        gpu = gpus[len(jobs) % len(gpus)]
        item, = schedule(dest, gpu, [("manipulation", name)])["jobs"]
        add(item["label"], gpu, item["argv"], item["out"], {})
    for task, name, model, convert in prefixes():
        if selected and task not in selected:
            continue
        gpu = gpus[len(jobs) % len(gpus)]
        out = dest / "cases" / task
        out.parent.mkdir(exist_ok=True, parents=True)
        wire = out.with_suffix(".json")
        replies, source = [], {}
        for path in sorted(model.glob("*.response.json")):
            source[str(path)] = digest(path)
            reply = convert(json.loads(path.read_bytes())["output"])
            replies.append(reply)
            if reply["s"] == "exec":
                break
            require(reply["s"] == "meas", f"unexpected status in {path}")
        else:
            raise ValueError(f"no recorded actions in {model}")
        replies.append(dict(s="block", why="The recorded action batch has ended. Stop without adding any action.",
                            meas=[], ops=[], boxes=None))
        save(wire, replies)
        cmd = worker_args(name, task, {}, gpu, out)
        add(task, gpu, cmd + ["--replay-responses", str(wire)], out, source)
    require(not selected or selected == {job["label"] for job in jobs}, "unknown replay label")
    return jobs


def lane(jobs, gpu):
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    for key in ("PYTHONPATH", "OPENAI_API_KEY", "REHAM_AUTH_STORE", "REHAM_PANDA_PYTHON", "REHAM_DROID_PYTHON"):
        env.pop(key, None)
    passed = True
    for item in jobs:
        if item["gpu"] != gpu:
            continue
        out = Path(item["out"])
        out.parent.mkdir(exist_ok=True, parents=True)
        require(not out.exists() and digest(Path(item["wire"])) == item["sha256"], "stale run or fixture")
        start = monotonic()
        with out.with_suffix(".log").open("xb") as log:
            print("start", gpu, item["label"], flush=True)
            rc = subprocess.run(item["argv"], env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        record = dict(rc=rc, seconds=monotonic()-start, gpu=gpu, sha256=item["sha256"])
        if item["label"].startswith("manipulation/"):
            try:
                record["audit"] = check_run(out, *item["label"].split("/"))
            except (KeyError, ValueError, OSError, TypeError) as err:
                record["audit_error"] = str(err)
        passed &= rc == 0 and "audit_error" not in record
        save(out.with_suffix(".receipt.json"), record)
        print("end", gpu, item["label"], rc, round(record["seconds"]), record.get("audit_error", ""), flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--only", nargs="+", help="subset of task IDs or manipulation/libero, manipulation/robolab")
    parser.add_argument("--gpus", nargs="+", type=int, required=True, help="free physical GPUs in PCI order")
    parser.add_argument("--prepare-only", action="store_true", help="write converted replies and manifest only")
    args = parser.parse_args()
    require(len(set(args.gpus)) == len(args.gpus) and min(args.gpus) >= 0, "invalid GPUs")
    dest = args.dest.resolve()
    dest.mkdir(parents=True)
    jobs = prepare(dest, args.gpus, args.only)
    save(dest / "manifest.json", dict(commit=revision(ROOT), source_sha256=source_hash(ROOT),
                                      benchmark_commit=revision(ROOT / "third_party/Libero10-Collision"), jobs=jobs))
    if args.prepare_only:
        return
    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        results = list(pool.map(lambda gpu: lane(jobs, gpu), args.gpus))
        if not all(results):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
