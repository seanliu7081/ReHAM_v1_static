#!/usr/bin/env python3
"""Verify an evaluation_plan.py manifest offline. A live launch needs --live and its offline audit."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from evaluation_plan import ROOT, plan, source_hash, revision

sys.path.insert(0, str(ROOT / "src"))
from reham.agent.policy import fingerprint, source_digest
from reham.offline.evidence import runner_build
from reham.perception.assets import detector_input
from reham.runtime.config import profile, RUNNERS


def read_plan(path):
    data = json.loads(path.read_bytes())
    expected = plan(data["gpus"], Path(data["out_root"]), data["suite"], resume=True)
    if expected != data:
        raise ValueError("source, environment, inventory or launch commands changed since plan export")
    return data


def preview(job, env):
    """Check the exact worker expansion, including the local interpreter and episode caps."""
    cwd = Path(job["cwd"])
    launch = json.loads(subprocess.check_output(job["dry_run_argv"], cwd=cwd, env=env))
    argv, name = launch["argv"], job["profile"]
    spec = profile(name)
    runner, robot, owner = RUNNERS[spec["simulator"]]
    prefix = [env[f"REHAM_{robot.upper()}_PYTHON"], str(cwd / "scripts" / runner)]
    if spec["defaults"].get("headless"):
        prefix.append("--headless")
    if (launch["profile"] != name or launch["config"] != spec
            or argv != prefix + job["live_argv"][3:] or argv.count(job["out"]) != 1):
        raise ValueError(f'{job["id"]}: unexpected command expansion')
    if owner == "policy":
        from reham.benchmarks.mujoco.runner import parse_args
        parse_args(argv[2:])
    return dict(id=job["id"], gpu=job["gpu"], **launch)


def runtime(data):
    """Verify dependencies and both native interpreters offline, with no simulator startup."""
    dependencies = {name: str((ROOT / "third_party" / name).resolve(strict=True))
                    for name in ("LIBERO", "Libero10-Collision", "RoboLab", "sam3")}
    # Frozen link names alone cannot detect changes inside a shared checkout.
    libero = Path(dependencies["Libero10-Collision"])
    task_digest = sha256()
    for path in sorted((libero / "tasks").rglob("*")):
        if path.is_file():
            task_digest.update(str(path.relative_to(libero)).encode() + b"\0" + sha256(path.read_bytes()).digest())
    external = dict(libero10_tasks=task_digest.hexdigest(), collision=source_digest(libero / "libero10_collision"),
                    libero=source_digest(Path(dependencies["LIBERO"]) / "libero"),
                    robolab=source_digest(Path(dependencies["RoboLab"]) / "robolab"))
    checkpoint = Path(data["env"]["REHAM_SAM3_CHECKPOINT"])
    with detector_input(checkpoint, Path(dependencies["sam3"]) / "sam3") as (_, assets):
        detector = assets
    env = dict(os.environ, **data["env"], CUDA_VISIBLE_DEVICES="")
    checks = {}
    base = ROOT / "src/reham"
    for name in data["counts"]:
        spec = profile(name)
        robot = spec["robot"]
        python = env[f"REHAM_{robot.upper()}_PYTHON"]
        result = subprocess.check_output([python, str(ROOT / "run.py"), name, "--check"], env=env, cwd=ROOT)
        check = json.loads(result)
        if check["missing"] or check["config"] != spec or check["python"] != python:
            raise ValueError(f"{name}: interpreter, runtime or profile mismatch")
        adapter = "robolab" if spec["step_owner"] == "host" else "mujoco"
        checks[name] = dict(check, driver_sha256=source_digest(base / "robots" / robot),
                            adapter_sha256=source_digest(base / "benchmarks" / adapter))
    for key in ("core_sha256", "protocol_sha256"):
        if len({check["policy"][key] for check in checks.values()}) != 1:
            raise ValueError(f"profiles do not share {key}")
    return dict(checks=checks, detector=detector, dependencies=dependencies,
                panda_build=runner_build(ROOT), external_sha256=external,
                geometry_sha256=_file_digest(ROOT / "assets/droid_robot_geometry.npz"))


def verify(data):
    def resolve(job):
        return preview(job, dict(os.environ, **data["env"], CUDA_VISIBLE_DEVICES=str(job["gpu"])))

    checks = runtime(data)
    with ThreadPoolExecutor(max_workers=8) as pool:
        previews = list(pool.map(resolve, data["jobs"]))
    return dict(manifest_sha256=fingerprint(data), runtime=checks, previews=previews,
                dry_runs=len(previews), live_calls=0, launched_episodes=0)


def _artifacts(job, out):
    host = job["host"]
    folder = out / job["task"] / "reham_ep0" if host else out
    evidence = (folder.parent / "run_0.hdf5" if host else
                out / "collision.json")
    return dict(result=out / ("episode_results.jsonl" if host else "summary.json"),
                events=folder / "events.jsonl", log=out.with_suffix(".log"), evidence=evidence)


def _file_digest(path):
    if not path.exists():
        return None
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _witness(job, audit, wall_s):
    identity = dict(manifest=audit["manifest_sha256"], id=job["id"])
    paths = _artifacts(job, Path(job["out"]))
    # Include filenames so a removed, added or renamed request cannot be
    # paired with a different response or a different archived observation.
    model = paths["events"].parent / "model"
    records = {path.name: _file_digest(path)
               for pattern in ("*.request.json", "*.response.json", "*_img*.png") for path in model.glob(pattern)}
    files = ["steps.jsonl"]
    if not job["host"]:
        files.extend(("args.json", "step_audit.jsonl"))
    physical = {name: _file_digest(model.parent / name) for name in files}
    return dict(identity=identity, wall_s=wall_s, transport_sha256=fingerprint(records),
                physical_sha256=fingerprint(dict(files=physical, wall_s=wall_s)),
                **{key + "_sha256": _file_digest(path) for key, path in paths.items()})


def receipt(job, audit):
    """The launcher and offline reports verify the same immutable terminal evidence."""
    out = Path(job["out"])
    paths = [out.with_suffix(ext) for ext in (".complete.json", ".failed.json")]
    saved = [p for p in paths if p.exists() or p.is_symlink()]
    if not saved:
        return None
    if len(saved) != 1 or saved[0].is_symlink():
        raise ValueError(f"{out}: conflicting or linked receipt")
    row = json.loads(saved[0].read_bytes())
    if not isinstance(row, dict) or type(row.get("wall_s")) not in (float, int) or not 0 <= row["wall_s"] < math.inf:
        raise ValueError(f"{out}: invalid receipt or elapsed time")
    expected = _witness(job, audit, row["wall_s"])
    if (("failure" in row) != (saved[0] == paths[1])
            or any(key not in row or row[key] != value for key, value in expected.items())):
        raise ValueError(f"{out}: receipt or evidence changed")
    if "failure" not in row:
        issue = _system_issue(_artifacts(job, out)["result"], job["host"])
        if row.get("system_issue") != issue:
            raise ValueError(f"{out}: inconsistent completion receipt")
    return row


def _system_issue(path, host):
    """An official row survives a transport error, but it must not trigger more paid requests."""
    if host:
        row, = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
        status, model = row["reham_exit_reason"], row["astra"]
    else:
        row = json.loads(path.read_bytes())
        status, model = row["status"], row["model"]
    if not isinstance(row["success"], bool) or not isinstance(status, str):
        raise ValueError("missing worker outcome")
    if status in ("model_error", "infrastructure_error", "crash"):
        return status
    if model["ok"] != model["calls"]:
        return "transport_error"


def _run_once(job, audit, env):
    out = Path(job["out"])
    paths = _artifacts(job, out)
    host = job["host"]
    started = monotonic()
    # Exclusive create also prevents two concurrent lane processes from issuing the same job.
    with paths["log"].open("xb") as log:
        try:
            subprocess.run(job["live_argv"], env=env, cwd=job["cwd"], stdout=log, stderr=subprocess.STDOUT,
                           check=True)
            issue = _system_issue(paths["result"], host)
        except (subprocess.CalledProcessError, OSError, KeyboardInterrupt, ValueError, TypeError, KeyError) as exc:
            error = exc
        else:
            error = None
    row = _witness(job, audit, monotonic() - started)
    if error is not None:
        row.update(failure="worker_failed", error_type=type(error).__name__,
                   error=str(error), returncode=getattr(error, "returncode", None))
    elif issue:
        row["system_issue"] = issue
    with out.with_suffix(".failed.json" if error is not None else ".complete.json").open("x") as stream:
        json.dump(row, stream, indent=2)
    if error is not None:
        raise error
    if "system_issue" in row:
        raise RuntimeError(f"{out}: {issue}, lane suspended with result preserved")
    return row


def launch(data, audit, gpu):
    """Run one GPU lane serially. Never retry a failed episode or replace its artifacts."""
    if audit["manifest_sha256"] != fingerprint(data) or audit["dry_runs"] != data["planned_runs"]:
        raise ValueError("missing or stale preflight audit")
    if runtime(data) != audit["runtime"]:
        raise ValueError("runtime changed since validation")
    if len(data["gpus"]) == 1 and gpu is None:
        gpu = data["gpus"][0]
    if gpu not in data["gpus"]:
        raise ValueError("select a planned --lane GPU")
    env = dict(os.environ, **data["env"], CUDA_VISIBLE_DEVICES=str(gpu))
    for i, job in enumerate(data["jobs"]):
        if job["gpu"] != gpu:
            continue
        if preview(job, env) != audit["previews"][i]:
            raise ValueError(f'{job["id"]}: worker arguments changed')
        out = Path(job["out"])
        saved = receipt(job, audit)
        if saved is None:
            if out.exists() or out.is_symlink():
                raise FileExistsError(f"unfinished or foreign output at {out}")
            if source_hash(ROOT) != data["source_sha256"] or revision(ROOT) != data["commit"]:
                raise ValueError("source changed during evaluation")
            out.parent.mkdir(parents=True, exist_ok=True)
            print(f'{job["id"]} on GPU {gpu}', flush=True)
            saved = _run_once(job, audit, env)
        if issue := saved.get("failure") or saved.get("system_issue"):
            raise RuntimeError(f"{out}: {issue}, no retry")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--audit", type=Path, required=True,
                        help="new offline audit path, or a matching completed audit with --live")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="start real episodes and billable requests")
    mode.add_argument("--dry-run", action="store_true", help="verify the offline preflight (default)")
    parser.add_argument("--lane", type=int, help="one planned GPU index, required for multi-GPU live jobs")
    args = parser.parse_args()
    data = read_plan(args.manifest)
    if args.live:
        if not os.environ.get("OPENAI_API_KEY"):
            from reham.agent.chatgpt_auth import SubscriptionCredentials
            if not SubscriptionCredentials().status()["connected"]:
                parser.error("no local ReHAM subscription or OPENAI_API_KEY")
        launch(data, json.loads(args.audit.read_bytes()), args.lane)
        return 0
    result = verify(data)
    with args.audit.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(f'{data["suite"]}: {result["dry_runs"]} parameter checks, 0 launched episodes, 0 live calls')


if __name__ == "__main__":
    sys.exit(main())
