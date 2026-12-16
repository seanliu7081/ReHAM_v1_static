#!/usr/bin/env python3
"""Schedule or audit four frozen-response runs separately from official benchmark scores."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from evaluation_plan import worker_args
from reham.agent.policy import Policy, source_digest
from reham.offline.evidence import (
    check_contracts, check_gate_timing, check_model_windows,
    check_physical_steps, check_recorded_replies,
    check_session, check_simulator, require, rows, single,
)
from reham.offline.terminal import terminal_window
from reham.perception.assets import DEFAULT_CKPT, SAM_PACKAGE, detector_input
from reham.runtime.config import profile


class Run(NamedTuple):
    task: str
    fixture: str  # Relative to this checkout's tests/fixtures.
    episode: int = 0  # LIBERO episode or RoboLab run index.


MATRIX = {
    "wait": {
        "libero": Run("t00", "one_system/wait.jsonl"),
        "robolab": Run("JugsOnShelfTask", "one_system/wait.jsonl"),
    },
    "manipulation": {
        "libero": Run("t01", "manipulation/libero_cheese.jsonl", episode=1),
        "robolab": Run("BlockStackingOrderAgnosticTask", "manipulation/robolab.jsonl"),
    },
}

def check_receipts(steps, active, terminal, summary, *, host_tail=0, host_summary=None, host_checked=0,
                   failed_terminal_post=None, episode=None, command_size=8, interrupted_active=False):
    """The last command may reach the host with no further inference turn for a postcheck."""
    count = active + terminal + host_tail
    require(len(steps) == count and count > 0, "step count does not match policy and terminal counts")
    issued = active + terminal
    # Only the live auditor supplies this after checking the independent host action trace.
    require(not interrupted_active or (not terminal and not host_tail and command_size == 8),
            "not a host interruption during a policy command")
    require(summary == dict(issued=issued, executed=issued, acknowledged=issued-int(interrupted_active), unresolved=0),
            "incomplete command acknowledgements")
    if host_tail:
        require(terminal == 0 and host_checked == host_tail - 1 and
                host_summary == dict(issued=host_tail, executed=host_tail, acknowledged=host_checked, unresolved=0),
                "host hold ledger does not match the frozen endpoint")
    return check_step_rows(steps, active, command_size=command_size, episode=episode,
                           failed_terminal_post=failed_terminal_post, interrupted=bool(host_tail or interrupted_active))


def check_step_rows(steps, active, *, command_size=8, episode=None, failed_terminal_post=None, interrupted=False):
    """Check the actual command stream, including host refusals without an official episode summary."""
    count = len(steps)
    for index, row in enumerate(steps, 1):
        require(row["step"] == index and row["episode"] == steps[0]["episode"] and row["episode"] is not None
                and (episode is None or row["episode"] == episode),
                f"wrong step number or episode at {index}")
        last_host = interrupted and index == count
        require(row["executed"] is True and row["acknowledged"] is (not last_host)
                and row["interrupted"] is bool(last_host), f"unconfirmed step {index}")
        for key in ("command", "predicted", "posture") + (() if last_host else ("measured",)):
            values = row[key]
            size = {"command": command_size, "measured": 9}.get(key, 7)
            require(values and len(values) == size and all(map(math.isfinite, values)),
                    f"missing or invalid {key} at {index}")
        require((row["phase"] == "terminal_settle") == (index > active), "interleaved terminal window")
        status = row["post_status"]
        if row["phase"] in ("trajectory", "gripper", "contact"):
            require(all(row[key] is not None for key in ("queue", "segment", "candidate")),
                    f"missing original action index at {index}")
        if last_host:
            require(row["measured"] is None and status == "interrupted", "fabricated terminal observation")
            continue
        require(status and status not in ("pending", "interrupted", "unguarded"), f"missing postcheck at {index}")
        if index > active:
            expected = failed_terminal_post if index == count and failed_terminal_post else "ok"
            require(status == expected, "unexpected terminal postcheck")
    return Counter(row["phase"] for row in steps)


def check_wait(events, steps):
    """Require a successful one-tick wait."""
    start = single([e for e in events if e["event"] == "v3_segment_start"], "wait start")
    end = single([e for e in events if e["event"] == "v3_segment_end"], "wait end")
    step = single(steps, "wait receipt")
    plan, result = start["segment"], end["result"]
    candidate = single(plan["candidates"], "wait candidate")
    require(all(t["post_status"] == "ok" for t in steps) and candidate["skill"] == "wait"
            and candidate["max_steps"] == result["actions"] == 1 and result["ok"] is True
            and result["reason"] == "wait_elapsed" and end["segment"] == plan
            and step["step"] == end["step"] == start["step"] + 1
            and start["queue"] == end["queue"] == step["queue"] == 1
            and start["index"] == end["index"] == result["candidate"] == step["candidate"] == 0
            and step["phase"] == "contact" and step["segment"] == plan["id"],
            "wrong wait action, phase or postcheck")


def check_manipulation(events, steps, replies, *, joint_drive):
    """The local fixtures require a successful transfer and commanded withdrawal.

    A last scripted block after a failed segment or automatic retreat is insufficient.
    """
    check_contracts(events, replies)
    expected = [(queue, index) for queue, reply in enumerate(replies, 1)
                for index, _ in enumerate(reply["ops"])]
    boundaries = [r for r in events if r["event"] in ("v3_segment_start", "v3_segment_end")]
    require(expected and len(boundaries) == 2 * len(expected), "incomplete fixed action sequence")
    require(all(t["post_status"] == "ok" for t in steps), "failed active postcheck")
    previous = 0
    acknowledgements, ends = {}, []
    for (queue, index), start, end in zip(expected, boundaries[::2], boundaries[1::2]):
        require(start["event"] == "v3_segment_start" and end["event"] == "v3_segment_end"
                and all((row["queue"], row["index"]) == (queue, index) for row in (start, end))
                and start["segment"] == end["segment"], "inconsistent segment boundaries")
        lo, hi = start["step"], end["step"]
        plan, result = start["segment"], end["result"]
        require(previous <= lo < hi <= len(steps) and result["ok"] is True
                and result["actions"] == hi - lo, "failed or unexecuted transfer segment")
        require(previous == lo, "motion outside scripted segments")
        previous = hi
        candidate = result["candidate"]
        require(0 <= candidate < len(plan["candidates"]), "invalid candidate")
        action = plan["candidates"][candidate]
        phase = ("gripper" if action["skill"] == "set_gripper" else
                 "trajectory" if action["profile"] == "transit" else "contact")
        actual = [t for t in steps[lo:hi] if t["phase"] not in ("safe_wait", "settle")]
        require(actual and all((t["phase"], t["queue"], t["segment"], t["candidate"])
                               == (phase, queue, plan["id"], candidate) for t in actual),
                "action and executed steps disagree")
        if phase == "gripper":
            intent = action["gripper"]
            wire = 1. if intent == "close" else (0. if joint_drive else -1.)
            require(intent in ("open", "close") and intent not in acknowledgements
                    and all(t["command"][-1] == wire for t in actual), "wrong native gripper command")
            acknowledgements[intent] = actual[0]["step"]
        ends.append(end)
    require(previous == len(steps), "motion after scripted withdrawal")
    acks = [r for r in events if r["event"] == "gripper_ack"]
    require([(r["gripper"], r["step"]) for r in acks] == list(acknowledgements.items())
            and list(acknowledgements) == ["close", "open"] and acks[-1]["held"] is False,
            "missing gripper acknowledgement or failed detachment")
    close = next(i for i, e in enumerate(ends) if e["step"] >= acknowledgements["close"])
    opening = next(i for i, e in enumerate(ends) if e["step"] >= acknowledgements["open"])
    load = ends[close:opening]
    # The contact lift uses the measured finger gap. Geometry binds when transit begins.
    attached = single([r for r in events if r["event"] == "v3_attached"], "attached geometry")
    detached = single([r for r in events if r["event"] == "v3_detached"], "detached geometry")
    require(len(load) >= 3 and all(e["gripper_command"] == "close" and e["gap_mm"] > 0 for e in load)
            and all(e["held"] for e in load[2:]) and not any(e["held"] for e in ends[opening:])
            and acknowledgements["close"] <= attached["step"] < load[2]["step"]
            and detached["object"] == attached["object"] and detached["step"] == acknowledgements["open"],
            "missing payload during lift or transfer, or still held after opening")
    base, raised, *carry = [e["robot_pose_wxyz"][:3] for e in load]
    require(raised[2] > base[2] and any(math.dist(raised[:2], p[:2]) > .01 for p in carry),
            "missing measured lift or lateral transfer")
    require(plan["checkpoint"] == "released" and phase == "contact"
            and opening == len(ends) - 2 and action["xyz_m"][2] > 0
            and end["robot_pose_wxyz"][2] > ends[opening]["robot_pose_wxyz"][2]
            and math.dist(steps[lo-1]["measured"][:7], steps[hi-1]["measured"][:7]) > .01,
            "missing post-release withdrawal")
    return dict(close=acknowledgements["close"], attached=attached["step"], lift=load[1]["step"],
                opening=acknowledgements["open"], withdrawn=hi, segments=len(expected))


def check_replay(model, wire):
    calls = model["calls"]
    require(model["replay_sha256"] == sha256(wire.read_bytes()).hexdigest()
            and model["live_model_calls"] == 0 and 0 < calls == model["replayed"] == len(rows(wire)),
            "unexpected replay or live call")


@lru_cache(maxsize=1)
def _detector_reference():
    # Compare all jobs in one audit to a single frozen set of local files.
    with detector_input(DEFAULT_CKPT, SAM_PACKAGE) as (_, assets):
        return assets


def check_detector(segmenter, end):
    assets = segmenter["assets"]
    require(end["detector_assets"] == assets, "detector changed between policy and summary")
    if assets is None:
        require(segmenter["calls"] == 0, "unrecorded detector used by policy")
    else:
        require(assets == _detector_reference(), "detector checkpoint, tokenizer, source or threshold mismatch")
    return assets


def check_run(folder, case, name):
    spec = profile(name)
    host = spec["step_owner"] == "host"
    run = MATRIX[case][name]
    task = run.task
    if host:
        s = single(rows(folder / "episode_results.jsonl"), "official result")
        directory = folder / task / f"reham_ep{run.episode}"
        status, total = s["reham_exit_reason"], s["reham_steps"]
        model, ledger, manifest = s["astra"], s["policy_steps"], s["reham_policy"]
        require(s["task_name"] == task and total == s["episode_step"], "host task or step mismatch")
        # A simulator score can still be reported after a guard refusal. The
        # manipulation fixture requires uninterrupted guarded execution.
        require(not s.get("host_settle_audit", {}).get("gate_warning"),
                "host-only scoring holds cannot certify a fixed script")
        trailing, terminal, window = s["host_post_policy_steps"], 0, None
        events = rows(directory / "events.jsonl")
    else:
        directory = folder
        s = json.loads((folder / "summary.json").read_text())
        status, total = s["status"], s["sim_steps"]
        model, ledger, manifest = s["model"], s["step_ledger"], s["policy"]
        require(s["task"] == task and s["scene_collision_free"], "incorrect task or recorded scene collision")
        require(s["step_audit"] == dict(actual_steps=total, receipts=total, unguarded_steps=0,
                                        pending_postchecks=0), "native step audit failed")
        events = rows(directory / "events.jsonl")
        window = terminal_window(s, events, expected=spec["terminal_observation_steps"])
        trailing, terminal = 0, window.executed
        check_simulator(folder, s)
    require(s["episode"] == run.episode, "wrong episode")
    active = s["policy_active_steps"]
    require(trailing >= 0 and total == active + terminal + trailing, "physical steps do not reconcile")
    steps = rows(directory / "steps.jsonl")
    if not host:
        check_physical_steps(steps, rows(directory / "step_audit.jsonl"), "current", total, terminal,
                             window.failed_post)
    phases = check_receipts(steps, active, terminal, ledger, host_tail=trailing, episode=run.episode,
                            command_size=8 if host else 7,
                            failed_terminal_post=window.failed_post if window else None,
                            host_summary=s.get("host_hold_steps"), host_checked=s.get("host_checked_steps", 0))
    start = check_session(events, manifest, owner=spec["step_owner"], dt=1. / spec["control_hz"])
    end = single([r for r in events if r["event"] == "policy_end"], "policy end")
    require(end["step"] == active and (not host or end["status"] == status), "wrong policy endpoint")
    frozen = Policy(trace_budget_ms=spec["defaults"]["trace-budget-ms"]).manifest()
    require(all(start[k] == value for k, value in frozen.items()), "different policy, schema or core source")
    base = ROOT / "src/reham"
    simulator = "robolab" if host else "mujoco"
    require(start["driver_sha256"] == source_digest(base / "robots" / spec["robot"])
            and start["adapter_sha256"] == source_digest(base / "benchmarks" / simulator),
            "checkout differs from the measured code")
    wire = ROOT / "tests/fixtures" / run.fixture
    check_replay(model, wire)
    replies = rows(wire)
    check_recorded_replies(directory, replies)
    check_model_windows(events, start, model["calls"])
    if case == "wait":
        check_contracts(events, replies)
        require(status == "finished" and s["policy_finished"], "unexpected wait outcome")
        check_wait(events, steps[:1])
        review = single([r for r in events if r["event"] == "v3_finish_settle_review"], "settled review")
        require(review["step"] == active and review["feedback"]["held_steps"] > 0
                and all(t["phase"] in ("retreat", "review_hold") and t["post_status"] == "ok"
                        for t in steps[1:active]), "unexpected motion after wait")
        transfer = None
    else:
        require(status == "blocked" and not s["policy_finished"], "expected explicit stop after local transfer")
        require(s["trace"]["requests"] > 0 and phases["trajectory"] > 0, "missing TRACE")
        transfer = check_manipulation([r for r in events if r["step"] <= active], steps[:active], replies,
                                      joint_drive=host)
    warm = single([r for r in events if r["event"] == "trace_warmup"], "GPU warmup")
    segmenter = s["sam3"] if host else s["segmenter"]
    return dict(policy_sha256=start["policy_sha256"], calibration_sha256=start["calibration_sha256"],
                protocol_sha256=start["protocol_sha256"], core_sha256=start["core_sha256"],
                driver_sha256=start["driver_sha256"], adapter_sha256=start["adapter_sha256"],
                fixture=wire.name, replay_sha256=model["replay_sha256"],
                status=status, policy_status=end["status"], official_success=s["success"],
                terminal_passed=window.passed if window else 0,
                score=s.get("score"),
                collision_free_success=s.get("collision_free_success"), scene_collision_free=s.get("scene_collision_free"),
                active=active, terminal=terminal, host_tail=trailing, total=total, phases=dict(phases),
                host_checked=s.get("host_checked_steps", 0),
                postchecks=dict(Counter(r["post_status"] for r in steps)), transfer=transfer,
                calls=model["calls"], live_calls=model["live_model_calls"], gate_timing_ms=check_gate_timing(end),
                wall_s=s.get("wall_s_total", s.get("wall_s")), policy_wall_s=s["wall_s_policy"],
                sam_calls=segmenter["calls"], sam_s=segmenter.get("seconds", segmenter.get("s")),
                detector_assets=check_detector(segmenter, end),
                warmup={k: warm.get(k) for k in ("device", "result", "stage", "gpu_near", "ms")},
                trace_requests=s["trace"]["requests"], trace_results=s["trace"]["results"],
                trace_executions=s["trace"]["executions"],
                trace_p50_ms=s["trace"].get("solve_ms_p50"), trace_p95_ms=s["trace"].get("solve_ms_p95"))


def entries(case=None, name=None):
    return [(c, n) for c, runs in MATRIX.items() for n in runs
            if (case is None or c == case) and (name is None or n == name)]


def check_selected(folder, selected):
    reports = {}
    for case, name in selected:
        label = f"{case}/{name}"
        try:
            reports[label] = check_run(folder / label, case, name)
        except (OSError, TypeError, ValueError, KeyError) as err:
            raise ValueError(f"{label} — {err}") from err
    require(len({(r["core_sha256"], r["protocol_sha256"]) for r in reports.values()}) == 1,
            "different cores or protocols across runs")
    return reports


def audit(folder):
    return check_selected(folder, entries())


def schedule(folder, gpu, selected):
    """Resolve commands against the exported checkout, regardless of the caller's cwd."""
    env = dict(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    jobs = []
    for case, name in selected:
        run = MATRIX[case][name]
        label = f"{case}/{name}"
        out = folder.absolute() / label
        log = out.with_suffix(".log")
        wire = ROOT / "tests/fixtures" / run.fixture
        require(rows(wire), f"{label} — empty replay")
        settings = {} if profile(name)["step_owner"] == "host" else {"episode": run.episode}
        argv = worker_args(name, run.task, settings, gpu, out) + ["--replay-responses", str(wire)]
        jobs.append(dict(label=label, argv=argv, out=str(out), log=str(log)))
    return dict(scope="full" if selected == entries() else "partial", cwd=str(ROOT), env=env, jobs=jobs)


def launch(plan):
    """Run serially on one device. Separate invocations can own disjoint labels."""
    for job in plan["jobs"]:
        for path in (job["out"], job["log"]):
            require(not os.path.lexists(path), f"refusing to overwrite {path}")
    failed = []
    for job in plan["jobs"]:
        log = Path(job["log"])
        log.parent.mkdir(parents=True, exist_ok=True)
        # Claim this label atomically. The Panda runner creates its own output
        # directory, and the RoboLab runner would otherwise resume an existing one.
        with log.open("xb") as stream:
            require(not os.path.lexists(job["out"]), f"refusing to overwrite {job['out']}")
            print(f"Starting {job['label']} — {log}", file=sys.stderr, flush=True)
            env = {**os.environ, **plan["env"]}
            env.pop("PYTHONPATH", None)
            result = subprocess.run(job["argv"], cwd=plan["cwd"], env=env,
                                    stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                failed.append(f"{job['label']} exited {result.returncode} — {log}")
    require(not failed, "\n".join(failed))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("folder", type=Path, help="matrix root")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="launch selected jobs serially, then audit them")
    mode.add_argument("--dry-run", action="store_true", help="print launch commands without creating files")
    parser.add_argument("--gpu", type=int, help="physical GPU in PCI order, required for scheduling")
    parser.add_argument("--profile", choices=sorted({name for _, name in entries()}), help="limit scheduled jobs")
    parser.add_argument("--case", choices=MATRIX, help="limit scheduled jobs")
    args = parser.parse_args(argv)
    try:
        if args.run or args.dry_run:
            if args.gpu is None or args.gpu < 0:
                parser.error("--run and --dry-run require a nonnegative --gpu")
            selected = entries(args.case, args.profile)
            plan = schedule(args.folder, args.gpu, selected)
            if args.run:
                launch(plan)
                report = dict(scope=plan["scope"], reports=check_selected(args.folder, selected))
            else:
                report = plan
        else:
            if args.gpu is not None or args.profile or args.case:
                parser.error("the default audit requires the full matrix, use --run or --dry-run to schedule jobs")
            report = audit(args.folder)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
