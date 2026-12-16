#!/usr/bin/env python3
"""Read completed live episodes with .venv-droid/bin/python. Never launch or modify an episode."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha1
import json
import math
from pathlib import Path
import sys

import numpy as np

from evaluation_plan import COUNTS, ROOT
from general_eval import receipt
from recovery_progress import first_batch

sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party/RoboLab")]
from reham.agent.policy import fingerprint
from reham.offline.evidence import (
    check_gate_timing, check_physical_steps, check_session,
    check_simulator, require, rows, single,
)
from reham.offline.terminal import terminal_window
from validate_one_system import check_receipts, check_step_rows


READ_ERRORS = (ValueError, KeyError, OSError, TypeError, IndexError, AttributeError, OverflowError)


def _observe(issues, check, *args, **kwargs):
    """Report an evidence gap beside an official result without selectively dropping that trial."""
    try:
        return check(*args, **kwargs)
    except READ_ERRORS as error:
        issues.append(f"{check.__name__}: {type(error).__name__}: {error}")


def _finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def official(job, out):
    """Read official fields without running either policy. Persist raw indicators beside the primary score."""
    task = job["task"]
    if job["host"]:
        from robolab.core.logging.results import get_avg_score

        s = single(rows(out / "episode_results.jsonl"), "official RoboLab episode")
        require(s["env_name"] == task and s["episode"] == s["run"] == s["env_id"] == 0
                and s["instruction_type"] == "default" and s["reham_steps"] == s["episode_step"],
                "RoboLab episode does not match launch")
        require(type(s["success"]) is bool, "invalid RoboLab success flag")
        # A failed episode with invalid progress still has an official outcome.
        raw = s.get("score")
        score = get_avg_score([s]) if s["success"] or _finite_number(raw) else None
        events = s.get("events")
        hits = events.get("GRIPPER_HIT_OBJECT", 0) if isinstance(events, dict) else None
        bumps = events.get("OBJECT_BUMPED", 0) if isinstance(events, dict) else None
        observed = all(type(n) is int and n >= 0 for n in (hits, bumps))
        return s, dict(success=s["success"], goal=s["success"], score=score,
                       raw_progress=raw, hits=hits if observed else None, bumps=bumps if observed else None,
                       collision=bool(hits + bumps) if observed else None,
                       steps=s["reham_steps"], status=s["reham_exit_reason"])
    s = json.loads((out / "summary.json").read_bytes())
    require(s["task"] == task and s["episode"] == job["settings"]["episode"], "episode does not match launch")
    check_simulator(out, s)
    fields = dict(success=s["collision_free_success"], collision=not s["scene_collision_free"],
                  steps=s["sim_steps"], status=s["status"], terminal_passed=s["settle_steps"])
    fields["goal"] = s["first_libero_done_step"] is not None
    return s, fields


def check_transport(folder, summary, model, limit, data, *, records=None):
    require(model == data["model"] and summary["effort"] == data["effort"] and
            "replayed" not in summary and "replay_sha256" not in summary, "wrong model or fixed replies")
    require(summary["max_calls"] == limit and (limit is None or summary["calls"] <= limit), "unexpected call cap")
    return check_responses(folder, data, summary["calls"], summary["ok"], records)


def check_responses(folder, data, count, expected_ok, records):
    requests = sorted((folder / "model").glob("*.request.json"))
    require(len(requests) == count, "incomplete request log")
    expected = {p.with_name(p.name.removesuffix(".request.json") + ".response.json") for p in requests}
    require(set((folder / "model").glob("*.response.json")) == expected, "missing or extra model response")
    versions = set()
    ok = 0
    missing_version = False
    for request in requests:
        sent = json.loads(request.read_bytes())
        require((sent.get("model"), sent.get("service_tier"), sent["reasoning"]["effort"]) ==
                (data["model"], data["service_tier"], data["effort"]), "model request changed or replayed")
        for message in sent.get("input", ()):
            for i, part in enumerate(message.get("content", ())):
                if not isinstance(part, dict) or part.get("type") != "input_image":
                    continue
                name = part.get("file")
                prefix = request.name.removesuffix(".request.json") + f"_img{i}_"
                require(name and Path(name).name == name and (request.parent / name).is_file(),
                        "missing archived image")
                digest = sha1((request.parent / name).read_bytes()).hexdigest()[:12]
                require(name == prefix + digest + ".png", "archived image does not match request")
        response = request.with_name(request.name.removesuffix(".request.json") + ".response.json")
        reply = json.loads(response.read_bytes())
        if records is not None:
            records.append(dict(file=response.name, model=reply.get("model"), **reply["record"]))
        require(reply["record"]["status"] in ("ok", "error"), "invalid model response status")
        if reply["record"]["status"] == "ok":
            require(reply["record"]["effective_service_tier"] == data["service_tier"], "service tier changed")
            ok += 1
            if isinstance(reply.get("model"), str) and reply["model"].strip():
                versions.add(reply["model"])
            else:
                missing_version = True
    require(ok == expected_ok, "successful response missing from live logs")
    require(not missing_version, "missing reported model on a successful response")
    return sorted(versions)


def _host_only_latch(s, events, steps):
    """Verify the simulator-only suffix separately from the policy and gated holds."""
    audit = s.get("host_settle_audit", {})
    warnings = [e for e in events if e["event"] == "host_hold_warning"]
    if not warnings:
        require(not audit.get("host_only_steps") and audit.get("host_only_command") is None
                and audit.get("gate_warning") is None, "unexplained simulator-only holds")
        return []
    warning = single(warnings, "RoboLab host hold warning")
    n = audit["host_only_steps"]
    command = audit["host_only_command"]
    require(type(n) is int and 0 < n <= s["host_post_policy_steps"]
            and warning["step"] == len(steps) == s["episode_step"] - n
            and warning["reason"] and type(warning["executed"]) is bool
            and {k: warning[k] for k in ("step", "reason", "executed")} == audit["gate_warning"]
            and command == warning["command"] and len(command) == 8 and all(map(math.isfinite, command))
            and command[-1] in (0., 1.), "invalid simulator-only hold boundary")
    active = s["policy_active_steps"]
    gated = len(steps) - active
    require(gated >= int(warning["executed"]) and s["host_checked_steps"] == gated - int(warning["executed"])
            and all(row["command"] == command for row in steps[active:])
            and s["host_hold_steps"] == dict(issued=gated, executed=gated, acknowledged=gated, unresolved=0)
            and s["policy_steps"] == dict(issued=active, executed=active, acknowledged=active, unresolved=0),
            "guarded receipts do not match simulator handoff")
    check_step_rows(steps, active, episode=s["episode"],
                    failed_terminal_post=warning["reason"] if warning["executed"] else None)
    return [command] * n


def check_execution(folder, s, events, profile):
    """Reconcile real commands and receipts. Success and collisions belong to the evaluator."""
    steps = rows(folder / "steps.jsonl")
    active = s["policy_active_steps"]
    control_hz = profile["control_hz"]
    if profile["step_owner"] == "host":
        import h5py

        total, tail = s["episode_step"], s["host_post_policy_steps"]
        suffix = _host_only_latch(s, events, steps)
        require(0 <= tail <= total == s["reham_steps"] == active + tail == len(steps) + len(suffix)
                and math.isclose(s["dt"] * control_hz, 1.), "incorrect host count or period")
        require(not any(e["event"] == "terminal_settle_stop" for e in events),
                "official RoboLab endpoint conflicts with a refused host hold")
        # A host can stop after publishing an action, before any further policy turn.
        # Only its independent recorded action, endpoint and outcome can attest that last step.
        with h5py.File(folder.parent / "run_0.hdf5", "r") as file:
            demo = file["data/demo_0"]
            require(demo.attrs["num_samples"] == total and demo.attrs["success"] == s["success"]
                    and np.array_equal(demo["actions"], [r["command"] for r in steps] + suffix),
                    "host actions or endpoint differ from policy records")
            # RoboLab can fall back to the event log when no subtask history was recorded.
            history = demo.get("subtask/score")
            if history is not None and len(history) and _finite_number(s.get("score")):
                require(float(history[-1]) == s["score"], "RoboLab raw progress differs from host recording")
        endpoints = [e for e in events if e["event"] == "policy_end"]
        if tail:
            end = single(endpoints, "host policy end")
            require(end["step"] == active and end["status"] == s["reham_exit_reason"]
                    and end["finished"] == s["policy_finished"], "wrong host policy endpoint")
        else:
            require(not endpoints and s["reham_exit_reason"] == "environment_terminated"
                    and not s["policy_finished"] and not s["host_checked_steps"]
                    and s["host_hold_steps"] == dict(issued=0, executed=0, acknowledged=0, unresolved=0),
                    "unconfirmed interruption during a policy action")
        if not suffix:
            check_receipts(steps, active, 0, s["policy_steps"], host_tail=tail, episode=s["episode"],
                           host_summary=s["host_hold_steps"], host_checked=s["host_checked_steps"],
                           interrupted_active=not tail)
    else:
        n = s["sim_steps"]
        require(s["step_audit"] == dict(actual_steps=n, receipts=n, unguarded_steps=0, pending_postchecks=0),
                "native step audit failed")
        window = terminal_window(s, events, expected=profile["terminal_observation_steps"], allow_stop=True)
        check_physical_steps(steps, rows(folder / "step_audit.jsonl"), "current", n,
                             window.executed, window.failed_post)
        check_receipts(steps, active, window.executed, s["step_ledger"], command_size=7,
                       episode=s["episode"], failed_terminal_post=window.failed_post)


def check_launch(folder, summary, job, data, audit, defaults):
    args = json.loads((folder / "args.json").read_bytes())
    expected = dict(task=job["task"], gpu=job["gpu"], out=str(folder),
                    model=data["model"], effort=data["effort"], service_tier=data["service_tier"],
                    trace_budget_ms=defaults["trace-budget-ms"], trace_device="cuda:0",
                    max_calls=defaults["max-calls"], max_wall=defaults["max-wall"], cap_control_s=None,
                    cap_calls=None, replay_responses=None, instruction=None, suite=None, **job["settings"])
    require(all(args[k] == v for k, v in expected.items()) and summary["service_tier"] == data["service_tier"],
            "wrong launch, model or budgets")
    require(summary["build"] == audit["runtime"]["panda_build"], "unverified MuJoCo build")


def check_run(events, s, check, detector_assets, calls, host):
    profile = check["config"]
    policy = s["reham_policy" if host else "policy"]
    start = check_session(events, policy, owner=profile["step_owner"], dt=1 / profile["control_hz"])
    require(policy["policy_sha256"] == check["policy"]["policy_sha256"]
            and policy["driver_sha256"] == check["driver_sha256"]
            and policy["adapter_sha256"] == check["adapter_sha256"]
            and start["client_call_cap"] == calls["max_calls"] and start["evaluator_call_cap"] is None
            and start["max_wall_s"] == (profile["defaults"]["max-wall"] or None), "session differs from audit")
    warm = single([e for e in events if e["event"] == "trace_warmup"], "TRACE backend")
    detector = s["sam3" if host else "segmenter"]
    if detector["calls"] or detector["assets"]:
        require(detector["assets"] == detector_assets, "detector changed")
    returns = [e for e in events if e["event"] == "model_return"]
    require(len(returns) == calls["calls"] and all(
        e["budget"]["calls_used"] == i and math.isclose(e["t_phys_s"], e["step"] * start["dt_s"], abs_tol=1e-7)
        for i, e in enumerate(returns, 1)), "model calls or physical times differ")
    require(all(e["step"] == e["start_step"] for e in returns), "worker moved during model request")
    end = next((e for e in events if e["event"] == "policy_end"), None)
    if end:
        require(end["detector_assets"] == detector["assets"], "detector changed before policy end")
        check_gate_timing(end)
    return dict(gpu_near=warm.get("gpu_near"), calibration_sha256=start["calibration_sha256"],
                components=start["geometry"]["components_sha256"])


def episode(job, data, audit):
    stamp = receipt(job, audit)
    require(stamp is not None, "missing receipt")
    out, host = Path(job["out"]), job["host"]
    s, fields = official(job, out)
    folder = out / job["task"] / "reham_ep0" if host else out
    calls = s["astra"] if host else s["model"]
    model = s["reham_model"] if host else calls["name"]
    require(not s.get("replay_sha256") and "replayed" not in calls and "replay_sha256" not in calls
            and model != "frozen_action_replies", "fixed replies cannot be used for live results")
    issues, transport = [], []
    if stamp.get("failure") or stamp.get("system_issue"):
        issues.append(stamp.get("failure") or stamp["system_issue"])
    check = audit["runtime"]["checks"][job["profile"]]
    profile = check["config"]
    defaults = profile["defaults"]
    versions = _observe(issues, check_transport, folder, calls, model, defaults["max-calls"] or None,
                        data, records=transport)
    events = _observe(issues, rows, folder / "events.jsonl") or []
    if host and fields.get("score") is None:
        issues.append("missing official score")
    if not host:
        _observe(issues, check_launch, folder, s, job, data, audit, defaults)
    _observe(issues, check_execution, folder, s, events, profile)
    steps = _observe(issues, rows, folder / "steps.jsonl")
    if steps is not None and events:
        fields["first_batch"] = _observe(issues, first_batch, events, steps) or {}
    details = _observe(issues, check_run, events, s, check, audit["runtime"]["detector"], calls, host)
    fields.update(details or {"gpu_near": None})
    end = next((e for e in events if e["event"] == "policy_end"), {})
    finished = s["policy_finished"]
    return dict(**fields, wall_s=stamp["wall_s"], policy_s=s.get("wall_s_policy"),
                active_steps=s["policy_active_steps"], calls=calls["calls"], tokens=calls.get("total_tokens"),
                attempts=calls.get("attempts"), transport=transport, issues=issues,
                transport_errors=calls["calls"] - calls["ok"], reported_models=versions or [],
                done_replies=(sum(e["event"] == "v3_contract" and e["answer"]["status"] == "finish"
                                  for e in events) if events else None),
                reviews=sum(e["event"] == "v3_finish_settle_review" for e in events) if events else None,
                finished=finished, false_positive=bool(finished and not fields["goal"]),
                false_negative=bool(not finished and fields["goal"]),
                terminal_stop=next((e for e in events if e["event"] == "terminal_settle_stop"), None),
                host_settle_audit=s.get("host_settle_audit"),
                postcheck_p95_ms=end.get("gate_timing_ms", {}).get("postcheck", {}).get("p95"))


def collect(data, audit):
    """Missing or unverified episodes stay visible and separate from official outcomes."""
    require(fingerprint(data) == audit["manifest_sha256"], "unverified manifest")
    jobs = data["jobs"]
    require(Counter(j["profile"] for j in jobs) == COUNTS[data["suite"]]
            and len(set(j["id"] for j in jobs)) == data["planned_runs"] == len(jobs),
            "incomplete or duplicate inventory")
    records, missing = [], []
    for job in jobs:
        try:
            row = episode(job, data, audit)
        except READ_ERRORS as exc:
            missing.append(dict(id=job["id"], reason=str(exc), error=type(exc).__name__))
            continue
        for key in ("policy_s", "postcheck_p95_ms", "score", "raw_progress"):
            if key in row and row[key] is not None and not _finite_number(row[key]):
                row["issues"].append(f"invalid {key}")
                row[key] = None
        records.append(dict(id=job["id"], profile=job["profile"], **row))
    groups = {}
    for name, count in data["counts"].items():
        observed = [r for r in records if r["profile"] == name]
        scores = [r["score"] for r in observed if r.get("score") is not None]
        groups[name] = dict(planned=count, reported=len(observed), successes=sum(r["success"] for r in observed),
                            success_rate=np.mean([r["success"] for r in observed]) if observed else None,
                            scores=len(scores), mean_score=np.mean(scores) if scores else None)
    return dict(suite=data["suite"], commit=data["commit"], benchmark_commit=data["benchmark_commit"],
                planned_runs=len(jobs), collected_runs=len(records), missing_or_invalid=missing, groups=groups,
                review=[r["id"] for r in records if r["issues"]], records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = collect(json.loads(args.manifest.read_bytes()), json.loads(args.audit.read_bytes()))
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(f'{result["collected_runs"]}/{result["planned_runs"]} episodes, '
          f'{len(result["missing_or_invalid"])} missing or invalid runs, {len(result["review"])} review items')
    return 1 if result["missing_or_invalid"] or result["review"] else 0


if __name__ == "__main__":
    sys.exit(main())
