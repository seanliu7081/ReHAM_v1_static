"""Read-only, standard-library checks shared by the two independent simulator auditors."""
from __future__ import annotations

from hashlib import sha256
from copy import deepcopy
import json
import math

from reham.agent.policy import fingerprint
from reham.agent.wire import FORMAT_NAME, _STATUS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def single(items, name):
    require(len(items) == 1, f"expected exactly one {name}, found {len(items)}")
    return items[0]


def check_model_windows(events, start, calls):
    """Both drivers pause simulation during a model turn."""
    expected = ("model_request", "model_return", "v3_contract")
    records = [e for e in events if e["event"] in expected]
    require([r["event"] for r in records] == list(expected) * calls, "model events out of order")
    previous = 0
    for i in range(calls):
        request, reply, contract = records[3*i:3*i+3]
        first = request["step"]
        require(previous <= first == request["frame_id"] == reply["step"] == contract["step"],
                "mismatched request exposure")
        require(request["protocol_sha256"] == start["protocol_sha256"]
                and reply["budget"]["calls_used"] == contract["queue"] == i + 1,
                "different model protocol, queue or call count")
        previous = first


def _same_rotation(v, matrix):
    """The transport stores a rotation vector, the native audit a rotation matrix."""
    angle = math.hypot(*v)
    if not math.isfinite(angle) or len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        return False
    x, y, z = axis = [d / (angle or 1.) for d in v]
    skew = ((0., -z, y), (z, 0., -x), (-y, x, 0.))
    c, s = math.cos(angle), math.sin(angle)
    return all(abs(matrix[i][j] - (c * (i == j) + (1.-c) * axis[i] * axis[j] + s * skew[i][j])) <= 1.e-10
               for i in range(3) for j in range(3))


def check_gate_timing(end):
    """Timing is diagnostic only. Older checkouts did not record these samples."""
    timing = end.get("gate_timing_ms")
    if timing is None:
        return None
    require(timing["samples"] == end["step"], "gate timing does not cover all active steps")
    if timing["samples"]:
        for name in ("admission", "transport", "postcheck", "checks", "total"):
            row = timing[name]
            require(0 <= row["p50"] <= row["p95"] < math.inf, "invalid control latency")
        for key in ("p50", "p95"):
            require(timing["total"][key] >= max(timing["checks"][key], timing["transport"][key])
                    and timing["checks"][key] >= max(timing["admission"][key], timing["postcheck"][key]),
                    "inconsistent gate latency")
    return timing


def check_physical_steps(steps, audit, side, n, terminal, failed_terminal_post=None):
    """Compare the actuator audit against the policy ledger for every actual step."""
    if not 0 <= terminal <= min(n, 10) or n != len(steps) or n != len(audit):
        raise ValueError("physical record count does not reconcile")
    for i, (row, tick) in enumerate(zip(steps, audit), start=1):
        wire = row["command"]
        post = tick["post_status"]
        if not (tick["step_id"] == row["step"] == i and tick["pre_status"] == "ok"
                and tick["queue"] == row["queue"] and tick["segment_id"] == row["segment"]
                and tick["candidate_index"] == row["candidate"] and tick["phase"] == row["phase"]
                and len(wire) == 7 and all(map(math.isfinite, wire))
                and tick["cmd_p"] == wire[:3] and tick["cmd_grip"] == wire[-1]
                and _same_rotation(wire[3:6], tick["cmd_R"])
                and row["executed"] is True and row["acknowledged"] is True and row["interrupted"] is False
                and post and post not in ("pending", "interrupted", "unguarded")
                and (row["phase"] == "terminal_settle") == (i > n - terminal)
                and (i <= n - terminal or post == (failed_terminal_post if i == n and failed_terminal_post else "ok"))):
            raise ValueError(f"unverified physical step {i}")
        if side == "current" and not (
                row["post_status"] == post and row["posture"] == tick["cmd_posture"]
                and row["predicted"] == tick["q_pred"]
                and len(row["posture"]) == len(row["predicted"]) == 7 and len(row["measured"]) == 9
                and all(all(map(math.isfinite, row[k])) for k in ("posture", "predicted", "measured"))):
            raise ValueError(f"missing prediction or feedback at {i}")


def runner_build(root):
    """Match the recorded MuJoCo build without executing either checkout's runner."""
    digest = sha256()
    files = [root / "scripts/run_panda.py"]
    for package in ("reham", "traceplan"):
        files.extend(sorted((root / "src" / package).rglob("*.py")))
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def check_simulator(folder, summary):
    """Compare the independent monitor result and the 25 physics substeps per control tick."""
    ticks = summary["sim_steps"]
    require(math.isclose(summary["sim_time_s"], ticks * .05, abs_tol=1.e-7),
            "elapsed physical time does not match the step count")
    score = json.loads((folder / "collision.json").read_bytes())
    require(score["physics_steps"] == score["inspections_by_phase"]["physics"] == 25 * ticks
            and score["inspections_by_phase"]["endpoint"] == ticks
            and score["raw_goal_success"] == summary["success"]
            and score["scene_collision_free"] == summary["scene_collision_free"]
            and score["collision_free_success"] == summary["collision_free_success"],
            "LIBERO collision or physical step evidence does not reconcile")


def check_session(events, manifest, *, owner, dt):
    start = single([r for r in events if r["event"] == "session"], "session")
    require(start["step"] == 0 and start["session"] == manifest["session"] == "ReHAMSession"
            and start["step_owner"] == owner and math.isclose(start["dt_s"], dt), "session or frequency mismatch")
    require(fingerprint(start["geometry"]) == start["calibration_sha256"]
            and all(math.isclose(start["geometry"][key], dt) for key in ("dt_s", "driver_dt_s", "world_dt_s"))
            and start["geometry"]["components_sha256"], "calibration digest or control period mismatch")
    spec = {k: start[k] for k in ("parameters", "protocol_sha256", "core_sha256")}
    require(fingerprint(spec) == start["policy_sha256"], "invalid session policy hash")
    for k in (*spec, "policy_sha256", "calibration_sha256", "adapter_sha256", "driver_sha256"):
        require(manifest[k] == start[k], f"summary and initial event differ on {k}")
    return start


def check_recorded_replies(folder, replies):
    """Current runs archive every raw replay before parsing, including a stopped final turn."""
    files = sorted((folder / "model").glob("*.response.json"))
    require(len(files) == len(replies), "missing or surplus archived replies")
    for i, (path, reply) in enumerate(zip(files, replies), 1):
        record = json.loads(path.read_bytes())
        require(path.name == f"{i:02d}_{FORMAT_NAME}.response.json" and record["output"] == reply
                and record["record"] == dict(n=i, kind=FORMAT_NAME, status="replayed"),
                "archived model reply differs from the frozen wire")


def check_operation(op, plan):
    """Verify the single-candidate commands used in the fixed fixtures, without running a planner."""
    action = single(plan["candidates"], "fixed candidate")
    motion, tag = op, "none"
    for suffix, checkpoint in ((" @rel", "released"), (" @held", "held")):
        if op.endswith(suffix):
            motion, tag = op.removesuffix(suffix), checkpoint
            break
    motion, _, obj = motion.partition(" obj=")
    require(plan["checkpoint"] == tag and plan["object"] == (obj or None), "wrong object or checkpoint")
    verb, *args = motion.split()
    if verb == "wait":
        require(action["skill"] == "wait" and action["max_steps"] == int(args[0])
                and action["gripper"] == "keep", "wrong wait operation")
    elif verb in ("open", "close"):
        require(action["skill"] == "set_gripper" and action["gripper"] == verb, "wrong gripper intent")
    else:
        relative = args[0] == "d"
        target, *rotation = args[int(relative):]
        anchor, _, offset = target.partition("+") if target.startswith("@") else ("", "", target)
        xyz = list(map(float, offset.split(",")))
        require(verb in ("T", "C") and action["profile"] == ("transit" if verb == "T" else "contact")
                and action["skill"] == ("move_relative" if relative else "move_to_pose")
                and action["gripper"] == "keep" and action["anchor_id"] == (anchor[1:] or None)
                and action["offset_xyz_m"] == (xyz if anchor else None)
                and action["xyz_m"] == (None if anchor else xyz), "wrong motion operation or target")
        q = action["quaternion_wxyz"]
        if not rotation or rotation == ["keep"]:
            require(q is None, "unexpected rotation")
        elif rotation[0].startswith("q="):
            require(q == list(map(float, rotation[0][2:].split(","))), "wrong explicit rotation")
        else:
            # The calibrated down reference depends on the robot's initial hand pose.
            require(rotation[0].startswith("down") and q and len(q) == 4 and math.isclose(math.hypot(*q), 1.),
                    "missing calibrated rotation")


def check_contracts(events, replies, *, previous=False, interrupted_at=None):
    contracts = [r for r in events if r["event"] == "v3_contract"]
    require(len(contracts) == len(replies) or
            (interrupted_at is not None and len(contracts) == len(replies) - 1), "missing model contract")
    requests = [r for r in events if r["event"] == ("v3_request" if previous else "model_request")]
    require(len(requests) == len(replies), "missing model request")
    for i, (entry, reply, request) in enumerate(zip(contracts, replies, requests), 1):
        answer = entry["answer"]
        require(request["frame_id"] == request["step"] <= entry["step"] and entry["queue"] == i
                and (previous or answer["frame_id"] == request["step"])
                and answer["status"] == _STATUS[reply["s"]] and answer["why"] == reply["why"]
                and len(answer["segments"]) == len(reply["ops"]), "wrong replay contract or exposure")
        for op, plan in zip(reply["ops"], answer["segments"]):
            check_operation(op, plan)
    open_segment = None
    anchors = {}
    for row in events:
        if row["event"] == "v3_measure":
            for item in row["result"]["results"]:
                anchors.pop(item["id"], None)
                if "point_world_m" in item and item["status"] == "ok" and not item.get("read_only"):
                    anchors[item["id"]] = item["point_world_m"]
        if row["event"] not in ("v3_segment_start", "v3_segment_end"):
            continue
        queue, index = row["queue"], row["index"]
        if row["event"] == "v3_segment_start":
            require(open_segment is None, "overlapping segments")
            open_segment = row
        else:
            require(open_segment is not None and queue == open_segment["queue"]
                    and index == open_segment["index"] and row["step"] >= open_segment["step"],
                    "wrong segment end")
            open_segment = None
        require(1 <= queue <= len(contracts), "invalid segment queue")
        contract = contracts[queue-1]
        plans = contract["answer"]["segments"]
        require(0 <= index < len(plans) and contract["step"] <= row["step"], "invalid segment index")
        plan = deepcopy(plans[index])
        for action in plan["candidates"]:
            if ident := action.get("anchor_id"):
                require(ident in anchors, "missing measured anchor")
                action["xyz_m"] = [x + d for x, d in zip(anchors[ident], action["offset_xyz_m"], strict=True)]
        require(row["segment"] == plan, "segment differs from replay contract")
    require(open_segment is None or (interrupted_at is not None and open_segment["step"] <= interrupted_at),
            "missing segment end")
    return len(contracts)
