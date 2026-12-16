"""Tamper tests for the offline closed-loop run auditor."""
import runpy
import json
from copy import deepcopy
from hashlib import sha256

import pytest

from reham.runtime.config import ROOT


audit = runpy.run_path(str(ROOT / "scripts" / "validate_one_system.py"))


@pytest.mark.parametrize("bad", ["count", "reversed", "negative", "nonfinite", "component", "total"])
def test_only_observed_control_latencies_are_reported(bad):
    check = audit["check_gate_timing"]
    assert check(dict(step=2)) is None
    assert check(dict(step=0, gate_timing_ms={"samples": 0})) == {"samples": 0}
    timing = dict(samples=2, admission=dict(p50=2., p95=3.), postcheck=dict(p50=1., p95=2.),
                  checks=dict(p50=3., p95=5.), transport=dict(p50=10., p95=20.), total=dict(p50=13., p95=25.))
    event = dict(step=2, gate_timing_ms=timing)
    assert check(event) == timing
    if bad == "count":
        timing["samples"] = 3
    elif bad == "reversed":
        timing["postcheck"]["p95"] = .1
    elif bad == "negative":
        timing["admission"]["p50"] = -.1
    elif bad == "nonfinite":
        timing["total"]["p95"] = float("inf")
    elif bad == "component":
        timing["checks"]["p50"] = 1.
    else:
        timing["total"]["p95"] = 19.
    with pytest.raises(ValueError):
        check(event)


def test_replay_requires_all_replies_without_transport():
    wire = ROOT / "tests/fixtures/one_system/wait.jsonl"
    model = dict(calls=3, replayed=3, live_model_calls=0, replay_sha256=sha256(wire.read_bytes()).hexdigest())
    replay = audit["check_replay"]
    replay(model, wire)
    for override in (dict(live_model_calls=1), dict(calls=0, replayed=0), dict(calls=2, replayed=2)):
        with pytest.raises(ValueError):
            replay(dict(model, **override), wire)


@pytest.mark.parametrize("bad", ["order", "step", "protocol", "queue", "exposure", "budget"])
def test_model_requests_are_audited_against_exposures_and_native_steps(bad):
    policy = dict(dt_s=.05, protocol_sha256="shared")
    events = [dict(event="model_request", protocol_sha256="shared", frame_id=5, step=5),
              dict(event="model_return", step=5, budget=dict(calls_used=1)),
              dict(event="v3_contract", queue=1, step=5)]
    check = audit["check_model_windows"]
    check(events, policy, 1)
    if bad == "order":
        events.reverse()
    elif bad == "step":
        events[1]["step"] += 1
    elif bad == "protocol":
        events[0]["protocol_sha256"] = "unrelated"
    elif bad == "queue":
        events[-1]["queue"] += 1
    elif bad == "exposure":
        events[0]["frame_id"] -= 1
    else:
        events[1]["budget"]["calls_used"] -= 1
    with pytest.raises(ValueError):
        check(events, policy, 1)


@pytest.mark.parametrize("previous", [True, False])
@pytest.mark.parametrize("post", [False, True])
def test_terminal_refusal_after_policy_finish_is_kept_but_never_counted(post, previous):
    reason = "obstacle_clearance"
    count = 9 + int(post)
    s = dict(terminal_observation_steps=count, settle_steps=9, status=reason, sim_steps=40 + count,
             success=True, policy_active_steps=40, policy_finished=True)
    events = [dict(event="end" if previous else "policy_end", step=40, status="finished", finished=True),
              dict(event="terminal_settle_stop", step=40 + count, reason=reason, passed=9)]
    if previous:
        del s["terminal_observation_steps"], s["policy_active_steps"]
    check = audit["terminal_window"]
    expected = (count, 9, True, reason if post else None)
    assert check(s, events, allow_stop=True, previous=previous) == expected
    with pytest.raises(ValueError):
        check(s, events, previous=previous)
    for bad in (events[:1], events[::-1], events + events[-1:], events[:1] + [dict(events[-1], passed=10)]):
        with pytest.raises(ValueError):
            check(s, bad, allow_stop=True, previous=previous)
    for override in (dict(policy_finished=False), dict(status="finished"), dict(settle_steps=10)):
        with pytest.raises(ValueError):
            check(dict(s, **override), events, allow_stop=True, previous=previous)


def test_unaudited_terminal_failure_cannot_be_accepted_as_an_expected_refusal():
    steps, _ = transfer()
    ledger = dict(issued=5, executed=5, acknowledged=5, unresolved=0)
    steps[-1]["post_status"] = "obstacle_clearance"
    check = audit["check_receipts"]
    assert check(steps, 4, 1, ledger, failed_terminal_post="obstacle_clearance")
    for reason in (None, "tracking_error"):
        with pytest.raises(ValueError):
            check(steps, 4, 1, ledger, failed_terminal_post=reason)


def transfer():
    steps = [dict(episode=0, step=i, queue=1, segment=f"s{i}", candidate=0, acknowledged=True,
                  executed=True, interrupted=False, phase=phase, post_status="ok",
                  command=[0.] * 8, posture=[0.] * 7, predicted=[0.] * 7, measured=[i * .02] * 9)
             for i, phase in enumerate(("gripper", "contact", "trajectory", "gripper", "terminal_settle"), 1)]
    evidence = [dict(event="gripper_ack", step=1, gripper="close", held=False),
                dict(event="v3_attached", step=2, object="object"),
                dict(event="v3_detached", step=4, object="object"),
                dict(event="gripper_ack", step=4, gripper="open", held=False)]
    return steps, evidence


@pytest.mark.parametrize("field,bad", [
    ("episode", None), ("step", 2), ("post_status", "pending"), ("candidate", None),
    ("measured", []), ("command", [float("nan")] * 8), ("predicted", []),
    ("interrupted", True), ("executed", None), ("phase", "terminal_settle"),
])
def test_audit_detects_incomplete_or_nonmonotonic_receipts(field, bad):
    steps, _ = transfer()
    ledger = dict(issued=5, executed=5, acknowledged=5, unresolved=0)
    assert audit["check_receipts"](steps, 4, 1, ledger)["contact"] == 1
    steps[2][field] = bad
    with pytest.raises(ValueError):
        audit["check_receipts"](steps, 4, 1, ledger)


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("bad", ["wire", "refused", "retreat", "skipped", "reordered", "postcheck", "no_motion",
                                 "contract", "intent", "goal", "extra_motion", "downward", "delayed_release", "no_load"])
def test_transfer_requires_every_scripted_segment_including_withdrawal(joint, bad):
    steps, events = transfer()
    steps[-1].update(phase="gripper", segment="s4")
    steps.append(dict(steps[1], segment="s5", step=6, measured=[.16] * 9))
    steps[0]["command"][-1] = 1.
    for row in steps[3:5]:
        row["command"][-1] = 0. if joint else -1.
    replies = [dict(s="exec", why="test", ops=["close", "C d 0,0,.01", "T .1,0,.1", "open", "C d 0,0,.07 @rel"])]
    answer = dict(frame_id=0, status="execute", why="test", segments=[])
    events.extend([dict(event="model_request", frame_id=0, step=0),
                   dict(event="v3_contract", step=0, queue=1, answer=answer)])
    for i, (lo, hi) in enumerate(((0, 1), (1, 2), (2, 3), (3, 5), (5, 6))):
        candidate = dict(skill="set_gripper" if i in (0, 3) else "move_to_pose" if i == 2 else "move_relative",
                         gripper="close" if i == 0 else "open" if i == 3 else "keep",
                         profile="transit" if i == 2 else "contact", anchor_id=None, offset_xyz_m=None,
                         quaternion_wxyz=None, xyz_m={1: [0., 0., .01], 2: [.1, 0., .1], 4: [0., 0., .07]}.get(i))
        plan = dict(id=f"s{i+1}", candidates=[candidate], object=None, checkpoint="released" if i == 4 else "none")
        answer["segments"].append(deepcopy(plan))
        action = dict(queue=1, index=i, segment=plan)
        events.extend((dict(action, event="v3_segment_start", step=lo),
                       dict(action, event="v3_segment_end", step=hi, held=i == 2,
                            robot_pose_wxyz=[.1 if i >= 2 else 0., 0., .07 if i == 4 else .01 if i else 0.],
                            gripper_command="close" if i < 3 else "open", gap_mm=20.,
                            result=dict(ok=True, candidate=0, actions=hi - lo))))
    def check():
        return audit["check_manipulation"](events, steps, replies, joint_drive=joint)
    assert check()["withdrawn"] == 6
    if bad == "wire":
        steps[3]["command"][-1] = 1.
    elif bad == "refused":
        events[-1]["result"]["ok"] = False
    elif bad == "retreat":
        steps[-1]["phase"] = "retreat"
    elif bad == "skipped":
        del events[-2:]
    elif bad == "reordered":
        events[-1], events[-2] = events[-2], events[-1]
    elif bad == "contract":
        events[:] = [e for e in events if e["event"] != "v3_contract"]
    elif bad == "intent":
        replies[0]["ops"][1] = "wait 1"
    elif bad == "goal":
        events[-1]["segment"]["candidates"][0]["xyz_m"][0] = .05
    elif bad == "extra_motion":
        steps.append(dict(steps[0], step=7))
    elif bad == "downward":
        events[-1]["robot_pose_wxyz"][2] = -.07
    elif bad == "delayed_release":
        events[2]["step"] += 1
    elif bad == "no_load":
        events[-5]["held"] = False
    elif bad == "postcheck":
        steps[2]["post_status"] = "joint_limit"
    else:
        steps[-1]["measured"] = steps[4]["measured"]
    with pytest.raises(ValueError):
        check()


@pytest.mark.parametrize("bad", ["extra_ack", "unchecked", "duplicate", "no_execution", "invented_post", "no_wire"])
def test_host_freeze_only_accounts_for_the_final_missing_ack(bad):
    steps, _ = transfer()
    steps.append(dict(steps[-1], step=6, interrupted=True, acknowledged=False, measured=None,
                      post_status="interrupted"))
    ledger = dict(issued=4, executed=4, acknowledged=4, unresolved=0)
    host = dict(issued=2, executed=2, acknowledged=1, unresolved=0)
    def check():
        return audit["check_receipts"](steps, 4, 0, ledger, host_tail=2, host_summary=host, host_checked=1)
    assert check()["terminal_settle"] == 2
    if bad == "extra_ack":
        host["acknowledged"] = 2
    elif bad == "unchecked":
        steps[-2]["post_status"] = "blocked"
    elif bad == "duplicate":
        steps[-1]["step"] -= 1
    elif bad == "no_execution":
        steps[-1]["executed"] = False
    elif bad == "invented_post":
        steps[-1]["measured"] = [0.] * 9
    else:
        steps[-1]["predicted"] = None
    with pytest.raises(ValueError):
        check()


@pytest.mark.parametrize("bad", ["missing", "phase", "post", "different_plan", "extra"])
def test_one_control_tick_must_be_the_requested_wait(bad):
    plan = dict(id="s", candidates=[dict(skill="wait", max_steps=1)])
    events = [dict(event="v3_segment_start", queue=1, index=0, step=0, segment=plan),
              dict(event="v3_segment_end", queue=1, index=0, step=1, segment=plan,
                   result=dict(actions=1, ok=True, reason="wait_elapsed", candidate=0))]
    steps = [dict(phase="contact", segment="s", step=1, candidate=0, queue=1, post_status="ok")]
    check = audit["check_wait"]
    check(events, steps)
    if bad == "missing":
        events.clear()
    elif bad == "phase":
        steps[-1]["phase"] = "escape"
    elif bad == "post":
        steps[-1]["post_status"] = "joint_limit"
    elif bad == "different_plan":
        events[-1]["segment"] = dict(plan, id="other")
    else:
        steps.append(dict(steps[0], step=2))
    with pytest.raises(ValueError):
        check(events, steps)


def test_unrelated_or_missing_model_archive_cannot_pass_on_a_replay_digest_alone(tmp_path):
    check = audit["check_recorded_replies"]
    root = tmp_path / "model"
    root.mkdir()
    reply = dict(s="exec", ops=["wait 1"])
    response = dict(record=dict(n=1, kind="reham_action_batch", status="replayed"), output=reply)
    with pytest.raises(ValueError):
        check(tmp_path, [reply])
    path = root / "01_reham_action_batch.response.json"
    path.write_text(json.dumps(response))
    check(tmp_path, [reply])
    with pytest.raises(ValueError):
        check(tmp_path, [dict(reply, ops=["close"])])
    response["record"]["status"] = "live"
    path.write_text(json.dumps(response))
    with pytest.raises(ValueError):
        check(tmp_path, [reply])


def test_panda_receipt_requires_finger_feedback_and_episode_identity():
    steps, _ = transfer()
    for step in steps:
        step["command"] = [0.] * 7
    ledger = dict(issued=5, executed=5, acknowledged=5, unresolved=0)
    def check():
        audit["check_receipts"](steps, 4, 1, ledger, episode=0, command_size=7)
    check()
    for step in steps:
        step["episode"] = 1
    with pytest.raises(ValueError):
        check()
    for step in steps:
        step["episode"] = 0
    steps[0]["measured"] = [0.] * 7
    with pytest.raises(ValueError):
        check()
