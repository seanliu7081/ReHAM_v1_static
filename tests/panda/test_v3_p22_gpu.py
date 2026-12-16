"""P2.2 reference cases exercised by the shared protocol and planner."""
from contextlib import nullcontext
import json
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import numpy as np
import pytest

from reham.agent import protocol as common
from reham.agent.actions import compile_dsl
from reham.perception.frames import Frame, FrameSet
from reham.execution import trace_seeds as planning
from reham.geometry import quat_wxyz_to_mat, rot_z
from reham.execution.ownership import BatchGrasps
from reham.robots.panda.servo import PandaServo


def test_p22_gpu_parts_and_prompt():
    instructions = common.INSTRUCTIONS
    for term in ("s=exec", "@id+dx,dy,dz", "down0", "q=w,x,y,z"):
        assert term in instructions
    for term in ("tiltAz", "gap>2", "Omit a routine @held"):
        assert term not in instructions


def test_p22_gpu_compact_contract():
    data = dict(s="exec", why="transfer", meas=["p: wrist 10,20"], boxes=None,
                ops=["T @p+0,0,.04 down30 | T @p+0,0,.05 q=0,1,0,0 obj=part @obs",
                     "close obj=part @held", "open obj=part @rel"])
    down = [0., 1., 0., 0.]
    result = compile_dsl(data, frame_id=7, down0_hand_wxyz=down, views={"wrist": (512, 512)})
    assert result["status"] == "execute"
    point, = result["measurements"]
    assert (point["id"], point["pixel"], point["view"], point["frame_id"]) == ("p", [10, 20], "wrist", 7)
    segments = result["segments"]
    assert [s["checkpoint"] for s in segments] == ["observe", "held", "released"]
    assert all(s["object"] == s["checkpoint_object"] == "part" for s in segments)
    first, second = segments[0]["candidates"]
    assert first["anchor_id"] == second["anchor_id"] == "p"
    assert first["offset_xyz_m"] == [0., 0., .04]
    assert second["offset_xyz_m"] == [0., 0., .05]
    np.testing.assert_allclose(quat_wxyz_to_mat(first["quaternion_wxyz"]),
                               rot_z(np.pi / 6) @ quat_wxyz_to_mat(down), atol=1e-12)
    assert second["quaternion_wxyz"] == down
    assert [s["candidates"][0]["gripper"] for s in segments[1:]] == ["close", "open"]


def test_p22_request_preserves_native_reason_and_next_turn_history():
    frame = Frame("wrist", np.zeros((32, 32, 3), np.uint8), np.ones((32, 32)), np.eye(3), np.eye(4),
                  np.zeros((32, 32), bool), 8, np.zeros(9))
    frames = FrameSet(["wrist"], [frame])
    rb = SimpleNamespace(steps=8, grip_cmd=-1, joint_vel=lambda: np.zeros(7), model=Mock(),
                         finger_opening=lambda: .08)
    reason = "reason " * 71 + "end"  # The full native wire limit of 500 characters.
    raw = dict(s="exec", why=reason, meas=["p: point wrist 10,20 q=red cup"],
               ops=["C @p+0,0,.01 | C d 0,0,.01 obj=cup @obs", "close obj=cup @held"], boxes=None)
    done = dict(s="done", why="done", meas=[], ops=[], boxes=None)
    call = Mock(side_effect=[(raw, {}), (done, {})])
    h = SimpleNamespace(rb=rb, instruction="Move.", astra=SimpleNamespace(call=call, effort="high"), log=Mock())
    protocol = common.AgentProtocol(h, common.Calibration(np.eye(3), {}, {"wrist": "wrist"}, .05))
    protocol.measured_pose = lambda q: [0., 0., 0., 0., 1., 0., 0., 0.]
    assert protocol.request(frames, {})[0]["why"] == reason
    protocol.request(frames, {})
    schema = call.call_args_list[0].args[3]
    assert schema["properties"]["why"] == common.harness_schema()["properties"]["why"]
    expected = {"historical_contract_frame": 8, "status": "execute", "why": reason[:240],
                "segments": [{"id": "segment_01", "object": "cup", "checkpoint": "observe",
                              "skill": "move_to_pose", "candidate_count": 2},
                             {"id": "segment_02", "object": "cup", "checkpoint": "held",
                              "skill": "set_gripper", "candidate_count": 1}],
                "measurement_intents": [{"id": "p", "kind": "point", "query": "red cup", "view": "wrist",
                                         "frame_id": 8, "pixel": [10., 20.]}]}
    assert call.call_args.kwargs["history"] == [
        {"role": "assistant", "content": json.dumps(expected, ensure_ascii=False)}]
    with pytest.raises(common.ProtocolRepairError, match=r"response\.why"):
        compile_dsl(dict(done, why="x" * 501), frame_id=8, views={})


@pytest.mark.parametrize("line", ["close gap>2", "T 0,0,.5 tilt30,45"])
def test_p22_gpu_rejects_turbo_only_syntax(line):
    with pytest.raises(common.ProtocolRepairError, match=r"ops\[0\]"):
        compile_dsl(dict(s="exec", why="move", ops=[line], meas=[], boxes=None),
                    frame_id=0, views={})


@pytest.mark.parametrize(("requested", "remaining_ms", "budget"), [
    (2., 10000., 2.), (2., 1700., 1.7), (2.7, 5000., 2.7), (2., 1200., 1.2),
])
def test_shared_seed_budget(monkeypatch, requested, remaining_ms, budget):
    start = 23.
    monkeypatch.setattr(planning.time, "perf_counter", lambda: start)
    watchdog = Mock(return_value=nullcontext())
    monkeypatch.setattr(planning, "_seed_watchdog", watchdog)
    planner_factory = Mock()
    monkeypatch.setattr(planning, "SeedPlanner", planner_factory)
    planner = planner_factory.return_value
    planner.plan.return_value = (None, "seed_deadline")
    h = Mock(timing={})
    h.rb.q.return_value = np.zeros(9)
    h.rm.site_pose.return_value = (None, None)
    tm = SimpleNamespace(h=h, cfg={"seed_budget_s": requested}, remaining_ms=lambda: remaining_ms)
    ends = [SimpleNamespace(q=np.ones(7)), SimpleNamespace(q=np.ones(7))]
    planning.add_seeds(tm, ends, .04, None, False)
    watchdog.assert_called_once_with(start + budget)
    assert planner.plan.call_args.kwargs["time_budget"] == budget
    assert ends[0].q_path is ends[1].q_path


def test_geometry_backend_preserves_native_ik_and_seed_priority():
    from reham.robots.panda.tracemotion import TraceMotion

    h = SimpleNamespace(checker=None)
    h.tm = TraceMotion(h, device="cpu")
    before, config = h.tm.svc_cfg.copy(), dict(h.tm.cfg)
    h.tm.configure_geometry()
    assert not hasattr(h.tm, "adapt_ik_check")
    assert h.tm.svc_cfg == before and h.tm.cfg == config
    assert config["seeds"] == 2 and config["posture_retry"] == 2
    assert before["cache_exact_queries"]


@pytest.fixture
def motion():
    instance = PandaServo.__new__(PandaServo)
    instance.h = SimpleNamespace()
    instance.rb = object()
    return instance


@pytest.mark.parametrize("action", [{"skill": "move_to_pose"}, {"skill": "wait"},
                                    {"skill": "set_gripper", "gripper": "open"},
                                    {"skill": "set_gripper", "gripper": "close"}])
def test_contact_uses_shared_servo(motion, monkeypatch, action):
    from reham.execution.servo import ContactServo
    native = create_autospec(ContactServo._contact_run)
    monkeypatch.setattr(ContactServo, "_contact_run", native)
    motion.rb = SimpleNamespace(steps=0, q=lambda: np.zeros(9), finger_opening=lambda: .07, eef_pose=lambda: (np.eye(3), np.zeros(3)))
    rotation, position = np.eye(3), np.zeros(3)
    assert motion._contact(action, rotation, position, "part") is native.return_value
    native.assert_called_once_with(motion, action, rotation, position, "part", step_cap=None)


def test_ordered_unique_targets_reach_shared_transit(motion, monkeypatch):
    from reham.execution.transit import TransitPolicy
    assert not hasattr(PandaServo, "execute")
    assert PandaServo._transit is TransitPolicy._transit
    transit = create_autospec(TransitPolicy._transit)
    monkeypatch.setattr(TransitPolicy, "_transit", transit)

    first = (2, np.eye(3), np.zeros(3))
    duplicate = (4, np.eye(3), np.zeros(3))
    adjacent = (5, np.eye(3), np.array([.001, 0., 0.]))
    rotated = (6, rot_z(.01), np.zeros(3))
    last = (7, np.eye(3), np.ones(3))
    from reham.execution.trace import unique_goals
    assert motion._transit(unique_goals([first, duplicate, adjacent, rotated, last]), "part") is transit.return_value
    transit.assert_called_once_with(motion, [first, adjacent, rotated, last], "part")


def test_p22_gpu_anchor_expiration_preserves_close_result(motion):
    batch = BatchGrasps()
    pos = np.zeros(3)
    anchors = {"part": {"xyz_m": pos}, "static": {"xyz_m": [.1, 0, 0]}}
    close = {"object": "part", "candidates": [{"skill": "set_gripper", "gripper": "close"}]}
    result = {"ok": True, "reason": "stable_gap", "candidate": 0}

    for gap, expected_expired in ((.001, []), (.015, ["part"])):
        observed = result.copy()
        batch.observe(observed, close, anchors, gap, pos, held=bool(expected_expired))
        assert observed == result
        assert set(anchors) == {"part", "static"}
        assert batch.handoff(anchors) == expected_expired
    assert set(anchors) == {"static"}
