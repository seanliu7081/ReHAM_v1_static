"""Shared episode and execution behavior, independent of either simulator."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.agent.llm import AstraError
from reham.agent.loop import run_episode
from reham.agent.budget import EpisodeBudget
from reham.agent.policy import DEFAULT_POLICY
from reham.execution.ownership import StaticScene
from reham.execution.batch import ActionBatch, TransitObstacleMap
from reham.execution.engine import GraspHistory
from reham.execution.steps import issue_step
from reham.perception.frames import Frame, FrameSet
from reham.agent.actions import compile_dsl, ProtocolRepairError


def batch(*ops, meas=(), status="exec"):
    return compile_dsl(dict(s=status, ops=list(ops), meas=list(meas), boxes=None, why="test"),
                       frame_id=0, views={"external": (512, 512), "wrist": (512, 512)})


@pytest.fixture(autouse=True)
def fake_control(monkeypatch):
    monkeypatch.setattr("reham.execution.engine.execute_segment",
                        lambda motion, segment, **kwargs: motion.run_segment(segment))


class Port:
    """Script observations and single segment outcomes around the real episode loop."""
    views = ("external", "wrist")

    def __init__(self, replies, results=()):
        self.replies, self.results = iter(replies), iter(results)
        self.contexts, self.sent, self.events = [], [], []
        rb = NS(steps=0, finger_opening=lambda: .022, eef_pose=lambda: (np.eye(3), np.array([0., 0., .1])))
        h = NS(rb=rb, held=None, ex=NS(_stop=self.stop), cm=None, max_wall_s=None, elapsed=lambda: .2, ledger=[], timing={},
               astra=NS(calls=[]), finished=False, log=lambda event, **kw: self.events.append(event))
        self.h, self.policy = h, DEFAULT_POLICY
        self.protocol = NS(active_anchors={}, measured_pose=lambda: [0, 0, .1, 1, 0, 0, 0])
        self.motion = NS(gripper_command="keep", set_obstacles=lambda value: None,
                         run_segment=self.run_segment, clear_view_retract=lambda *a: None,
                         settle_hold=lambda n: (n, None), _at_stop=lambda gap: gap <= .0005, holds_object=lambda: False)
        self.budget = EpisodeBudget(h, .05)
        self.world = StaticScene(h, NS(views=dict(zip(self.views, self.views)), dt_s=.05), self.protocol.active_anchors)
        self.observed = []
        self.stops = 0

    def capture(self):
        K = np.array([[10., 0., 4.], [0., 10., 4.], [0., 0., 1.]])
        return FrameSet(self.views, [
            Frame(name, np.zeros((8, 8, 3), np.uint8), np.full((8, 8), .1), K, np.eye(4),
                  np.zeros((8, 8), bool), self.h.rb.steps, np.zeros(9), dt_s=.05) for name in self.views])

    def observe(self, frames):
        assert frames.step == self.h.rb.steps
        self.observed.append(frames.step)

    def decide(self, frames, context, captured):
        self.contexts.append(context)
        self.h.astra.calls.append({})
        ans = next(self.replies)
        if isinstance(ans, Exception):
            raise ans
        ans = dict(ans, frame_id=frames.step)
        parsed = ActionBatch.parse(ans, frames.step)
        measured = self.measure(frames, parsed.measurements, captured) if parsed.measurements else None
        return ans, parsed, measured

    def measure(self, frames, requests, captured):
        assert frames.step == requests[0]["frame_id"]
        return dict(results=[dict(id=requests[0]["id"], status="ok")], status="ok",
                    captured_at_s=captured, elapsed_s=.03)

    def stop(self, cm):
        self.stops += 1
        issue_step(self.h.rb, [0.], lambda: None, phase="brake")
        self.h.rb.step_ledger.receipts[-1].post_status = "ok"
        return dict(brake_state="stopped")

    def run_segment(self, segment):
        self.sent.append(segment)
        result = dict(ok=True, reason="reached", actions=1, candidate=0)
        result.update(next(self.results))
        for _ in range(result["actions"]):
            issue_step(self.h.rb, [0.], lambda: None)
            self.h.rb.step_ledger.receipts[-1].post_status = "ok"
        return result


def test_inline_measure_and_checkpoint_preserve_pending_intents():
    a = batch("close obj=part @held", "T @p+0,0,.04 down30", meas=["p: wrist 10,20"])
    p = Port([a, batch(status="done"), batch(status="done")], [{}])
    assert run_episode(p, p.capture()) == "finished"
    assert p.h.finished and len(p.sent) == 1
    assert p.contexts[1]["tool_results"][0]["results"] == [dict(id="p", status="ok")]
    assert p.events.index("v3_measure") < p.events.index("v3_segment_start")
    c = p.contexts[1]
    assert c["feedback"]["reason"] == "visual_checkpoint"
    assert c["feedback"]["evidence"]["object"] == "part"
    pending, = c["queue_remaining"]
    action, = pending["candidates"]
    assert action["anchor_id"] == "p" and action["offset_xyz_m"] == [0, 0, .04]
    assert "_eligible_indices" not in pending
    assert p.h.timing["measure"] == .03


def test_original_index_survives_successor_filter():
    a = batch("T 0,0,.3", "C 0,0,.2 | C 0,0,.25")
    p = Port([a, batch(status="done"), batch(status="done")], [
        dict(next_entry=dict(status="executable", eligible_candidate_indices=[1])), dict(candidate=1)])
    assert run_episode(p, p.capture()) == "finished"
    assert p.sent[1]["_eligible_indices"] == [1]
    assert len(p.sent[1]["candidates"]) == 2
    assert "_eligible_indices" not in a["segments"][1]


@pytest.mark.parametrize("reason,actions", [("no_path", 0), ("obstacle_clearance", 2),
                                             ("grip_lost", 2)])
def test_local_refusal_stops_and_hands_fresh_feedback_to_next_turn(reason, actions):
    p = Port([batch("T 0,0,.3", "C d 0,0,-.02"), batch("wait 1"), batch(status="block")],
             [dict(ok=False, reason=reason, actions=actions), {}])
    assert run_episode(p, p.capture()) == "blocked"
    assert len(p.sent) == 2 and len(p.contexts) == 3 and p.stops == 1
    assert p.observed == [0, actions + 1, actions + 2]
    assert p.h.ledger[0]["status"] == "interrupted" and p.h.ledger[1]["status"] == "succeeded"
    feedback = p.contexts[1]["feedback"]
    assert feedback["reason"] == reason and feedback["evidence"]["measured_gap_mm"] == 22.
    assert feedback["evidence"]["measured_pose_wxyz"] == p.protocol.measured_pose()
    assert p.contexts[1]["queue_remaining"][0]["id"] == "segment_02"


def test_closed_stop_interrupts_before_lift_and_returns_measured_state():
    p = Port([batch("close obj=part", "C d 0,0,.04"), batch("open"), batch(status="block")], [{}, {}])
    p.h.rb.finger_opening = lambda: .0001
    assert run_episode(p, p.capture()) == "blocked"
    assert p.observed == [0, 2, 3] and p.stops == 1
    assert [entry["status"] for entry in p.h.ledger] == ["interrupted", "succeeded"]
    assert [s["candidates"][0]["gripper"] for s in p.sent] == ["close", "open"]
    assert p.contexts[1]["feedback"]["reason"] == "empty_grasp"
    assert p.contexts[1]["feedback"]["evidence"]["measured_gap_mm"] == .1


def test_measurement_turn_has_no_actuation_and_repair_bounded():
    measure = batch(status="meas", meas=["p: external 4,7"])
    p = Port([measure, ProtocolRepairError("bad"), ProtocolRepairError("bad")])
    assert run_episode(p, p.capture()) == "blocked"
    assert not p.h.ledger and not p.sent
    assert p.contexts[1]["feedback"]["request_ids"] == ["p"]
    assert p.contexts[2]["feedback"]["kind"] == "protocol_error"
    assert len(p.contexts) == 3


@pytest.mark.parametrize("code, status", [("budget", "call_budget"), ("transport", "model_error")])
def test_model_error_finishes_without_simulator_steps(code, status):
    p = Port([AstraError("failed", code=code)])
    assert run_episode(p, p.capture()) == status
    assert p.h.rb.steps == 0 and p.h.model_error.code == code


def test_unacknowledged_command_stops_before_successor_or_model_request():
    p = Port([batch("close", "open")])
    def outstanding(segment):
        p.sent.append(segment)
        p.h.rb.step_ledger = NS(pending=object())
        return dict(ok=False, reason="interrupted", actions=0)
    p.motion.run_segment = outstanding
    assert run_episode(p, p.capture()) == "unreconciled_command"
    assert len(p.sent) == len(p.contexts) == 1 and p.stops == 0


@pytest.mark.parametrize("actions,ok", [(0, False), (3, False), (3, True)])
def test_semantic_release_requires_confirmed_motion(actions, ok):
    g = GraspHistory(last_grasp="box")
    g.update({}, dict(skill="set_gripper", gripper="open"),
             dict(ok=ok, reason="arrived" if ok else "stalled", actions=actions))
    assert g.release_settled is ok
    assert (g.last_release if ok else g.last_grasp) == "box"
    assert (g.last_grasp if ok else g.last_release) is None


def test_same_frame_and_obstacle_version_are_required():
    with pytest.raises(ValueError):
        FrameSet(["a", "b"], [NS(step=1), NS(step=2)])
    with pytest.raises(ValueError):
        ActionBatch.parse(dict(status="execute", segments=[], measurements=[], obstacle_map=None), 0)
    m = TransitObstacleMap()
    m.update(dict(avoid_boxes=[{"x": 1}], clearance_m=.02), 17)
    m.snapshot()["avoid_boxes"].clear()
    m.update(None, 18)
    assert m.snapshot()["avoid_boxes"] and m.updated_at_step == 17 and m.revision == 1


@pytest.mark.parametrize("host_step", [0, 1])
def test_interrupted_step_is_reconciled_after_host_reset(host_step):
    rb = NS(steps=0, step_queue=5, step_candidate_index=2)
    def terminate():
        raise EOFError
    with pytest.raises(EOFError):
        issue_step(rb, [1.], terminate)
    with pytest.raises(RuntimeError):
        issue_step(rb, [1.], lambda: 1)
    assert rb.steps == 0 and rb.step_ledger.pending.candidate == 2
    rb.step_ledger.reconcile_terminal(host_step)
    assert rb.step_ledger.summary() == dict(issued=1, executed=host_step, acknowledged=0, unresolved=0)


def test_invalid_command_rejected_before_publish():
    rb = NS(steps=0)
    with pytest.raises(ValueError):
        issue_step(rb, [float("nan")], lambda: pytest.fail("must not reach actuator"))
    assert issue_step(rb, [0.], lambda: "frame") == "frame"
    assert rb.steps == 1
