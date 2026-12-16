"""DROID finish review through the shared agent loop, with scripted observations."""
import dataclasses
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from reham.robots.droid import binding, reham
from reham.agent.actions import compile_dsl
from reham.agent.budget import EpisodeBudget
from reham.agent.finish import checklist, review_evidence
from reham.agent.loop import run_episode
from reham.agent.policy import DEFAULT_POLICY
from reham.agent.protocol import AgentProtocol
from reham.execution.batch import ActionBatch
from reham.execution.review import REVIEW
from reham.execution.steps import issue_step
from reham.perception.frames import Frame, FrameSet
from reham.robots.droid.protocol import HAND_TO_SITE
from reham.robots.droid.reham import ReHAMMotion
R_TOP = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
EMPTY, THIN = 0.0015471035531940533, 0.0016


class Log(list):
    def __call__(self, event, **fields):
        self.append((event, fields))

    def of(self, event):
        return [fields for name, fields in self if name == event]


def test_p2_addendum_numbers_come_from_the_frozen_params():
    other = dataclasses.replace(REVIEW, lift_clear_m=0.2, retract_m=0.09, retract_low_m=0.25,
                                retract_near_m=0.05)
    text = " ".join(checklist(other))
    assert "at least 0.20 m" in text and "0.09 m" in text and "below 0.25 m" in text and "within 0.05 m" in text
    assert checklist(REVIEW) == checklist()


def test_p2_settle_review_field_only_with_the_gripper_closed_on_something():
    motion = SimpleNamespace(gripper_command="open", held_heights=lambda: {}, held_object_lowest=lambda: 0.08, holds_object=lambda: True)
    assert review_evidence(motion, None) == {}
    motion.gripper_command = "close"
    assert review_evidence(motion, None) == {"held_heights_above_table_m": {}, "held_object_lowest_z_above_table_m": 0.08}
    motion.holds_object = lambda: False      # grip_lost or an empty close: a nearby object is not a held one
    assert review_evidence(motion, None) == {"held_heights_above_table_m": {}}


@pytest.mark.parametrize("opening, held, thin_attached, run_certified, holds", [
    (EMPTY, None, False, None, False),        # empty close: the finger on its closed stop
    (THIN, None, False, False, False),        # a thin close that never certified (F4: not a hold)
    (THIN, None, True, None, True),           # certified thin attach
    (THIN, None, False, True, True),          # a HoldRun that has certified
    (0.0021, None, False, None, True),        # fingers stopped above the 2 mm shut gap: something is between them
    (EMPTY, 1, False, None, True),            # attached payload
])
def test_p2_holds_object_reads_only_proprioception_and_the_attach_state(opening, held, thin_attached, run_certified,
                                                                         holds):
    m = ReHAMMotion.__new__(ReHAMMotion)
    m.h, m.rb = SimpleNamespace(held=held), SimpleNamespace(finger_opening=lambda: opening)
    if thin_attached:
        m._thin_attached = True
    if run_certified is not None:
        m._thin_run = SimpleNamespace(certified=run_certified)
    assert m.holds_object() is holds


# ============================================================================ P2: clear-view retract on a finish
class _RetractRig:
    """ReHAMMotion with an open empty hand `height` above the visual table and observed surface `distance` away;
    _contact is replaced by a stub that rises the hand by `rise` in `steps` steps and returns `result`."""

    def __init__(self, height, distance, opening=0.0847, rise=0.11, steps=24, result=(True, "arrived", {}), slab=0):
        self.pose = np.array([0.45, 0.0, 0.10 + height])
        m = self.m = ReHAMMotion.__new__(ReHAMMotion)
        m.rb = SimpleNamespace(steps=100, eef_pose=lambda: (R_TOP.copy(), self.pose.copy()),
                               finger_opening=lambda: opening)
        m.h = SimpleNamespace(held=None, visual_table_z=0.10, log=Log())
        m.bridge = SimpleNamespace(hand_to_site=HAND_TO_SITE.copy())
        m.gripper_command = "open"
        m._hand_scene_distance = lambda R, p: distance
        self.slab_calls = []

        def slab_points(R, p, opening_):
            self.slab_calls.append(opening_)
            return np.zeros((slab, 3))

        m._pad_slab_points = slab_points
        self.calls = []

        def contact(candidate, R, p, name):
            self.calls.append((candidate, R.copy(), np.asarray(p, float).copy(), name))
            m.rb.steps += steps
            self.pose[2] += rise
            return result

        m._contact = contact


@pytest.mark.parametrize("height, distance, retracts", [
    (0.12, 0.50, True),       # low
    (0.30, 0.03, True),       # near observed surface (e.g. a bin wall)
    (0.30, 0.50, False),      # high and clear: nothing to do; the decision is logged (Stage-1 verification B4)
])
def test_p2_retract_only_when_the_open_hand_is_low_or_near(height, distance, retracts):
    rig = _RetractRig(height, distance, slab=4)   # 4 < slab_min_points: stray points, not an object between the pads
    out = rig.m.clear_view_retract(steps_left=500)
    if not retracts:
        assert out is None and not rig.calls and not rig.slab_calls and not rig.m.h.log.of("v9_p2_retract_start")
        (event,) = rig.m.h.log.of("v9_p2_clear_view_retract")
        assert event == {"skipped": "high_clear", "height_m": height, "surface_distance_m": distance}
        return
    (candidate, R, p, name), = rig.calls
    q = candidate.pop("quaternion_wxyz")
    assert candidate == {"skill": "move_relative", "profile": "contact", "gripper": "keep", "xyz_m": [0.0, 0.0, 0.11]}
    # the current hand orientation, given explicitly (B3): the bridge maps it back to the current grip-site rotation,
    # so F6's orientation release (null quaternions only) cannot turn the open hand
    assert len(q) == 4 and all(isinstance(x, float) for x in q)
    assert np.allclose(AgentProtocol.site_rotation(rig.m.bridge, q), R_TOP, atol=1e-9)
    assert np.allclose(R, R_TOP) and p == pytest.approx([0.45, 0.0, 0.10 + height + 0.11]) and name is None
    assert out == {"rise_m": 0.11, "steps": 24, "result": "arrived"} and rig.slab_calls == [0.0847]
    (start,), (end,) = rig.m.h.log.of("v9_p2_retract_start"), rig.m.h.log.of("v9_p2_clear_view_retract")
    assert start["requested_m"] == 0.11 and start["slab_points"] == 4 and end["steps"] == 24 and end["ok"] is True


def test_p2_retract_reports_a_guard_stop_and_never_runs_for_a_closed_or_holding_hand():
    rig = _RetractRig(0.05, 0.02, rise=0.031, steps=9, result=(False, "obstacle_clearance", {"body": "arm"}))
    assert rig.m.clear_view_retract(steps_left=500) == {"rise_m": 0.031, "steps": 9, "result": "obstacle_clearance"}
    for command, held in (("close", None), ("open", 1)):
        rig = _RetractRig(0.05, 0.02)
        rig.m.gripper_command, rig.m.h.held = command, held
        assert rig.m.clear_view_retract(steps_left=500) is None and not rig.calls and not rig.slab_calls
        (event,) = rig.m.h.log.of("v9_p2_clear_view_retract")
        assert event == {"skipped": "not_open_empty", "gripper": command, "holding": held is not None}


@pytest.mark.parametrize("kwargs, opening, slab, why, slab_points", [
    (dict(steps_left=500, release_settled=False), 0.0847, 9, "release_unsettled", None),
    (dict(steps_left=500), 0.05, 9, "fingers_not_open", None),
    (dict(steps_left=500), 0.0847, 5, "object_between_pads", 5),     # B3: an object wedged between the open pads
    (dict(steps_left=500), 0.0847, 30, "object_between_pads", 30),
    (dict(steps_left=119), 0.0847, 0, "step_budget", 0),    # P2-2: 30 settle + 90 rise steps (live rise: 65)
])
def test_p2_retract_is_skipped_when_rising_could_drag_or_the_budget_is_short(kwargs, opening, slab, why, slab_points):
    rig = _RetractRig(0.05, 0.02, opening=opening, slab=slab)
    assert rig.m.clear_view_retract(**kwargs) == {"skipped": why} and not rig.calls
    (event,) = rig.m.h.log.of("v9_p2_clear_view_retract")
    assert event["skipped"] == why and event["slab_points"] == slab_points
    assert not rig.m.h.log.of("v9_p2_retract_start")


def test_p2_retract_budget_covers_the_live_rise_and_the_settle_hold():
    """Stage-1b verification P2-2: the live rise took 65 steps, and the budget of 60 could cut the 30-step settle hold
    short, leaving the finish final without its review. Now the rise needs FINISH_SETTLE_STEPS + 90 steps left."""
    settle_steps = int(DEFAULT_POLICY.review_settle_s * 15)
    assert REVIEW.retract_steps_left >= 65 + 20
    rig = _RetractRig(0.05, 0.02, opening=0.0847, slab=0)
    budget = settle_steps + REVIEW.retract_steps_left
    assert rig.m.clear_view_retract(steps_left=budget) == {"rise_m": 0.11, "steps": 24, "result": "arrived"}
    rig = _RetractRig(0.05, 0.02, opening=0.0847, slab=0)
    assert rig.m.clear_view_retract(steps_left=budget - 1) == {"skipped": "step_budget"} and not rig.calls


@pytest.fixture
def episode(monkeypatch):
    """run_reham with a scripted agent (test_finish_settle_review's fixture) and a motion whose clear-view retract
    advances the robot by 20 steps."""
    rb = SimpleNamespace(steps=0, max_steps=400, model=Mock(), finger_opening=lambda: .08,
                         eef_pose=lambda: (R_TOP, np.array([0., 0., .30])))

    def hold(steps):
        for _ in range(steps):
            issue_step(rb, [0.], lambda: None, phase="review_hold")
            rb.step_ledger.receipts[-1].post_status = "ok"
        return steps

    rb.step_hold = Mock(side_effect=hold)
    h = SimpleNamespace(rb=rb, astra=SimpleNamespace(calls=[]), log=Log(), scene=object(), log_images=False,
                        held=None, max_wall_s=None, elapsed=lambda: 0., timing={}, ledger=[], finished=False)
    K = np.array([[10., 0., 4.], [0., 10., 4.], [0., 0., 1.]])
    h.capture_triplet = lambda: tuple(
        Frame(view, np.zeros((8, 8, 3), np.uint8), np.full((8, 8), .30), K, np.eye(4),
              np.zeros((8, 8), bool), rb.steps, np.zeros(9), dt_s=dt_s) for view in views)
    statuses = []

    def decide(frames, context, captured):
        context["timing"]["executed_steps"] = frames.step
        h.astra.calls.append(context)
        status = statuses.pop(0)
        ops = ["C d 0,0,.01"] if status == "execute" else []
        answer = compile_dsl(dict(s="exec" if ops else "done", why="review", meas=[], ops=ops, boxes=None),
                             frame_id=frames.step, views={})
        return answer, ActionBatch.parse(answer, frames.step), None

    def retract(steps_left, release_settled=True):
        for _ in range(20):
            issue_step(rb, [0.], lambda: None, phase="retreat")
            rb.step_ledger.receipts[-1].post_status = "ok"
        return {"rise_m": 0.11, "steps": 20, "result": "arrived"}

    motion = Mock(gripper_command="open", clear_view_retract=Mock(side_effect=retract),
                  held_object_lowest=Mock(return_value=0.13), held_heights=Mock(return_value={"grip_site": 0.3}),
                  holds_object=Mock(return_value=True), settle_hold=Mock(side_effect=lambda n: (rb.step_hold(n), None)))
    motion.interrupts = (reham.EpisodeStopped,)
    dt_s = 1. / 15
    views = ("external_left", "external_right", "wrist")
    world = SimpleNamespace(dt_s=dt_s, bind=lambda batch, _: batch.segments)
    session = SimpleNamespace(h=h, world=world, motion=motion, decide=decide, policy=DEFAULT_POLICY,
                              observe=lambda _: None, budget=EpisodeBudget(h, dt_s),
                              protocol=SimpleNamespace(active_anchors={}, measured_pose=lambda: [0., 0., 0.]))
    session.capture = lambda: FrameSet(views, h.capture_triplet(), dt_s=dt_s)
    session.run = lambda frames: run_episode(session, FrameSet(views, frames, dt_s=dt_s))
    monkeypatch.setattr("reham.execution.engine.execute_segment", lambda m, seg, **kwargs: m.execute(seg))
    monkeypatch.setattr(binding, "create_session", lambda *_: session)
    return h, statuses, motion


def test_p2_finish_retracts_then_settles_then_reviews_with_the_checklist(episode):
    h, statuses, motion = episode
    statuses.extend(["finish", "finish"])
    assert reham.run_reham(h) == "finished"
    motion.clear_view_retract.assert_called_once_with(400, True)
    motion.settle_hold.assert_called_once_with(30)   # P2-3: the hold reads the fingers (see the thin-hold tests below)
    assert h.rb.step_hold.call_args_list == [call(30)] and h.rb.steps == 50
    assert "thin_grip_lost_during_hold" not in h.astra.calls[1]["feedback"]
    review = h.astra.calls[1]["feedback"]
    assert review["reason"] == "finish_settle_review" and review["held_steps"] == 30
    assert review["clear_view_retract"] == {"rise_m": 0.11, "steps": 20, "result": "arrived"}
    assert review["checklist"] == list(checklist())
    assert "held_object_lowest_z_above_table_m" not in review  # open hand
    (logged,) = h.log.of("v3_finish_settle_review")
    assert logged["feedback"] == {k: v for k, v in review.items()}


def test_p2_settle_review_of_a_closed_hand_adds_the_whole_object_height(episode):
    h, statuses, motion = episode
    motion.gripper_command = "close"
    motion.clear_view_retract.side_effect = lambda steps_left, release_settled=True: None
    statuses.extend(["finish", "finish"])
    assert reham.run_reham(h) == "finished"
    review = h.astra.calls[1]["feedback"]
    assert review["held_object_lowest_z_above_table_m"] == 0.13
    assert review["held_heights_above_table_m"] == {"grip_site": 0.3} and "clear_view_retract" not in review
    (extra,) = h.log.of("settle_evidence")
    assert extra == {"held_heights_above_table_m": {"grip_site": 0.3}, "held_object_lowest_z_above_table_m": 0.13}


def test_p2_settle_review_of_a_closed_empty_hand_has_no_object_height(episode):
    h, statuses, motion = episode
    motion.gripper_command = "close"
    motion.holds_object.return_value = False
    motion.clear_view_retract.side_effect = lambda steps_left, release_settled=True: None
    statuses.extend(["finish", "finish"])
    assert reham.run_reham(h) == "finished"
    review = h.astra.calls[1]["feedback"]
    assert "held_object_lowest_z_above_table_m" not in review and review["held_heights_above_table_m"]
    motion.held_object_lowest.assert_not_called()


def test_p2_retract_that_ends_the_budget_never_confirms(episode):
    h, statuses, motion = episode
    h.rb.max_steps = 20
    statuses.append("finish")
    assert reham.run_reham(h) == "finish_unconfirmed" and not h.finished
    assert h.log.of("finish_unconfirmed")[-1]["reason"] == "step_budget"
    h.rb.step_hold.assert_not_called()


def test_p2_settle_review_reports_a_thin_grip_lost_during_the_hold(episode):
    h, statuses, motion = episode
    motion.gripper_command = "close"
    motion.holds_object.return_value = False   # the release detached the hold
    motion.clear_view_retract.side_effect = lambda steps_left, release_settled=True: None
    motion.settle_hold.side_effect = lambda n: (h.rb.step_hold(n), {"measured_gap_mm": 1.55, "hold_step": 15})
    statuses.extend(["finish", "finish"])
    assert reham.run_reham(h) == "finished"
    review = h.astra.calls[1]["feedback"]
    assert review["thin_grip_lost_during_hold"] == {"measured_gap_mm": 1.55, "hold_step": 15}
    assert review["held_steps"] == 30 and "held_object_lowest_z_above_table_m" not in review
    motion.held_object_lowest.assert_not_called()



def test_execute_after_review_restarts_review_cycle(episode):
    h, statuses, motion = episode
    statuses.extend(["finish", "execute", "finish", "finish"])

    def correct(segment):
        assert segment["candidates"][0]["skill"] == "move_relative"
        issue_step(h.rb, [0.], lambda: None, phase="contact")
        h.rb.step_ledger.receipts[-1].post_status = "ok"
        return dict(ok=True, reason="arrived", actions=1)

    motion.execute.side_effect = correct
    assert reham.run_reham(h) == "finished"
    assert [row["feedback"]["reason"] for row in h.astra.calls] == [
        "initial_observation", "finish_settle_review", "batch_complete", "finish_settle_review"]
    assert [row["timing"]["executed_steps"] for row in h.astra.calls] == [0, 50, 51, 101]
    assert h.rb.step_hold.call_args_list == [call(30), call(30)]


def test_episode_stop_during_settle_does_not_issue_another_request(episode):
    h, statuses, motion = episode
    statuses.append("finish")
    h.rb.step_hold.side_effect = reham.EpisodeStopped
    with pytest.raises(reham.EpisodeStopped):
        reham.run_reham(h)
    assert len(h.astra.calls) == 1
    assert not h.finished
