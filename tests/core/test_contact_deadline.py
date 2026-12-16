"""Contact motion has a finite physical budget, independent of wait and escape."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution.contact_leash import ApproachParams
from reham.geometry import mat_to_rotvec, rot_z
from reham.robots.panda.servo import PandaServo
from reham.robots.panda.step_gate import StepCommitGate
from reham.execution.steps import issue_step
from test_one_system import AnalyticRig


def plant(hz, *, speed=.002, tau=.2, left=None):
    """Linear actuator with rate-limited rise and production servo and step ledger."""
    rb = AnalyticRig(hz)
    rb.max_steps = None if left is None else left + 10
    rb.terminal_observation_steps = 10
    rb.wrench = lambda: (np.zeros(3), np.zeros(3))
    rb.step_gate = StepCommitGate(rb)
    rb.step_ledger.bind(rb.step_gate)

    def step(rotation, position, grip, posture):
        def advance():
            dp = position - rb.position[:3]
            rb.position[:3] += dp * min(1., speed * rb.dt_s / max(np.linalg.norm(dp), 1.e-10))

        wire = np.r_[position, mat_to_rotvec(rotation), grip]
        issue_step(rb, wire, advance, rb._step_ticket["phase"])

    rb.step = step
    motion = PandaServo.__new__(PandaServo)
    motion.rb = rb
    motion.h = NS(rb=rb, cm=NS(dt=rb.dt_s), rm=rb.model, held=None, checker=NS(attached=None))
    motion._init_grasp()
    motion.stall_history = 22 if hz == 15 else 18
    motion.approach_calibration = ApproachParams(tau_lead_s=tau)
    motion._self_collision = lambda: None
    motion._contact_predictor = lambda q, posture: lambda delta: q[:7] + np.r_[delta, 0.]
    motion._contact_checker = lambda: motion.h.checker
    motion._contact_clearances = lambda *args: {g: (1., np.zeros(3), .005) for g in ("arm", "palm")}
    return motion


def rise(motion, distance=.075, *, skill="move_relative", escape=False, turn=0.):
    R, p = motion.rb.eef_pose()
    op = dict(skill=skill, profile="contact", gripper="keep")
    if escape:
        op["_step_phase"] = "escape"
    result = motion._contact(op, rot_z(turn) @ R, p + [0., 0., distance], None, step_cap=1 if escape else None)
    rb = motion.rb
    assert len(rb.step_ledger.receipts) == rb.steps
    assert all(r.confirmed for r in rb.step_ledger.receipts)
    return result


@pytest.mark.parametrize("hz", [15, 20])
@pytest.mark.parametrize("skill", ["move_to_pose", "move_relative", "approach"])
def test_slow_unobstructed_rise_reaches_a_physical_deadline(hz, skill):
    m = plant(hz)
    start_z = m.rb.eef_pose()[1][2]
    ok, reason, info = rise(m, skill=skill)
    assert not ok and reason == "contact_timeout"
    spent = m.rb.steps
    assert spent == info["used_steps"] == info["max_steps"]
    assert info["duration_s"] == pytest.approx(spent / hz)
    # The 75 mm travel takes 3 s at nominal 5 mm lead / 0.2 s response.
    # A slow but progressing encoder must not consume a 37.5 s time horizon.
    assert 3. < spent / hz < 12.
    assert info["orientation_error_rad"] == pytest.approx(0.)
    assert info["position_error_m"] == pytest.approx(start_z + .075 - m.rb.eef_pose()[1][2])
    assert info["position_error_m"] > .002


@pytest.mark.parametrize("hz", [15, 20])
def test_second_arrived_reading_on_last_tick_wins_and_one_late_does_not(hz):
    slow = plant(hz)
    assert rise(slow)[:2] == (False, "contact_timeout")
    limit = slow.rb.steps
    for late in (0, 1):
        # Cross the 2 mm arrival tolerance between ticks limit-2 and limit-1,
        # or one tick later. Arrival needs two consecutive qualifying samples.
        m = plant(hz, speed=(.075 - .002) * hz / (limit - 1.5 + late))
        result = rise(m)
        assert result[:2] == ((False, "contact_timeout") if late else (True, "arrived"))
        assert m.rb.steps == limit


def test_duration_tracks_calibrated_response_and_span_in_seconds():
    def duration(hz, tau, distance):
        m = plant(hz, tau=tau)
        assert rise(m, distance)[:2] == (False, "contact_timeout")
        return m.rb.steps / hz

    long = duration(15, .2, .075)
    assert long > duration(15, .2, .030)
    assert long > duration(15, .12, .075)
    # With the same drive response, resampling should not bind to a fixed
    # number of ticks. Allow quantization of the final two stable readings.
    assert long == pytest.approx(duration(20, .2, .075), abs=2 / 15)


@pytest.mark.parametrize("hz", [15, 20])
@pytest.mark.parametrize("left", [0, 7])
def test_contact_reserves_terminal_ticks_and_reports_residual(hz, left):
    m = plant(hz, left=left)
    ok, reason, info = rise(m)
    assert not ok and reason == "step_budget"
    assert m.rb.steps == left == info["max_steps"] == info["used_steps"]
    assert info["position_error_m"] == pytest.approx(.075 - left * .002 / hz)
    assert info["orientation_error_rad"] == pytest.approx(0.)


@pytest.mark.parametrize("hz", [15, 20])
def test_ordinary_stall_no_motion_and_slow_success(hz):
    stationary = plant(hz, speed=0.)
    assert rise(stationary)[:2] == (False, "segment_stall")
    assert stationary.rb.steps == stationary.stall_history - 1
    already_there = plant(hz, speed=0.)
    assert rise(already_there, 0.)[:2] == (True, "arrived")
    assert already_there.rb.steps == 1
    # A slower calibrated actuator can complete a whole motion below 5 mm/s,
    # including across the obsolete 80-step hint.
    slow = plant(hz, speed=.004, tau=1.25)
    assert rise(slow, .030)[:2] == (True, "arrived")
    assert slow.rb.steps > 80


@pytest.mark.parametrize("hz", [15, 20])
def test_wait_and_single_tick_escape_do_not_inherit_motion_deadline(hz):
    m = plant(hz)
    assert rise(m, escape=True)[:2] == (True, "step_cap")
    assert m.rb.steps == 1 and m.rb.step_ledger.receipts[0].phase == "escape"
    op = dict(skill="wait", max_steps=120, gripper="keep", profile="contact")
    assert m._contact(op, *m.rb.eef_pose(), None)[:2] == (True, "wait_elapsed")
    assert m.rb.steps == 121


@pytest.mark.parametrize("hz", [15, 20])
def test_rotation_contributes_to_timeout_and_reported_error(hz):
    translating, turning = plant(hz), plant(hz)
    assert rise(translating, .030)[:2] == (False, "contact_timeout")
    ok, reason, info = rise(turning, .030, turn=.48)
    assert not ok and reason == "contact_timeout"
    assert info["orientation_error_rad"] == pytest.approx(.48)
    assert turning.rb.steps > translating.rb.steps


@pytest.mark.parametrize("hz", [15, 20])
def test_remaining_budget_allows_arrival_but_never_overrides_the_last_postcheck(hz):
    for guarded in (False, True):
        m = plant(hz, speed=.001 * hz, left=8)
        if guarded:
            m.rb.step_post = lambda phase, cmd: ("obstacle_clearance", {"body": "palm"}) if m.rb.steps == 8 else None
        result = rise(m, .0085)
        assert result[:2] == ((False, "obstacle_clearance") if guarded else (True, "arrived"))
        assert m.rb.steps == 8
        assert m.rb.step_ledger.receipts[-1].post_status == ("obstacle_clearance" if guarded else "ok")


@pytest.mark.parametrize("hz", [15, 20])
def test_internal_retreat_is_separate_from_external_motion_budget(hz, monkeypatch):
    m = plant(hz, speed=.004)
    monkeypatch.setattr("reham.execution.servo.check_sweep", lambda *a, **k: None)
    m._review_retract = True
    assert rise(m, .030)[:2] == (True, "arrived")
    assert m.rb.steps > 80
    assert {r.phase for r in m.rb.step_ledger.receipts} == {"retreat"}


@pytest.mark.parametrize("hz", [15, 20])
def test_terminal_reserve_only_spendable_by_terminal_settle(hz):
    m = plant(hz, left=0)
    rb, gate = m.rb, m.rb.step_gate
    cmd = gate.pose(*rb.eef_pose(), rb.posture, -1.)
    for phase in ("contact", "brake", "terminal_settle"):
        tick = gate.commit_one(cmd, phase, q_pred=rb.q()[:7])
        assert tick.ok == (phase == "terminal_settle")
    assert rb.steps == rb.step_ledger.checked_terminal_steps() == 1
