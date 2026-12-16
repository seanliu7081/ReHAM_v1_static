"""Adversarial end-of-tick inputs through both native wire formats."""
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution.servo import ContactDrive
from reham.execution.steps import ArmReview, StepCommitGate, StepLedger, StepPolicy, issue_step
from reham.geometry import mat_to_rotvec
from reham.robots.droid.droid_sim import JointGate
from reham.robots.droid.reham import ReHAMMotion
from reham.robots.panda.step_gate import StepCommitGate as OSCGate
from reham.robots.panda.servo import PandaServo


@pytest.fixture(params=[JointGate, OSCGate], ids=["position", "osc"])
def case(request):
    """Test the real native gates. Only the plant response and sensors are scripted."""
    predicted, measured = np.zeros(7), np.zeros(9)
    rb = NS(steps=0, grip_cmd=1., step_ledger=StepLedger(), payload_torque=np.zeros(7),
            q=lambda: np.zeros(9) if not rb.steps else measured.copy(),
            joint_vel=lambda: np.zeros(9), model=NS(limits=np.tile([-1., 1.], (7, 1))))
    gate = request.param(rb)
    rb.step_ledger.bind(gate)
    if request.param is JointGate:
        calibration = ReHAMMotion.self_calibration
        rb.actuator_target = lambda q, load: q
        gate.cm = NS(predict_joint_step=lambda *args: (predicted.copy(), np.zeros(7)))
        cmd = gate.joints(np.zeros(7))
        rb._step_action = lambda wire, phase: issue_step(rb, wire, lambda: None, phase)
    else:
        calibration = PandaServo.self_calibration
        cmd = gate.pose(np.eye(3), np.zeros(3), np.zeros(7), 1.)
        def execute(R, p, grip, posture):
            issue_step(rb, np.r_[p, mat_to_rotvec(R), grip], lambda: None, rb._step_ticket["phase"])
        rb.step = execute
    sensor = NS(distance=lambda q, cap: NS(d=.02))
    gate.motion = NS(self_guard=sensor, self_calibration=calibration,
                     _contact_drive=lambda: ContactDrive(gate, joint_kp=400.))
    assert JointGate._arm_check is OSCGate._arm_check is StepCommitGate._arm_check
    assert ReHAMMotion._self_collision is PandaServo._self_collision
    return NS(rb=rb, gate=gate, sensor=sensor, calibration=calibration, predicted=predicted, measured=measured,
              commit=lambda phase, **kwargs: gate.commit_one(cmd, phase, q_pred=predicted, **kwargs))


def test_gate_timing_separates_admission_and_postcheck_from_host_latency(case, monkeypatch):
    timing = case.rb.step_ledger.gate_timing_ms
    assert timing() == {"samples": 0}
    assert not case.commit("contact", pre=lambda q: ("refused", {})).executed
    assert timing() == {"samples": 0}
    times = iter([0, 2, 9, 12, 20, 26, 31, 32])
    monkeypatch.setattr("reham.execution.steps.perf_counter_ns", lambda: next(times) * 1_000_000)
    assert case.commit("contact").ok
    assert case.commit("contact", post=lambda: ("observed_stop", {})).executed
    # Both actions have complete receipts. Sum per tick before taking percentiles.
    assert timing() == dict(samples=2, admission=dict(p50=4., p95=5.8), transport=dict(p50=6., p95=6.9),
                            postcheck=dict(p50=2., p95=2.9), checks=dict(p50=6., p95=6.9),
                            total=dict(p50=12., p95=12.))


def test_temporary_posture_restored_through_the_native_drive_with_no_new_command(case):
    from reham.execution.servo import ServoStep, run_servo

    rb, gate = case.rb, case.gate
    updates = []
    rb.ctrl = NS(update_initial_joints=updates.append)
    rb.eef_pose = lambda: (np.eye(3), np.zeros(3))
    home = rb.posture = np.full(7, .01)
    cmd = (gate.joints(np.zeros(7)) if isinstance(gate, JointGate)
           else gate.pose(np.eye(3), np.zeros(3), np.zeros(7), 1.))
    motion = NS(rb=rb, h=NS(cm=NS(dt=.05)))
    step = ServoStep(cmd, case.predicted, lambda: None, restore=home)
    ok, _, _ = run_servo(motion, gate, dict(skill="move_relative"), None, lambda _: step, step_cap=1)
    assert ok and rb.posture is home
    assert rb.steps == len(rb.step_ledger.receipts) == 1
    assert len(updates) == int(isinstance(gate, OSCGate))
    if updates:
        assert updates[0] is home


@pytest.mark.parametrize("phase", list(StepPolicy))
@pytest.mark.parametrize("expires", ["before", "during"])
def test_wall_limit_stops_new_commands_but_still_checks_braking_and_terminal_ticks(case, phase, expires):
    from reham.agent.budget import EpisodeBudget

    clock = NS(elapsed_s=1. if expires == "before" else 0.)
    h = NS(max_wall_s=1., elapsed=lambda: clock.elapsed_s)
    case.gate.budget = EpisodeBudget(h, .05)
    prechecks = []

    def preview(predicted):
        prechecks.append(predicted)
        clock.elapsed_s = 1.

    tick = case.commit(phase, pre=preview)
    allowed = phase in (StepPolicy.brake, StepPolicy.terminal_settle)
    assert len(prechecks) == int(allowed or expires == "during")
    assert tick.ok is tick.executed is allowed
    assert len(case.rb.step_ledger.receipts) == case.rb.steps == int(allowed)
    if allowed:
        assert case.rb.step_ledger.receipts[0].post_status == "ok"
    else:
        assert tick.reason == "timeout"


@pytest.mark.parametrize("phase", list(StepPolicy))
@pytest.mark.parametrize("executed", [False, True], ids=["prediction", "measured"])
def test_hard_stop_applies_to_every_phase(case, phase, executed):
    # A successful segment hook on its own has no authority to relax the common floor.
    (case.measured if executed else case.predicted)[5] = -.9993
    result = case.commit(phase, pre=lambda predicted: None, post=lambda: None)
    assert result.executed is executed and result.reason == "joint_limit"
    assert result.detail["joint"] == 6 and result.detail["margin_rad"] == pytest.approx(.0007)
    assert len(case.rb.step_ledger.receipts) == case.rb.steps == int(executed)
    assert case.rb.step_ledger.checked_terminal_steps() == 0
    if executed:
        row, = case.rb.step_ledger.receipts
        assert row.post_status == "joint_limit" and row.acknowledged
        np.testing.assert_array_equal(row.measured, case.measured)


@pytest.mark.parametrize("executed", [False, True], ids=["prediction", "measured"])
@pytest.mark.parametrize("phase", ["terminal_settle", "safe_wait", "trajectory", "gripper", "brake"])
def test_native_self_distance_is_checked_before_submission_and_after_ack(case, phase, executed):
    at = []
    def distance(q, cap):
        at.append(tuple(q))
        return NS(d=case.calibration.band_m - .0001 if bool(case.rb.steps) == executed else cap)
    case.sensor.distance = distance
    case.measured[7:] = [.015, -.021]
    result = case.commit(phase)
    assert result.executed is executed and result.reason == "robot_self_collision"
    assert result.detail["floor_m"] == case.calibration.band_m
    assert len(at) == 1 + int(executed)
    np.testing.assert_array_equal(at[-1], case.measured if executed else np.zeros(9))


@pytest.mark.parametrize("variation", ["ok", "missing_post", "second_joint", "past_hard", "no_target", "wrong_step",
                                        "wrong_q", "other_robot", "terminal", "brake"])
def test_scoped_departure_grace_is_never_a_segment_wide_bypass(case, variation):
    case.predicted[4] = case.measured[4] = .9998
    case.rb.last_q_applied = np.zeros(7) if variation != "no_target" else None
    if variation == "second_joint":
        case.predicted[5] = .9997
    if variation == "past_hard":
        case.rb.hard_limits = case.rb.model.limits.copy()
        case.predicted[4] = 1.0001
    phase = {"terminal": "terminal_settle", "brake": "brake"}.get(variation, "trajectory")

    def pre(q):
        review = ArmReview.checked(case.rb, phase, q, predicted=True, joints=(4,))
        changes = {"wrong_q": dict(q=tuple(np.zeros(7))), "wrong_step": dict(step=3),
                   "other_robot": dict(robot=NS())}
        return replace(review, **changes.get(variation, {}))

    def post():
        if variation != "missing_post":
            return ArmReview.checked(case.rb, phase, case.measured, predicted=False, joints=(4,))

    result = case.commit(phase, pre=pre, post=post)
    assert result.executed == (variation in ("ok", "missing_post"))
    assert case.rb.steps == len(case.rb.step_ledger.receipts) == int(result.executed)
    if variation == "ok":
        assert result.ok
    elif variation in ("second_joint", "past_hard", "no_target", "missing_post"):
        assert result.reason == "joint_limit"
        assert result.detail["joint"] == (6 if variation == "second_joint" else 5)
    else:
        assert result.reason == "stale_step_prediction"


def test_invalid_measurement_cannot_become_a_successful_terminal_hold(case, tmp_path):
    case.measured[1] = np.nan
    result = case.commit("terminal_settle")
    assert result.executed and result.reason == "invalid_joint_measurement"
    row, = case.rb.step_ledger.receipts
    assert row.measured is None and row.post_status == result.reason
    assert case.rb.step_ledger.checked_terminal_steps() == 0
    case.rb.step_ledger.save(tmp_path / "steps.jsonl")


def test_active_f7_floor_can_neither_cross_the_signed_band_nor_leak_to_hold(case):
    def approved(q):
        return ArmReview.checked(case.rb, "contact", q, predicted=True, active_self=True)
    def observed():
        return ArmReview.checked(case.rb, "contact", case.measured, predicted=False, active_self=True)
    limit = min(case.calibration.floor_m, case.calibration.band_m)
    case.sensor.distance = lambda q, cap: NS(d=limit - .00001)
    failed = case.commit("contact", pre=approved, post=observed)
    assert failed.reason == "robot_self_collision" and not failed.executed
    case.sensor.distance = lambda q, cap: NS(d=limit)
    assert case.commit("contact", pre=approved, post=observed).ok
    case.sensor.distance = lambda q, cap: NS(d=case.calibration.band_m - .0001)
    refused = case.commit("terminal_settle")
    assert refused.reason == "robot_self_collision" and not refused.executed
    assert case.rb.steps == 1
