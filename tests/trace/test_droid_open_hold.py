"""A sustained open position target is a forecast, never a fixed-jaw exemption."""
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from reham.execution.finger import StaticFingerCover
from reham.execution.guard import StepGuard
from reham.execution.levels import ZONE, drive_limits
from reham.execution.steps import StepLedger, StepReceipt
from reham.execution.trace_body import hand_spheres
from reham.robots.droid.droid_sim import DroidSimRobot
from traceplan.contract import Timed
from test_kinematic_backend import make_droid
from test_trace_session import make_session


@pytest.fixture(scope="module")
def model():
    return make_droid()[0]


@pytest.fixture
def rb(model):
    robot = DroidSimRobot.__new__(DroidSimRobot)
    robot.model = model
    robot._arm_jidx, robot._finger_jidx = list(range(7)), 7
    robot._payload_attached = False
    robot.grip_cmd = -1.
    robot.steps = 3
    names = [*model.joint_names[:7], "finger_joint", "right_outer_knuckle_joint"]
    robot.robot = NS(joint_names=names, data=NS(joint_pos=np.r_[model.init_q7, 0., 0.][None], joint_vel=np.zeros((1, 9)),
                             joint_vel_limits=np.full((1, 8), 8.7266), joint_stiffness=np.full((1, 8), 5729.578),
                             joint_effort_limits=np.full((1, 8), 16.5)))
    robot.step_ledger = StepLedger([
        StepReceipt(i, None, None, None, "trajectory", (0.,)*8, executed=True, acknowledged=True,
                    post_status="ok", measured=tuple(robot.q())) for i in (1, 2, 3)])
    return robot


@pytest.mark.parametrize("fault", ["pending", "short", "refused", "reverse", "moving", "one_jaw", "close",
                                   "loaded", "velocity", "drive", "stale", "missing", "unconfirmed", "nan",
                                   "follower", "no_follower", "follower_rate"])
def test_unsupported_evidence_keeps_native_interval(rb, fault):
    row = rb.step_ledger.receipts[-2]
    q = rb.q()
    grip = -1.
    if fault == "pending":
        rb.step_ledger.pending = row
    elif fault == "short":
        rb.step_ledger.receipts.pop(0)
    elif fault == "refused":
        rb.last_step_refusal = dict(step=rb.steps)
    elif fault == "reverse":
        row.command = (0.,)*7 + (1.,)
    elif fault == "moving":
        row.phase = "gripper"
    elif fault == "one_jaw":
        row.measured = tuple(np.r_[q[:8], -.036])
    elif fault == "close":
        grip = 1.
    elif fault == "loaded":
        rb._payload_attached = True
    elif fault == "velocity":
        rb.robot.data.joint_vel[0, 7] = -.3
    elif fault == "follower":
        rb.robot.data.joint_pos[0, 8] = .1
    elif fault == "no_follower":
        rb.robot.joint_names.pop()
    elif fault == "follower_rate":
        rb.robot.data.joint_vel[0, 8] = .5
    elif fault == "drive":
        rb.robot.data.joint_stiffness[0, 7] = 30.
    elif fault == "stale":
        q[7] -= .00001
    elif fault == "missing":
        del rb.robot.data.joint_effort_limits
    elif fault == "unconfirmed":
        row.acknowledged = False
    elif fault == "nan":
        row.measured = tuple(np.r_[q[:8], np.nan])
    assert rb.open_hold(grip, q) is None


def build_guard(rb):
    tm = make_session()
    h = tm.h
    h.rm, h.rb, h.checker.pr = rb.model, rb, rb.model.points.radius
    tm.geometry = replace(tm.geometry, hand_spheres=hand_spheres)
    req = tm.request(h.snap, [], "approach", .04, None, np.array([0., 0., -1.]), False, "straight", grip=-1.)
    R, p = rb.eef_pose()
    timed = Timed(np.array([0., rb.dt_s]), np.tile(p, (2, 1)), np.tile(R, (2, 1, 1)),
                  np.tile(rb.q()[:7], (2, 1)), np.full(2, .01), np.zeros(2))
    ladder = drive_limits(rb.dt_s, tube0=.004, tube_k=.022, tube_w=.003)[0]
    h.snap.exact = lambda x, *args: np.full(len(x), .1)
    return req, StepGuard(h, h.snap, req, timed, ladder, ZONE)


def test_forecast_covers_all_swept_cells_and_requires_acknowledgements(rb):
    rb.step_ledger.receipts.clear()
    req, guard = build_guard(rb)
    hold = req._open_hold
    cover = StaticFingerCover(rb.model)
    cover._local(*hold.bounds)
    local, radii, _ = cover.fine
    plan = req.bodies.select("finger")
    for i in range(0, len(local), 1024):
        sl = slice(i, i + 1024)
        free = (plan.radii - cdist(local[sl], plan.centers)).max(axis=1)
        assert np.all(free >= radii[sl] + hold.padding - 1e-12)
    assert rb.open_hold(-1., rb.q()) is None
    assert guard.preview_fingers(rb.q(), rb.q()[:7], -1., 0) is None
    assert guard._finger_cover.key[1] < .015  # full two-way rate sweep at launch


@pytest.mark.parametrize("axis", ("motor", "follower"))
def test_postcheck_rejects_missed_open_hold_and_disables_reuse(rb, axis):
    req, guard = build_guard(rb)
    q = rb.q()
    assert req._open_hold == rb.open_hold(-1., q)
    assert guard.preview_fingers(q, q[:7], -1., 0) is None
    assert guard._finger_cover.key[1] == pytest.approx(.039)
    rb.steps += 1
    if axis == "motor":
        q[7] = .037
    else:
        rb.robot.data.joint_pos[0, 8] = .08
    assert guard.check_open_hold(q)["reason"] == "open_hold_prediction_missed"
    assert rb.open_hold(-1., rb.q(), forecast=True) is None


def test_measured_loading_or_brake_reverts_to_original_drive_range(rb):
    _, guard = build_guard(rb)
    q = rb.q()
    reference = guard.brake_reference(q)
    assert guard.preview_fingers(q, q[:7], -1., brake_reference=reference) is None
    assert guard._finger_cover.key[1] < .015
    guard._h.held = "part"
    assert guard.preview_fingers(q, q[:7], -1., 0) is None
    assert guard._finger_cover.key[1] < .015


@pytest.mark.parametrize("tube_exit", [False, True])
def test_failure_of_another_check_does_not_mask_missed_prediction(rb, tube_exit):
    from reham.execution.steps import issue_step
    from reham.robots.droid.motion import Executor, PositionGate

    _, guard = build_guard(rb)
    executor = Executor(rb, rb.model)
    rb.sensorless = True
    gate = PositionGate(rb)
    executor._gate = lambda _: gate
    rb.step_ledger.bind(gate)

    def issue(target, posture):
        def disturb():
            rb.robot.data.joint_pos[0, 8] = .08
            if tube_exit:
                rb.robot.data.joint_pos[0, 0] += .15
        issue_step(rb, np.r_[target, posture], disturb, "trajectory")

    rb.step_joints = issue
    cm = NS(joint_feedforward=lambda q, *args: q)
    detector_calls = []
    result = executor.run_timed(guard._timed, cm, guard=guard, settle=False,
                                detector=lambda *args: detector_calls.append(1))
    assert result.status == ("tube_exit" if tube_exit else "guard_stop")
    assert result.info["open_hold_missed"] and rb.open_hold_missed
    assert guard._expected_hold_step is None
    assert detector_calls == [1]
    assert result.steps == 1 and rb.step_ledger.receipts[-1].confirmed


@pytest.mark.parametrize("phase", ["contact", "brake", "hold", "safe_wait", "review_hold"])
def test_acknowledged_open_history_crosses_physical_handoff_only(rb, phase):
    a, b, c = rb.step_ledger.receipts
    a.segment, b.phase, c.phase = "approach", phase, "contact"
    b.queue, c.queue, c.segment = 1, 2, "touch"
    assert rb.open_hold(-1., rb.q()) is not None
    b.episode = 5
    assert rb.open_hold(-1., rb.q()) is None
    b.episode, b.step = None, 1
    assert rb.open_hold(-1., rb.q()) is None
    b.step, b.post_status = 2, "guard_stop"
    assert rb.open_hold(-1., rb.q()) is None
