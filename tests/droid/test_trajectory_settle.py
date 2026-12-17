"""Trajectory departures and endpoint convergence at the DROID transport boundary."""
from types import SimpleNamespace

import numpy as np
import pytest

from reham.robots.droid.droid_model import DroidControllerModel, DroidRobotModel
from reham.robots.droid.motion import Executor
from .contact_plant import P_A, WallPlant, make_robot, start_pose


@pytest.fixture(scope="module")
def drive():
    rm = DroidRobotModel()
    return rm, DroidControllerModel(rm), start_pose(rm, P_A)


def plan(rm, cm, q):
    R, p = rm.site_pose(rm.full_q(q))
    return SimpleNamespace(t=np.arange(len(q)) * cm.dt, R=R, p=p, q=q, tube=np.full(len(q), .008))


def test_wall_disturbs_midflight_and_still_triggers_tube_exit(drive):
    rm, cm, q0 = drive
    q1 = start_pose(rm, P_A - [0., 0., .05])
    timed = plan(rm, cm, np.linspace(q0, q1, 21))
    for wall_z in (None, .135):
        rb = make_robot(rm, WallPlant(rm, q0, wall_z=wall_z))
        result = Executor(rb, rm).run_timed(timed, cm)
        if wall_z is None:
            assert result.status == "done" and max(rb.env.peaks) == 0.
        else:
            assert result.status == "tube_exit" and max(rb.env.peaks) > 0.
            assert 0 < result.info["step"] < len(timed.t) - 1
            assert result.info["tracking_err"] > .008 and result.info["brake_state"] == "stopped"
            assert all(row.phase != "settle" and row.confirmed for row in rb.step_ledger.receipts)


def offset_endpoint(drive, offset=.02):
    """A constrained drive at rest about 9 mm off target with the default offset."""
    rm, cm, q0 = drive
    rb = make_robot(rm, WallPlant(rm, q0))
    rb.env.step = lambda action: (None, None, False, False, {})
    target = q0.copy()
    target[0] += offset
    return Executor(rb, rm), cm, plan(rm, cm, target[None])


def test_outside_tube_needs_three_consecutive_slow_observations(drive):
    ex, cm, timed = offset_endpoint(drive)
    rb = ex.robot

    def measured_speed():
        rb.env.data.joint_vel[0, 0] = .06 if rb.steps == 1 else 0.

    rb.after_step = measured_speed
    visits = []
    guard = SimpleNamespace(index_aware=True, preview=lambda q, k: visits.append(("preview", k)),
                            preview_fingers=lambda q, pred, grip, k, path: visits.append(("sweep", k)),
                            check=lambda q, k: visits.append(("measured", k)))
    result = ex.run_timed(timed, cm, guard=guard, max_extra=4)
    assert result.status == "done" and result.info["settled"]
    assert .008 < result.info["settle_err_max"] < .015 and result.info["ratio_max"] == 0.
    assert result.info["settle_geometry_checks"] == rb.steps == 4
    assert len(rb.step_ledger.receipts) == 4
    assert all(row.phase == "settle" and row.confirmed for row in rb.step_ledger.receipts)
    assert visits.count(("sweep", None)) == visits.count(("measured", None)) == 4
    assert visits.count(("preview", None)) > 4 and all(k is None for _, k in visits)


def test_static_error_outside_arrival_tolerance_times_out(drive):
    ex, cm, timed = offset_endpoint(drive, offset=.04)
    result = ex.run_timed(timed, cm, max_extra=3)
    assert result.status == "settle_timeout" and not result.info["settled"]
    assert result.steps == 3 and result.info["final_err"] > .015


def test_sustained_grasp_can_settle_by_encoder_window(drive):
    ex, cm, timed = offset_endpoint(drive, offset=.01)
    rb = ex.robot
    rb.env.data.joint_vel[0, 4] = .13
    result = ex.run_timed(timed, cm, grip=1., max_extra=3)
    assert result.status == "done" and result.info["settle_basis"] == "encoder_window"
    assert result.steps == 3 and all(r.confirmed for r in rb.step_ledger.receipts)
    assert "brake_state" not in result.info


@pytest.mark.parametrize("case", ["drifting", "fast", "open", "wrong_angle", "short_window"])
def test_encoder_window_cannot_mask_motion_or_bad_pose(drive, case):
    from reham.geometry import rot_z

    ex, cm, timed = offset_endpoint(drive, offset=.01)
    rb = ex.robot
    rb.env.data.joint_vel[0, 4] = .5 if case == "fast" else .13
    if case == "wrong_angle":
        timed.R[0] = rot_z(.12) @ timed.R[0]
    if case == "drifting":
        def slide():
            rb.env.data.joint_pos[0, 0] += .002
        rb.after_step = slide
    result = ex.run_timed(timed, cm, grip=-1. if case == "open" else 1.,
                          max_extra=2 if case == "short_window" else 3)
    assert result.status == "settle_timeout" and not result.info["settled"]


@pytest.mark.parametrize("blocker", ["payload", "finger", "self", "postcheck"])
def test_settle_remains_guarded_outside_terminal_tube(drive, blocker):
    ex, cm, timed = offset_endpoint(drive)
    rb = ex.robot
    visits = []

    def preview(q, k):
        visits.append(k)
        if blocker == "payload" and len(visits) == 2:
            # The interior of the native rollout is unsafe even if the endpoints are clear.
            return {"group": "payload"}

    guard = SimpleNamespace(index_aware=True, preview=preview,
                            preview_fingers=lambda *a, **kw: {"group": "finger"} if blocker == "finger" else None,
                            check=lambda q, k: {"group": "arm"} if blocker == "postcheck" else None)
    if blocker == "self":
        ex._gate(cm).motion = SimpleNamespace(
            self_guard=object(), _self_collision=lambda q: "robot_self_collision" if len(visits) == 2 else None)
    result = ex.run_timed(timed, cm, guard=guard)
    expected = {"self": "robot_self_collision"}
    assert result.status == expected.get(blocker, "guard_stop")
    assert result.info["brake_state"] == "stopped"
    assert rb.steps == len(rb.step_ledger.receipts) == int(blocker == "postcheck")
    if blocker == "payload":
        assert visits == [None, None] and result.info["group"] == "payload"
    if blocker == "postcheck":
        assert rb.step_ledger.receipts[0].post_status == "guard_stop"
