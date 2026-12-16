"""Native slide evidence at TRACE planning, launch, issue, acknowledgement and braking."""
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from reham.execution.guard import StepGuard
from reham.execution.levels import ZONE, drive_limits
from reham.execution.steps import StepLedger, issue_step
from reham.execution.trace_body import hand_spheres
from reham.robots.droid.motion import Executor
from traceplan.contract import EndCandidate, GROUPS, Timed
from test_kinematic_backend import make_droid, make_panda
from test_trace_session import make_session


@pytest.fixture(scope="module", params=[make_droid, make_panda])
def drive(request):
    rm, controller, arm = request.param()
    q = rm.full_q(arm)[0]
    changed = q.copy()
    changed[7:9] = (.03, -.03) if request.param is make_droid else (.03, -.04)
    return NS(rm=rm, q=q, dt=controller(rm).dt, changed=changed)


@pytest.mark.parametrize("drift", [.0001, .010])
def test_launch_uses_individual_encoders_even_with_same_mean_gap(drift):
    tm = make_session()
    q = np.r_[np.zeros(7), .022, -.028]
    tm.h.rb.q = lambda: q.copy()
    captured = []
    original = tm.geometry.hand_spheres

    def hand(rm, slides):
        captured.append(slides.copy())
        return original(rm, slides)

    tm.geometry = replace(tm.geometry, hand_spheres=hand)
    def disturb(*args):
        q[7:9] += drift

    tm.record_plan = disturb
    launched = tm.move([EndCandidate(*tm.h.rb.eef_pose())], "latched", finger=.04, single_request=True)
    tm.record_plan = lambda *args: None
    np.testing.assert_array_equal(captured[0], [[.022, -.028]])
    assert tm.h.requests[0].finger == pytest.approx(.025)
    assert bool(launched) == bool(tm.h.commands) == (drift < .001)
    if not launched:
        assert tm.h.last_move["status"] == "void_certificate"
    assert tm.move([EndCandidate(*tm.h.rb.eef_pose())], "retry")
    np.testing.assert_array_equal(captured[1], q[None, 7:9])


def fixture(drive, *, contact=False, middle=None, end=None):
    rm, dt = drive.rm, drive.dt
    state = drive.q.copy()
    R, p = rm.site_pose(state[None])
    hand = hand_spheres(rm, state[None, 7:9])
    initial = p[0] + hand.centers @ R[0].T
    at_risk = drive.changed if middle is None else middle
    actual = rm.points_world(at_risk[None], groups=(2,))[0]
    # Static obstacle touching a native point furthest from the baked hand.
    gap = (cdist(actual, initial) - hand.radii).min(axis=1)
    if end is not None:
        terminal = rm.points_world(end[None], groups=(2,))[0]
        distances = cdist(actual, terminal) - rm.points.radius[rm.points.group == 2]
        gap = np.minimum(gap, distances.min(axis=1))
    assert gap.max() > .005
    obstacle = actual[np.argmax(gap)]
    target = initial[np.argmax(np.where(hand.groups == GROUPS.index("finger"), hand.radii, 0.))]

    def exact(x, exclude, unknown):
        assert not unknown
        distance = np.linalg.norm(x - obstacle, axis=1)
        if contact and "part" not in exclude:
            distance = np.minimum(distance, np.linalg.norm(x - target, axis=1))
        return distance

    snap = NS(exact=exact, table_z=-.5, meta={})
    bounds = np.sort(np.stack((state[7:9], drive.changed[7:9])), axis=0)
    rb = NS(q=lambda: state.copy(), dt_s=dt, model=rm, finger_bounds=lambda *a: bounds.copy(),
            eef_pose=lambda: (R[0], p[0]), joint_vel=lambda: np.zeros(9), steps=0,
            step_ledger=StepLedger(), sensorless=True, grip_cmd=1.)
    h = NS(rb=rb, rm=rm, checker=NS(pr=rm.points.radius, attached=None))
    req = NS(start_q=state[:7].copy(), bodies=hand)
    timed = Timed(np.array([0., dt]), np.tile(p, (2, 1)), np.tile(R, (2, 1, 1)),
                  np.tile(state[:7], (2, 1)), np.full(2, .01), np.zeros(2))
    ladder = drive_limits(dt, tube0=.004, tube_k=.022, tube_w=.003)[0]
    guard = StepGuard(h, snap, req, timed, ladder, ZONE, contact="part" if contact else None)
    return NS(guard=guard, rb=rb, state=state, timed=timed, bounds=bounds, obstacle=obstacle)


@pytest.mark.parametrize("contact", [False, True])
def test_native_feedback_and_braking_keep_the_unrelated_obstacle(drive, contact):
    case = fixture(drive, contact=contact)
    g, q = case.guard, case.state
    assert g.check(q, 0) is None
    before = g.brake_reference(q)
    expected = "finger_except_part" if contact else "finger"
    for hit in (g.preview_fingers(q, q[:7], 1., 0),
                g.preview_fingers(q, q[:7], 1., brake_reference=before),
                g.check(drive.changed, 0), g.check(drive.changed, brake_reference=before)):
        assert hit["group"] == expected and hit["clearance"] < 0. < hit["need"]
    assert g.f8_stats["zone_steps"] == 2  # no preview or brake consumed a measured zone step
    # A latched motor and an unchanged near-contact pose remain legal.
    case.bounds[:] = q[7:9]
    assert g.preview_fingers(q, q[:7], 1., 0) is None


def test_same_arm_endpoints_cannot_hide_an_interior_excursion(drive):
    middle = drive.q.copy()
    middle[0] += .09
    case = fixture(drive, middle=middle)
    g, q = case.guard, case.state
    case.bounds[:] = q[7:9]
    assert g.preview_fingers(q, q[:7], 1., 0) is None
    path = np.vstack((np.linspace(q[:7], middle[:7], 20), np.linspace(middle[:7], q[:7], 20)))
    hit = g.preview_fingers(q, q[:7], 1., 0, path=path)
    assert hit["source"] == "native_finger_sweep" and hit["group"] == "finger"


def test_slide_sweep_blocks_an_interior_hit_between_two_clear_widths_and_requeries_scene(drive):
    middle = drive.q.copy()
    middle[7:9] = [.020, -.020]
    end = drive.q.copy()
    end[7:9] = [.002, -.002]
    case = fixture(drive, middle=middle, end=end)
    q, g = case.state, case.guard
    case.bounds[:] = np.sort(np.stack([q[7:9], end[7:9]]), axis=0)
    saved = case.obstacle.copy()
    case.obstacle[:] = 2.
    assert g.preview_fingers(q, q[:7], 1., 0) is None
    # The local cover remains reusable, but a newly observed obstacle must
    # affect both ordinary issue and any checked braking proposal.
    case.obstacle[:] = saved
    assert g.check(q, 0) is None and g.check(end, 0) is None
    assert g.check(middle, 0)["group"] == "finger"
    assert g.preview_fingers(q, q[:7], 1., 0)["group"] == "finger"
    assert g.preview_fingers(q, q[:7], 1., brake_reference=g.brake_reference(q))["group"] == "finger"


@pytest.mark.parametrize("when", ["pre", "ack", "clear"])
def test_executor_refuses_before_publication_or_accounts_for_an_unpredicted_jaw_motion(drive, when):
    case = fixture(drive)
    rb, state = case.rb, case.state
    if when != "pre":
        case.bounds[:] = state[7:9]

    def issue(target, posture):
        def apply():
            if when == "ack":
                state[:] = drive.changed
        issue_step(rb, np.r_[target, posture], apply, "trajectory")

    rb.step_joints = issue
    cm = NS(joint_feedforward=lambda q, *a: q)
    executor = Executor(rb, drive.rm)
    gate = executor._gate(cm)
    rb.step_ledger.bind(gate)
    executor._gate = lambda _: gate
    result = executor.run_timed(case.timed, cm, guard=case.guard, settle=False)
    assert result.steps == rb.steps == len(rb.step_ledger.receipts) == {"pre": 0, "ack": 1, "clear": 2}[when]
    if when == "clear":
        assert result.status == "done"
    else:
        assert result.status == "guard_stop" and result.info["group"] == "finger"
        if when == "pre":
            assert result.info["source"] == "native_finger_sweep"
        else:
            receipt, = rb.step_ledger.receipts
            assert receipt.post_status == "guard_stop"
            np.testing.assert_array_equal(receipt.measured, drive.changed)
