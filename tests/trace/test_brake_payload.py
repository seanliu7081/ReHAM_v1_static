"""An interrupted transit keeps the certified payload in its stationary hold checks."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution.guard import StepGuard
from reham.execution.levels import ZONE, drive_limits
from reham.execution.motion import Attached
from reham.execution.trace_body import payload_spheres
from reham.execution.steps import StepCommitGate, StepLedger, hardware_fault, issue_step
from reham.execution.trajectory import TimedExecutor
from traceplan.contract import Spheres


def fixture(table_z=.0, table_xy=None, point=(.080, 0., 0.)):
    state = np.zeros(9)
    origin = np.array([0., 0., .1])
    rm = NS(points=NS(group=np.array([0])), limits=np.tile([-1., 1.], (9,1)))
    rm.full_q = lambda q: np.atleast_2d(q)
    rm.site_pose = lambda q: (np.tile(np.eye(3), (len(q),1,1)), q[:, :3] + origin)
    rm.points_world = lambda q,groups: np.tile([[-.20,0.,.20]], (len(q),1,1))
    rb = NS(q=lambda: state.copy(), steps=0, step_ledger=StepLedger(), model=rm,
            eef_pose=lambda: (np.eye(3), state[:3] + origin))
    payload = Attached(1, np.array([point]), 0.)
    checker = NS(pr=np.array([.003]), attached=payload)
    h = NS(rm=rm, checker=checker, rb=rb)
    fingers = Spheres(np.array([[-.05,0.,.0]]), np.array([.008]), np.array([1]))
    req = NS(bodies=fingers + payload_spheres(payload), start_q=state[:7].copy())
    timed = NS(q=np.zeros((2,7)),R=np.tile(np.eye(3), (2,1,1)), p=np.tile(origin,(2,1)))
    snap = NS(exact=lambda x,*args: .100 - x[:,0], table_z=table_z, meta=dict(table_xy=table_xy))
    ladder = drive_limits(.05, tube0=.004, tube_k=.022, tube_w=.003)[0]
    return StepGuard(h, snap, req, timed, ladder, ZONE), h, state


def test_brake_keeps_the_launch_surface_after_the_payload_moves():
    guard, h, q = fixture()
    h.checker.attached.pts_site[0,0] = -.1
    before = guard.brake_reference(q)
    q[0] = .09
    hit = guard.check(q, brake_reference=before)
    assert hit["group"] == "payload" and "source" not in hit


@pytest.mark.parametrize("inside", [True, False])
def test_brake_table_limit_uses_finite_support(inside):
    x = .025 if inside else .08
    guard, h, q = fixture(table_xy=(.015,.035,-.01,.01), point=(x,0.,-.087))
    # The same 2 mm descent is too close only above the measured support.
    before = guard.brake_reference(q)
    q[2] = -.002
    hit = guard.check(q, brake_reference=before)
    if inside:
        assert hit["group"] == "plane_payload" and hit["need"] == pytest.approx(.003)
    else:
        assert hit is None


def test_brake_can_move_away_from_an_already_tight_new_return_but_never_into_it():
    guard, h, q = fixture()
    q[0] = .010
    ref = guard.brake_reference(q)
    q[0] = .009
    assert guard.check(q, brake_reference=ref) is None
    q[0] = .0101
    hit = guard.check(q, brake_reference=ref)
    assert hit["group"] == "payload" and hit["need"] == pytest.approx(.001)


@pytest.mark.parametrize("mode", ["valid", "interior", "measured"])
def test_hold_checks_each_substep_and_measurement_without_blocking_replans(mode):
    guard, h, state = fixture()
    velocity = np.r_[.06, np.zeros(6)]
    rb = h.rb
    rb.joint_vel = lambda: velocity.copy()

    class Gate(StepCommitGate):
        def _wire(self, cmd):
            return cmd

        def _send(self, cmd, phase):
            assert phase == "brake"
            np.testing.assert_array_equal(cmd, np.zeros(7))
            def apply():
                velocity[:] = 0.
                state[0] = .008 if mode == "measured" else .004
            issue_step(rb, cmd, apply, phase)

        def mark_stopped(self):
            assert not velocity.any()

    gate = Gate(rb)
    rb.step_ledger.bind(gate)

    class Brake(TimedExecutor):
        def _gate(self, cm):
            return gate

        def _goal(self, gate, R, p, q, grip):
            return q

        def _trajectory_preview(self, cm, cmd):
            path = np.tile(state[:7], (3, 1))
            path[1:, 0] = [.009 if mode == "interior" else .003, .004]
            return path, np.array([velocity, velocity * .5, velocity * 0])

    result = Brake(rb, h.rm)._stop(NS(), guard)
    assert result["brake_ticks"] == int(mode != "interior")
    if mode == "valid":
        assert result["brake_state"] == "stopped"
    else:
        assert result["brake_state"] == "interrupted"
        assert result["hold_detail"]["group"] == "payload"
        assert hardware_fault(rb) is None
        assert gate.commit_one(np.zeros(7), "brake", q_pred=np.zeros(7)).ok
