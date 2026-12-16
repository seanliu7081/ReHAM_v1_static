"""Static hand, payload and jaw sweep checks.

The synthetic jaw has independently measured slides, a known closed stop, and two
2 mm pad samples. Neither a detector nor a simulator provides any grasp labels.
"""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution.held import HeldObjectPolicy
from reham.execution.motion import Attached, Checker
from reham.execution.payload import measured_gap
from reham.execution.recovery import RecoveryMotion
from reham.execution.review import ReviewMotion
from reham.execution.servo import ContactProgress
from reham.execution.transit import TransitPolicy
from reham.world.scene import FREE, ObjectModel, SceneMap


class Jaw:
    local_p = np.zeros((1, 3))
    points = NS(group=np.array([0, 1, 2, 2]), radius=np.full(4, .002), local=[np.zeros((4, 3))])

    def full_q(self, q, finger):
        arms = np.atleast_2d(q)[:, :7]
        slides = [finger, -finger] if np.isscalar(finger) else finger
        return np.column_stack([arms, np.broadcast_to(slides, (len(arms), 2))])

    def site_pose(self, q):
        return np.broadcast_to(np.eye(3), (len(q), 3, 3)), q[:, :3]

    def points_world(self, q, groups):
        q = np.atleast_2d(q)
        points = q[:, None, :3] + [[-.09, 0., .05], [0., 0., .06], [.002, 0., 0.], [-.002, 0., 0.]]
        points[:, 2:, 0] += q[:, 7:9]
        return points[:, np.isin(self.points.group, groups)]


class Hand(HeldObjectPolicy, ReviewMotion, RecoveryMotion, TransitPolicy):
    empty_stop_readings = 5
    thin_lift_m = .010
    gap_tolerance_m = .0005

    def __init__(self):
        self.events = []
        self.pose = np.eye(3), np.array([0., 0., .1])
        self.slides = np.array([.012, -.012])
        self.rb = rb = NS(steps=4, dt_s=.05, grip_cmd=1., eef_pose=lambda: self.pose,
                          q=lambda: np.r_[self.pose[1], np.zeros(4), self.slides],
                          finger_opening=lambda: self.slides[0] - self.slides[1],
                          measured_opening=lambda q, **kw: measured_gap(q, 0., **kw),
                          wrench=lambda: (np.zeros(3), np.zeros(3)), step_gate=NS(wait_baseline=None))
        rm = self._contact_model = Jaw()
        scene = SceneMap([-.15, -.08, .00], [.15, .08, .25], res=.005, table_z=0.)
        scene.state.fill(FREE)
        objects = {}
        self.h = h = NS(rb=rb, held=None, id_map={}, objects=objects, scene=scene, rm=rm, motion=self,
                        checker=Checker(rm, scene, objects), visual_table_z=0., table_z=0.,
                        gripper_geom=dict(pad_inner_open=.04, pad_y=.008, pad_z=(-.004, .004)),
                        _forget_free=lambda points: None,
                        log=lambda event, **kw: self.events.append((event, kw)))
        rb.finger_bounds = lambda grip, dt: (self.slides.copy(), self.slides.copy())
        self.bridge = NS(hand_to_site=np.eye(3))
        self._init_grasp()
        self._accept_gripper("close", "part", self.pose)
        self.material = local = np.array([[x, y, 0.] for x in np.linspace(-.012, .012, 9)
                                        for y in np.linspace(-.006, .006, 5)])
        obj = ObjectModel(1, "part", "part", "payload", 0., held=True)
        obj.set_points(self.pose[1] + local)
        self._bind_payload(obj, Attached(1, local, 0., local), rb.finger_opening())

    @staticmethod
    def _off_stop(gap):
        return .0005 < gap <= .002

    @staticmethod
    def _at_stop(gap):
        return gap <= .0005

    @staticmethod
    def transit_failure(reason, **kw):
        return RuntimeError(reason)

    def sample(self, gap):
        self.slides[:] = [.5 * gap, -.5 * gap]
        self.rb.steps += 1
        return self._gap_event(gap)


def test_aperture_loss_and_rise_report_to_controller():
    m = Hand()
    assert m.sample(.032) == "gap_rise"
    assert m.h.checker.attached is not None
    assert m.sample(.0002) == "grip_lost"
    assert m.h.held is m.h.checker.attached is None


def test_thin_hold_must_reach_the_closed_stop_for_consecutive_ticks():
    m = Hand()
    assert m.sample(.0015) is None
    assert m.sample(.0002) is None
    assert m.sample(.0015) is None
    for _ in range(m.empty_stop_readings - 1):
        assert m.sample(.0002) is None
        assert m.h.checker.attached is not None
    assert m.sample(.0002) == "grip_lost"
    assert m.h.checker.attached is m.h.held is None


@pytest.mark.parametrize("x, blocked", [(-.041, True), (0., False), (.041, True)])
def test_withdrawal_checks_both_jaws_between_clear_endpoints(x, blocked):
    from reham.execution.finger import check_sweep, static_fingers
    m = Hand()
    m._accept_gripper("open", None, m.pose)
    m.slides[:] = (.039, -.039)
    assert m.h.held is None and m._contact_checker().attached is None
    m.h.scene.add_surface(m.pose[1] + [[x, 0., .020]])
    q = m.rb.q()
    goal = q[:7].copy()
    goal[2] += .040
    def visit(volume, dt):
        return static_fingers(m._contact_checker(), *volume[1:])
    issue = check_sweep(m.h.rm, m.rb, q, goal, -1., m.rb.dt_s, visit)
    assert (issue is not None) == blocked


def test_wrist_force_jump_still_interrupts_when_the_aperture_widens():
    m = Hand()
    progress = ContactProgress(m, "move_relative", 1., m.pose[1], history=18)
    m.rb.steps += 1
    m.slides[:] = [.016, -.016]
    m.rb.wrench = lambda: (np.array([0., 0., 26.]), np.zeros(3))
    assert progress.feedback(None, None, None, None, *m.pose)[:2] == (False, "wrist_force_jump")
