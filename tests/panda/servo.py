"""Deterministic Cartesian Panda plant with optional force or obstacle injection."""
from collections import deque
from functools import partial
from reham.execution.payload import measured_gap
from types import SimpleNamespace

import numpy as np

from reham.robots.panda.servo import PandaServo


def jaw_encoder(offset=0.):
    return partial(measured_gap, pad_offset_m=offset)


class _TurboServo:
    """Measured Cartesian tracking lag with independent sampled clearance and wrist force."""
    def __init__(self, finger=.08, jump_at=None):
        self.position = np.array([0., 0., .01])
        self.posture = np.zeros(7)
        self.steps = 0
        self.finger = finger
        self.measured_opening = jaw_encoder()
        self.jump_at = jump_at
        self.commands = []

    def q(self):
        q = np.zeros(9)
        q[0], q[7], q[8] = self.position[2], .04, -.04
        return q

    def eef_pose(self):
        return np.eye(3), self.position.copy()

    def wrench(self):
        force = 26. if self.jump_at is not None and self.steps >= self.jump_at else 0.
        return np.array([force, 0., 0.]), np.zeros(3)

    def finger_opening(self):
        return self.finger

    def step(self, rotation, target, grip, posture):
        displacement = target - self.position
        self.commands.append((self.position[2], np.linalg.norm(displacement)))
        self.position += .25 * displacement
        self.steps += 1


def _turbo_servo(parts=(), finger=.08, wall=None, jump_at=None):
    m = PandaServo.__new__(PandaServo)
    rb = m.rb = _TurboServo(finger, jump_at)
    limits = np.tile([-2., 2.], (7, 1))
    m.h = SimpleNamespace(turbo_parts=set(parts), cm=SimpleNamespace(dt=.05), held=None,
                          scene=SimpleNamespace(table_z=0.), rm=SimpleNamespace(limits=limits))
    checker = SimpleNamespace(attached=None,
                              point_clearance=lambda xyz, exc, unknown: np.full(len(xyz), .3))
    m._contact_checker = lambda: checker
    m._contact_model = SimpleNamespace(points_world=lambda q, groups: rb.position.reshape(1, 1, 3),
                                       points=SimpleNamespace(group=np.array([2]), radius=np.zeros(1)))
    m.gripper_command, m.gap_floor, m._obstacle_stop = "open", None, None
    m.gaps = deque(maxlen=5)
    m._self_collision = lambda: None
    m._detach = lambda: setattr(m, "gap_floor", None)
    m.frames = ()
    m._refresh = lambda: setattr(m, "frames", (SimpleNamespace(step=rb.steps),))

    def predictor(q, posture):
        def predict(displacement):
            nxt = q[:7].copy()
            nxt[0] += displacement[2]
            return nxt
        return predict

    def clearance(ck, exc, q, finger):
        point = np.array([0., 0., q[0]])
        rows = {name: (.25, point, .005) for name in ("arm", "palm")}
        if wall is not None:
            rows["plane_arm"] = (wall - q[0], point, .008)
        return rows
    m._contact_predictor = predictor
    m._contact_clearances = clearance
    return m
