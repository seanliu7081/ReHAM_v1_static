"""Fixed-entry contact clearances, shared release state and the native 20 Hz gate."""
from types import SimpleNamespace

import numpy as np
import pytest

from reham.world.scene import FREE, OCC, NearField, SceneMap
from reham.robots.panda.step_gate import gate_for
from reham.robots.panda.servo import PandaServo
from .test_exec_guard_and_handoff import _audited_servo


def _field():
    scene = SceneMap([0, 0, 0], [.1, .1, .1], res=.01)
    scene.state[:] = FREE
    scene.cloud = np.array([[.001, .001, .001]])
    motion = PandaServo.__new__(PandaServo)
    motion.h = SimpleNamespace(scene=scene)
    checker = SimpleNamespace(near=NearField(lambda: scene, {}), free_near=None)
    return motion, checker


def _row(body, mm, threshold, point=None):
    if point is None:
        point = np.array([.01, .01, .02 + mm / 1000])
    return {body: (mm / 1000, point, threshold / 1000)}


@pytest.mark.parametrize("body,threshold", [("arm", 5), ("palm", 3), ("plane_arm", 8), ("plane_palm", 5)])
def test_group_threshold_does_not_ratchet(body, threshold):
    m, ck = _field()
    m.h.scene.table_z = .02
    entry = previous = _row(body, threshold + .1, threshold)
    for delta, should_stop in [(-.3, False), (-.7, True)]:
        measured = _row(body, threshold + delta, threshold)
        hit = m._contact_obstacle(ck, (), measured, entry, previous, measured[body][1])
        assert bool(hit) == should_stop
        previous = measured


def test_above_threshold_and_recovered_motion_can_still_approach():
    m, ck = _field()
    for body, threshold, distances in [("palm", 3, [5.1, 4.7, 4.3]),
                                      ("plane_arm", 8, [-1, 0, 4, 10, 9])]:
        entry = previous = _row(body, distances[0], threshold)
        for mm in distances[1:]:
            row = _row(body, mm, threshold)
            assert m._contact_obstacle(ck, (), row, entry, previous, row[body][1]) is None
            previous = row


def test_ordinary_contact_with_inward_coast_cannot_slide_below_entry():
    m, _ = _audited_servo()
    # The candidate arrests half of the inward drift each tick, but does not stop it.
    rb = m.rb
    m.h.scene.table_z = 0.
    m._contact_clearances = lambda ck, ex, q, finger: {
        **_row("palm", 40, 3), **_row("arm", 40, 5), **_row("plane_arm", q[0] * 1000, 8)}
    q0 = rb.q
    rb.q = lambda: np.r_[.004 - .0002 * rb.steps, q0()[1:]]
    def predict(q, posture):
        def trial(displacement):
            result = q[:7].copy()
            result[0] -= .0002 if np.linalg.norm(displacement) else .0004
            return result
        return trial
    m._contact_predictor = predict
    m.frames = (SimpleNamespace(step=0),)
    m._refresh = lambda: setattr(m, "frames", (SimpleNamespace(step=rb.steps),))
    ok, why, info = PandaServo._contact(m, dict(skill="move_to_pose"), np.eye(3),
                                        rb.eef_pose()[1] + [0., 0., .03], None)
    assert not ok and why == "obstacle_clearance"
    assert rb.steps == 2 and info["body"] == "plane_arm"


@pytest.mark.parametrize("phase", ["safe_wait", "terminal_settle", "dsl_wait"])
def test_wait_session_checks_static_drift_against_fixed_entry(phase):
    m, commands = _audited_servo()
    rb = m.rb
    m.h.scene.table_z = 0.
    q0 = rb.q
    rb.q = lambda: np.r_[.0081 - .0004 * rb.steps, q0()[1:]]
    m._contact_predictor = lambda q, posture: lambda disp: q[:7] - np.r_[.0004, np.zeros(6)]
    m._contact_clearances = lambda ck, ex, q, finger: _row("plane_arm", q[0] * 1000, 8)
    gate = gate_for(rb)
    gate.motion = m
    if phase == "dsl_wait":
        ok, why, info = m._contact(dict(skill="wait", max_steps=5), *rb.eef_pose(), None)
        assert not ok and why == "obstacle_clearance" and info["body"] == "plane_arm"
    else:
        assert gate.hold_one(phase).ok
        tick = gate.hold_one(phase)
        assert not tick.executed and tick.reason == "obstacle_clearance"
    assert rb.steps == len(commands) == 1


def test_inside_obstacle_only_actual_outward_displacement_can_be_admitted():
    m, ck = _field()
    scene = m.h.scene
    # The lower face starts closer; moving left exits across the side face.
    scene.state[2:8, 2:8, 2:8] = OCC
    entry = np.array([.025, .048, .024])
    outward, deeper = entry - [.002, 0, 0], entry + [0., 0., .002]
    def row(point):
        clearance = ck.near.distance(point[None], unknown=False)[0]
        assert clearance == 0.
        return _row("arm", clearance * 1000, 5, point)
    initial = row(entry)
    assert m._contact_obstacle(ck, (), row(outward), initial, initial, outward) is None
    assert m._contact_obstacle(ck, (), row(deeper), initial, initial, deeper)
