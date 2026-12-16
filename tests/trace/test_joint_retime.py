"""Retiming limits cover motion, in-place turns and null-space changes."""
from types import SimpleNamespace

import numpy as np
import pytest

from traceplan.certify import certify
from traceplan.contract import ArmResult
from traceplan.retime import retime

LADDER = dict(tube0=.008, tube_k=.025, v_min=.05, tube_w=.006, w_min=.15)
LIMITS = dict(v_max=.40, a_max=.50, w_max=1.2, dt=1/15, v_slow=.05)
LIMITS_HOLDING = dict(LIMITS, v_max=.20, a_max=.25)
QD = np.array([2.175] * 4 + [2.61] * 3)


def cfg(limits=LIMITS, **extra):
    c = {k: LADDER[k] for k in ("tube0", "tube_k", "v_min", "tube_w", "w_min")}
    c.update({k: limits[k] for k in ("v_max", "a_max", "w_max", "dt", "v_slow")})
    c.update(extra)
    return c


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def straight_path(n=32, length=.30, sweep=6.0):
    p = np.c_[np.linspace(0., length, n), np.zeros(n), np.full(n, .3)]
    R = np.repeat(np.eye(3)[None], n, 0)
    q = np.zeros((n, 7))
    q[:, 0] = np.linspace(0., sweep, n)                           # a fast elbow-flip-like joint sweep
    return p, R, q, np.linspace(0., 1., n), np.ones(n)


def turn_in_place_path():
    """16 samples turning 1 rad about z in place (wrist turns 4 rad), then 16 samples translating 20 cm, then
    4 samples with pose fixed while joint 3 moves (a null-space posture change)."""
    a = np.r_[np.linspace(0., 1., 16), np.ones(20)]
    x = np.r_[np.zeros(16), np.linspace(0., .2, 17)[1:], np.full(4, .2)]
    p = np.c_[x, np.zeros(36), np.full(36, .3)]
    R = np.stack([rot_z(v) for v in a])
    q = np.zeros((36, 7))
    q[:16, 6] = np.linspace(0., 4.0, 16)
    q[16:, 6] = 4.0
    q[32:, 3] = np.linspace(0., .5, 4)
    return p, R, q, np.linspace(0., 1., 36), np.ones(36)


def joint_ratio(T):
    return float((np.abs(np.diff(T.q, axis=0)) / (T.t[1] - T.t[0]) / QD).max())


def test_f1_4_without_a_limit_the_retimer_is_v8():
    p, R, q, s, slack = straight_path()
    a, b = retime(p, R, q, s, slack, cfg()), retime(p, R, q, s, slack, cfg(qd_max=None))
    c = retime(p, R, q, s, slack, cfg(qd_max=(1e9,) * 7))        # a limit that never binds changes nothing
    for f in ("t", "p", "R", "q", "tube", "speed"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))
        np.testing.assert_array_equal(getattr(a, f), getattr(c, f))


@pytest.mark.parametrize("limits", [LIMITS, LIMITS_HOLDING])
def test_f1_4_caps_joint_speed_along_the_path(limits):
    p, R, q, s, slack = straight_path()
    free = retime(p, R, q, s, slack, cfg(limits))
    capped = retime(p, R, q, s, slack, cfg(limits, qd_max=tuple(QD)))
    assert joint_ratio(free) > 1.2
    assert joint_ratio(capped) <= 1 + 1e-9
    assert capped.t[-1] > free.t[-1]
    np.testing.assert_allclose(capped.p[-1], p[-1])
    np.testing.assert_allclose(capped.q[-1], q[-1])
    assert capped.speed.max() <= free.speed.max() + 1e-12


def test_f1_4_caps_turns_in_place_and_posture_changes():
    p, R, q, s, slack = turn_in_place_path()
    free = retime(p, R, q, s, slack, cfg())
    capped = retime(p, R, q, s, slack, cfg(qd_max=tuple(QD)))
    assert joint_ratio(free) > 1.5                               # the wrist outruns its limit; the posture jumps
    assert joint_ratio(capped) <= 1 + 1e-9
    np.testing.assert_allclose(capped.q[-1], q[-1])


def test_f1_4_certify_passes_the_request_limit():
    p, R, q, s, slack = straight_path()
    obj = SimpleNamespace(flags={}, dense_report=lambda th, n: {"rows": [], "slack": {"clear": slack}, "p": p, "R": R,
                                                                  "ts": s, "slow": np.zeros(len(p), bool)})
    arm = lambda R_, p_, s_, q_ref: ArmResult(True, q, clearance=np.ones(len(p)))   # noqa: E731
    cand = SimpleNamespace(src=None, q=None)
    req = SimpleNamespace(margins=LADDER, limits=LIMITS, start_q=np.zeros(7))
    ok, v8_cert = certify(obj, None, req, cand, arm, n=len(p))
    assert ok and joint_ratio(v8_cert["timed"]) > 1.2
    np.testing.assert_array_equal(v8_cert["timed"].t, retime(p, R, q, s, slack, cfg()).t)
    req.limits = {**LIMITS, "qd_max": tuple(QD)}
    ok, f1_cert = certify(obj, None, req, cand, arm, n=len(p))
    assert ok and joint_ratio(f1_cert["timed"]) <= 1 + 1e-9
