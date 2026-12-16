"""Grace for a pinned DROID transit start, including the self-clearance check."""
from types import SimpleNamespace

import numpy as np
import pytest
from traceplan import synthetic as S
from reham.robots.droid import config
from reham.execution import limit_pin
from reham.robots.droid.droid_model import DroidRobotModel
from reham.execution.guard import StepGuard
from traceplan.clearance import DEFAULT_TRACKING
from reham.robots.droid.levels import LADDER
from reham.robots.droid.motion import Executor

LIMITS = DroidRobotModel().limits[:7]
MID = np.array([0.0, 0.0, 0.0, -1.5, 0.0, 1.8, 0.0])


class Log(list):
    """h.log stand-in that keeps (event, fields)."""

    def __call__(self, event, **fields):
        self.append((event, fields))

    def of(self, event):
        return [fields for name, fields in self if name == event]


P9 = config.P_LIMIT_PIN_ESCAPE
J5 = 4
UPPER5 = float(LIMITS[J5, 1])
ZONE = 0.05
approx = pytest.approx
EVENTS = ("v9_f9_start_relief", "v9_f9_start_freed", "v9_f9_start_stop", "v9_f9_pin", "v9_f9_bias",
          "v9_f9_escalate", "v9_f9_freed", "v9_f9_hold", "v9_f9_released", "v9_f9_waiver", "v9_f9_gate_refused",
          "v9_f9_stop", "v9_f9_segment")


def f9_events(log):
    return [(name, f) for name, f in log if name.startswith("v9_f9_")]


def _pinned():
    q = MID.copy()
    q[J5] = UPPER5 + 0.0003                     # 0.3 mrad past its limit, as in the v8 deadlocks
    return q


# ---------------------------------------------------------------------------------------- StepGuard rig (PE-12)
class _JointRm:
    """rm stand-in with the DROID arm limits: the grip site is (q1, q2, 0.3) with orientation R_DOWN; the one arm point
    is far from everything."""
    limits = np.r_[LIMITS, [[-0.01, 0.05], [-0.05, 0.01]]]
    points = SimpleNamespace(group=np.array([0]))

    def full_q(self, Q, finger=None):
        return np.asarray(Q, float)

    def site_pose(self, Q):
        Q = np.atleast_2d(np.asarray(Q, float))
        return np.repeat(S.R_DOWN[None], len(Q), 0), np.c_[Q[:, 0], Q[:, 1], np.full(len(Q), 0.3)]

    def points_world(self, Q, groups=None, fk=None):
        return np.tile([5.0, 5.0, 5.0], (len(np.atleast_2d(Q)), 1, 1))


class _SelfStub:
    """self_check with distance(q, cap) -> .d from a function of the full reading (or a fixed value)."""

    def __init__(self, fn=0.025):
        self.fn, self.calls = fn, []

    def distance(self, q, cap=0.06):
        self.calls.append(np.asarray(q, float).copy())
        d = self.fn(np.asarray(q, float)) if callable(self.fn) else self.fn
        return SimpleNamespace(d=min(float(d), cap), pair=None)


def q9(q7, f=0.04):
    return np.r_[np.asarray(q7, float)[:7], f, -f]


def plan_of(Q):
    Q = np.asarray(Q, float)
    K = len(Q)
    P = np.c_[Q[:, 0], Q[:, 1], np.full(K, 0.3)]
    return SimpleNamespace(p=P, R=np.repeat(S.R_DOWN[None], K, 0), q=Q.copy(), t=np.arange(K) / 15.0,
                           tube=np.full(K, 0.004))


def guard_rig(q_start, Q, pin=P9, self_check=None, align=None):
    log = Log()
    h = SimpleNamespace(rm=_JointRm(), checker=SimpleNamespace(pr=np.array([0.01])),
                        rb=SimpleNamespace(q=lambda: q9(q_start), last_q_applied=q_start.copy()), log=log)
    timed = plan_of(Q)
    req = SimpleNamespace(bodies=S.default_hand(0.08), start_q=timed.q[0].copy(), request_id="0007_v3_transit")
    kw = {} if pin is None else {"pin": pin, "self_check": self_check or _SelfStub()}
    kw["align"] = align
    g = StepGuard(h, S.box_scene(boxes=[]), req, timed, LADDER, ZONE, **kw)
    return g, log


def pinned_plan(m0, K=8, step=0.02, j=J5):
    """A plan with joint j starting m0 from its upper limit and moving inward by `step` per sample; J1/J2 fixed (the
    grip site stays in the start zone)."""
    Q = np.tile(MID, (K, 1))
    Q[:, j] = LIMITS[j, 1] - m0 - step * np.arange(K)
    return Q


def at_margin(m, j=J5, base=MID):
    q = np.asarray(base, float).copy()
    q[j] = LIMITS[j, 1] - m
    return q


def v8_joint(g, q):
    """v8's StepGuard joint rule (guard.py 157-167 at 5f476d5), verbatim."""
    q = np.asarray(q, float)[:7]
    Rs, ps = g.rm.site_pose(g.rm.full_q(q[None]))
    near = [np.linalg.norm(ps[0] - e) < g.zone for e in g.ends]
    jgap = float(np.minimum(q - g.lim[:, 0], g.lim[:, 1] - q).min())
    jneed = g.cfg["joint_margin"]
    if near[0]:
        jneed = min(jneed, max(0.001, g.j0 - 0.001))
    if jgap < jneed:
        return {"group": "joint_limit", "clearance": float(jgap - jneed), "need": 0.0}
    return None


def _run_checks(g, states):
    return [g.check(q9(q)) for q in states]


def test_f9_stepguard_grace_type_a():
    """4: J5 starts 0.3 mrad past its limit (type a). Checks 1-4 at -0.3 mrad pass with 4 v9_f9_start_relief (v8 need
    1 mrad, floor -0.9 mrad, n 1-4); check 5 stops: joint 5, pinned_start, pin_reason grace_expired, v8's clearance and
    need. Under run_timed the F9 counter equals k + 1, with F8 (index-aware: check(q, k)) and without."""
    start = _pinned()
    g, log = guard_rig(start, pinned_plan(-0.0003))
    out = _run_checks(g, [start] * 5)
    assert out[:4] == [None] * 4
    stop = out[4]
    assert stop == {"group": "joint_limit", "clearance": approx(-0.0003 - 0.001), "need": 0.0, "joint": 5,
                    "pinned_start": True, "start_margin_rad": approx(-0.0003), "pin_reason": "grace_expired",
                    "grace_steps": 4}
    rel = log.of("v9_f9_start_relief")
    assert [e["n"] for e in rel] == [1, 2, 3, 4]
    assert all(e["joints"] == [5] and e["v8_need_rad"] == approx(0.001) and e["floor_rad"] == approx([-0.0009])
               and e["margin_rad"] == approx([-0.0003]) and e["decision"] == "allowed" and e["v8_would_stop"]
               and e["request_id"] == "0007_v3_transit" for e in rel)
    (st,) = log.of("v9_f9_start_stop")
    assert st["reason"] == "grace_expired" and st["n"] == 5 and st["joint"] == 5 and st["decision"] == "stopped"
    for align in (None, DEFAULT_TRACKING):
        Q = pinned_plan(-0.0003, K=7)
        g, log = guard_rig(start, Q, align=align)
        seen = []
        check = g.check

        def spy(q, k=None):
            out = check(q, k) if k is not None else check(q)
            seen.append((k, g.f9_n))
            return out

        g.check = spy
        hold = lambda n: np.r_[np.zeros(4), [UPPER5 + 0.0003 - Q[min(n + 1, len(Q) - 1), J5]], np.zeros(2)] \
            if n < 3 else np.zeros(7)
        bot = _Bot(Q[0], hold)
        res = Executor(bot, _JointRm()).run_timed(plan_of(Q), cm=SimpleNamespace(
            joint_feedforward=lambda q, qd, qdd: q), guard=g, settle=False)
        assert res.status == "done"
        assert [n for _, n in seen] == list(range(1, len(Q) + 1))
        if align is not None:
            assert [k for k, _ in seen] == list(range(len(Q)))
        assert [e["n"] for e in log.of("v9_f9_start_relief")] == [1, 2, 3]
        assert [e["n"] for e in log.of("v9_f9_start_freed")] == [4]


class _Bot:
    """Joint-PD robot whose joints follow the posture target plus a scripted offset (test_zone_guard_align's)."""
    sensorless = True

    def __init__(self, q0, offset=None):
        self.qv, self.steps, self.offset = np.r_[np.asarray(q0, float), 0.04, -0.04], 0, offset

    def step_joints(self, q_cmd, posture=None):
        self.qv[:7] = np.asarray(posture, float)[:7]
        if self.offset is not None:
            self.qv[:7] += self.offset(self.steps)
        self.steps += 1

    def q(self):
        return self.qv.copy()

    def eef_pose(self):
        return S.R_DOWN.copy(), np.r_[self.qv[:2], 0.3]

    def joint_vel(self):
        return np.zeros(9)


def test_f9_stepguard_grace_type_b_and_freed():
    """5: J5 starts 2.4 mrad from its limit (type b, the plan moves it inward: O1-eligible), lands at -0.2 mrad (v8 need
    1.4 mrad: relieved), frees to +6 mrad at check 3 (v9_f9_start_freed, v8_would_stop false); checks 4+ follow v8's
    rule and pass."""
    start = at_margin(0.0024)
    g, log = guard_rig(start, pinned_plan(0.0024))
    assert g.f9_P0.tolist() == [False] * 4 + [True, False, False] and g.f9_floor[J5] == approx(-0.0006)
    out = _run_checks(g, [at_margin(-0.0002), at_margin(-0.0002), at_margin(0.006), at_margin(0.03), at_margin(0.06)])
    assert out == [None] * 5
    assert [e["n"] for e in log.of("v9_f9_start_relief")] == [1, 2]
    assert log.of("v9_f9_start_relief")[0]["v8_need_rad"] == approx(0.0014)
    (fr,) = log.of("v9_f9_start_freed")
    assert fr["n"] == 3 and fr["joint"] == 5 and fr["margin_rad"] == approx(0.006) and fr["v8_would_stop"] is False
    assert fr["decision"] == "relieved" and fr["start_margin_rad"] == approx(0.0024)


def test_f9_stepguard_relief_only():
    """6: below its floor (-0.95 vs -0.9 mrad) a pinned joint stops (below_floor); a non-pinned-start joint (m0 30
    mrad) violating v8's need stops as v8 would (v8's fields plus the binding joint, no event); a start with every m0 >=
    10 mrad is v8's rule with no event; leaving the start zone during the grace stops (outside_start_zone)."""
    start = _pinned()
    g, log = guard_rig(start, pinned_plan(-0.0003))
    stop = g.check(q9(at_margin(-0.00095)))
    assert stop["pin_reason"] == "below_floor" and stop["joint"] == 5 and log.of("v9_f9_start_stop")[0]["n"] == 1
    q = MID.copy()
    q[5] = LIMITS[5, 1] - 0.03                  # J6 starts 30 mrad from its limit ...
    g, log = guard_rig(q, np.tile(q, (8, 1)))
    q_bad = q.copy()
    q_bad[5] = LIMITS[5, 1] - 0.0005            # ... and reads 0.5 mrad below v8's 1 mrad need
    stop = g.check(q9(q_bad))
    v8 = v8_joint(g, q_bad)
    assert {k: stop[k] for k in v8} == v8 and stop["joint"] == 6 and set(stop) == set(v8) | {"joint"}
    assert not log.of("v9_f9_start_stop") and not log.of("v9_f9_start_relief")
    far = at_margin(0.0163, j=6)                 # PutMugs 0005-like: every start margin >= 10 mrad
    g, log = guard_rig(far, pinned_plan(0.0163, j=6))
    for m in (0.016, 0.009, 0.0005):
        q = at_margin(m, j=6)
        out, v8 = g.check(q9(q)), v8_joint(g, q)
        assert (out is None) == (v8 is None) and (v8 is None or {k: out[k] for k in v8} == v8)
    assert not f9_events(log)
    g, log = guard_rig(start, pinned_plan(-0.0003))
    assert g.check(q9(start)) is None
    away = start.copy()
    away[0] += 0.06                              # the grip site 6 cm from the start: outside the 5 cm zone
    stop = g.check(q9(away))
    assert stop["pin_reason"] == "outside_start_zone" and stop["need"] == 0.0


def test_f9_type_b_requires_a_non_closing_plan():
    """23 (O1): a type-b start whose plan moves J5 2 mrad toward its limit within the grace horizon keeps v8's need
    (not a pinned start: v8's stop at k1 = 1, no F9 event); the census's seven type-b pinned starts (PE-12 census,
    f9_scratch/pe12_replay.json plan margins, mrad) are all eligible."""
    Q = pinned_plan(0.004, step=0.0)
    Q[1:, J5] = LIMITS[J5, 1] - 0.002          # the plan closes 2 mrad on J5 (> pin_slack 0.6 mrad)
    g, log = guard_rig(at_margin(0.004), Q)
    assert not g.f9_P0[J5]
    q = at_margin(-0.0002)
    stop = g.check(q9(q))
    assert {k: stop[k] for k in v8_joint(g, q)} == v8_joint(g, q) and "pinned_start" not in stop
    assert not f9_events(log)
    census = {"WoodSp 0019": [2.7, 5.3, 13.2, 26.0, 41.4, 56.9], "WoodSp 0023": [1.6, 2.1, 3.8, 6.6, 10.4, 14.4],
              "WoodSp 0029": [8.3, 10.2, 15.8, 25.2, 37.2, 49.3], "Smartphone 0040": [3.4, 5.1, 10.3, 18.9, 31.0, 45.5],
              "full WhiteMugs 0005": [5.7, 7.1, 11.4, 18.6, 27.7, 36.7],
              "T1 WhiteMugs 0045": [2.4, 3.8, 8.2, 15.6, 25.9, 38.6], "T1 WhiteMugs 0059": [2.4, 2.3, 2.3, 2.3, 2.3, 2.3]}
    for name, plan_mrad in census.items():
        Qc = np.tile(MID, (len(plan_mrad), 1))
        Qc[:, J5] = LIMITS[J5, 1] - 1e-3 * np.asarray(plan_mrad)
        m0 = np.full(7, 1.0)
        m0[J5] = 1e-3 * plan_mrad[0]
        assert limit_pin.o1_eligible(P9, m0, Qc, LIMITS)[J5], name

def test_f9_stepguard_grace_refuses_self_clearance_into_band():
    """7 (d), StepGuard grace: distance() reads 20 mm at the start and 12 mm at check 2 -> stop self_clearance
    (pinned_start, v9_f9_start_stop with both distances); a 12 -> 13 mm reading (escaping) is relieved."""
    start = _pinned()
    seq = iter([0.020, 0.0195, 0.012])
    g, log = guard_rig(start, pinned_plan(-0.0003), self_check=_SelfStub(lambda q: next(seq)))
    assert g.check(q9(start)) is None
    stop = g.check(q9(start))
    assert stop["pin_reason"] == "self_clearance" and stop["joint"] == 5
    (st,) = log.of("v9_f9_start_stop")
    assert st["self_distance_m"] == approx(0.012) and st["self_distance_start_m"] == approx(0.020) and st["n"] == 2
    seq2 = iter([0.012, 0.013, 0.0131])
    g, log = guard_rig(start, pinned_plan(-0.0003), self_check=_SelfStub(lambda q: next(seq2)))
    assert _run_checks(g, [start, start]) == [None, None] and len(log.of("v9_f9_start_relief")) == 2


@pytest.mark.parametrize("distances", [[np.nan, .025], [.025, np.nan]])
def test_start_grace_requires_both_finite_self_distances(distances):
    samples = iter(distances)
    start = _pinned()
    guard, log = guard_rig(start, pinned_plan(-.0003), self_check=_SelfStub(lambda q: next(samples)))
    assert guard.check(q9(start))["pin_reason"] == "self_clearance"
    assert not log.of("v9_f9_start_relief")

@pytest.mark.parametrize("evidence", ["measured", "missing", "nan", "no_gain", "invalid_gain"])
def test_trace_guard_uses_physical_evidence_for_pinned_start_on_both_drives(evidence):
    from reham.execution.servo import ContactDrive
    from reham.execution.trace import TraceSession
    from reham.robots.panda.tracemotion import TraceMotion as CartesianSession
    from reham.robots.droid.tracemotion import TraceMotion as JointSession

    assert CartesianSession.drive_guard is JointSession.drive_guard is TraceSession.drive_guard
    start = _pinned()
    target = start.copy()
    if evidence == "nan":
        target[J5] = np.nan
    rb = SimpleNamespace(q=lambda: q9(start), last_q_applied=None if evidence == "missing" else target)
    kp = {"no_gain": None, "invalid_gain": 0.}.get(evidence, 400.)
    drive = ContactDrive(gate=None, joint_kp=kp)
    sensor = _SelfStub()
    motion = SimpleNamespace(pin_calibration=P9, _contact_drive=lambda: drive, _contact_guard=lambda: sensor)
    h = SimpleNamespace(rm=_JointRm(), rb=rb, checker=SimpleNamespace(pr=np.array([.01])), motion=motion,
                        detector=SimpleNamespace(guard=lambda reason, hold_pinned: hold_pinned), log=Log())
    timed = plan_of(pinned_plan(-.0003))
    req = SimpleNamespace(bodies=S.default_hand(.08), start_q=timed.q[0].copy(), request_id="audit")
    for cls in (CartesianSession, JointSession):
        tm = cls.__new__(cls)
        tm.h, tm.geometry = h, SimpleNamespace(ladder=LADDER)
        guard, hold = tm.drive_guard(S.box_scene(boxes=[]), req, timed, None)
        assert guard.align is DEFAULT_TRACKING and guard.index_aware
        if evidence == "measured":
            assert guard.pin is P9 and hold[0][J5] and hold[1] == P9.pinned_rad
            assert guard.check(rb.q(), 0) is None
        else:
            assert guard.pin is None and hold is None
            assert guard.check(rb.q(), 0)["group"] == "joint_limit"

@pytest.mark.parametrize("invalid", [None, np.zeros(6), np.full(7, np.nan)])
def test_pinned_departure_cannot_keep_using_grace_after_drive_evidence_is_lost(invalid):
    start = _pinned()
    guard, log = guard_rig(start, pinned_plan(-.0003))
    assert guard.check(q9(start)) is None
    guard.f9_h.rb.last_q_applied = invalid
    assert guard.check(q9(start))["pin_reason"] == "drive_evidence"
    assert [e["n"] for e in log.of("v9_f9_start_relief")] == [1]
