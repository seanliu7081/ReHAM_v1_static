"""v9 F8 zone_guard_align (PLAN rev 2 step 2; F8_DESIGN.md sections 2 and 5; DECISIONS D3-D5, D21). CPU only, analytic
scenes (traceplan.synthetic.box_scene, exact SDF), no simulator, no model calls.

Three parts, one switch:
- F8.1 (PE-11): inside a start/end zone StepGuard's need follows the certified plan near the current path index,
  need = min(Zc, max(P - a, Zc - b)) with P = min of the plan's clearance over samples k1-1..k1+1 (F8_DESIGN 2.2
  exactly: the positive-anchor floor of physics m8 is disabled by default, DECISIONS D46, and acts only with an explicit
  value); run_timed passes k only to index-aware guards;
- F8.2 (PE-14): look_rule skips the held entity, carried by the request meta key look_exclude_held;
- F8.3 (D5, D21): the arm end floor on the destination only, in make_arm_check and in StepGuard's arm Zc, with D21's
  out-of-map rule (an arm point deeper outside the map box than the start's deepest + 5 mm keeps v8's need).

"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from reham.robots.droid import config
from reham.robots.droid import tracemotion as TM
from reham.execution.trace_arm import _zone_need
from reham.execution.guard import StepGuard
from traceplan.clearance import DEFAULT_TRACKING
from reham.robots.droid.levels import LADDER
from reham.robots.droid.motion import Executor
from traceplan import synthetic as S
from traceplan.contract import GROUPS
from traceplan.diagnose import look_rule, nearest_entity
from traceplan.service import _Plan

P8 = DEFAULT_TRACKING
A, B = P8.tracking_allowance_m, P8.max_relax_m
ZONE = 0.05
HAND = S.default_hand(0.08)
FINGER = HAND.groups == GROUPS.index("finger")
GUARD_ARM = LADDER["guard"]["arm"]
FAR = np.array([5.0, 5.0, 5.0])
approx = pytest.approx


# ============================================================================================ rigs
class _PointArm:
    """rm stand-in (test_trace_end_zone_and_arm_slack's, with a movable arm point): q[:3] is the grip-site position
    (orientation R_DOWN), q[3:6] the one arm point (FAR: far from everything)."""
    limits = np.tile([-10.0, 10.0], (9, 1))
    points = SimpleNamespace(group=np.array([0]))

    def full_q(self, Q, finger=None):
        return np.asarray(Q, float)

    def site_pose(self, Q):
        Q = np.asarray(Q, float)
        return np.repeat(S.R_DOWN[None], len(Q), 0), Q[:, :3].copy()

    def points_world(self, Q, groups=None, fk=None):
        return np.atleast_2d(np.asarray(Q, float))[:, None, 3:6].copy()


def qv(p, arm=FAR):
    return np.r_[np.asarray(p, float), np.asarray(arm, float), 0.0]


def timed_of(P, arm=None):
    P = np.asarray(P, float)
    K = len(P)
    arm = np.repeat(FAR[None], K, 0) if arm is None else np.asarray(arm, float)
    return SimpleNamespace(p=P, R=np.repeat(S.R_DOWN[None], K, 0), q=np.c_[P, arm, np.zeros(K)],
                           t=np.arange(K) / 15.0, tube=np.full(K, 0.004))


def make_guard(snap, timed, align=P8, contact=None, start_q=None):
    h = SimpleNamespace(rm=_PointArm(), checker=SimpleNamespace(pr=np.array([0.01])),
                        rb=SimpleNamespace(q=lambda: np.zeros(9)))
    req = SimpleNamespace(bodies=HAND, start_q=(timed.q[0] if start_q is None else start_q).copy())
    return StepGuard(h, snap, req, timed, LADDER, ZONE, contact=contact, align=align)


def v8_check(g, q):
    """StepGuard.check of v8 (5f476d5, guard.py 157-181), verbatim: the reference for the off path."""
    q = np.asarray(q, float)[:7]
    Rs, ps = g.rm.site_pose(g.rm.full_q(q[None]))
    near = [np.linalg.norm(ps[0] - e) < g.zone for e in g.ends]
    jgap = float(np.minimum(q - g.lim[:, 0], g.lim[:, 1] - q).min())
    jneed = g.cfg["joint_margin"]
    if near[0]:
        jneed = min(jneed, max(0.001, g.j0 - 0.001))
    if jgap < jneed:
        return {"group": "joint_limit", "clearance": float(jgap - jneed), "need": 0.0}
    cur = g._clear(Rs[0], ps[0], q)
    for n, (cs, zs) in cur.items():
        gg = g.base.get(n, n)
        for val, need, j in ((cs, g.guard[gg], 0), (zs, g.plane[gg], 1)):
            if near[0]:
                need = min(need, g.at_ends[0][n][j] - 0.001)
            if near[1]:
                if n == "arm":
                    need = (g.guard[n], g.plane[n])[j]
                else:
                    need = min(need, g.at_ends[1][n][j] - 0.001)
            if val < need:
                return {"group": n if j == 0 else "plane_" + n, "clearance": float(val), "need": float(need)}
    return None


def capture_needs(g):
    """Wrap a guard's F8 contract: every evaluated (check, need_v8, Zc, need, anchor, P) goes to the returned list."""
    seen, cur = [], {}
    chk, con = g._f8_check, g._f8_contract

    def wrap_check(n, j, val, need_v8, *a):
        cur["nj"], cur["v8"], cur["val"] = (n, j), need_v8, val
        return chk(n, j, val, need_v8, *a)

    def wrap_con(zc, p_win, anchor):
        out = con(zc, p_win, anchor)
        seen.append(SimpleNamespace(nj=cur["nj"], need_v8=cur["v8"], zc=zc, need=out[0], anchor=anchor, P=p_win,
                                    clamped=out[2], val=cur["val"]))
        return out

    g._f8_check, g._f8_contract = wrap_check, wrap_con
    return seen


# Rig A: the hand over a flat block; vertical offsets of the grip site change the finger clearance 1:1
BLOCK = {"id": "block", "center": [0.45, 0.0, 0.05], "half": [0.25, 0.2, 0.05]}          # top face z = 0.10
X0, DX, Z0 = 0.30, 0.01, 0.12


@pytest.fixture(scope="module")
def block():
    return S.box_scene(boxes=[BLOCK])


def finger_c(snap, p):
    X = np.asarray(p, float) + HAND.centers[FINGER] @ S.R_DOWN.T
    return float((snap.exact(X, (), False) - HAND.radii[FINGER]).min())


def at_clear(snap, x, c):
    """Grip site above the block at x whose finger scene clearance is c."""
    return np.array([x, 0.0, Z0 + c - finger_c(snap, (x, 0.0, Z0))])


def block_path(snap, cs):
    return np.array([at_clear(snap, X0 + i * DX, c) for i, c in enumerate(cs)])


# Rig B: one arm point beside a wall (its -y face at y = 0.28); the hand high above everything
WALL = {"id": "wall", "center": [0.45, 0.30, 0.15], "half": [0.2, 0.02, 0.15]}


def arm_at(c, x=0.45, z=0.2):
    """An arm point whose clearance (pr 10 mm) to WALL is c."""
    return np.array([x, 0.28 - 0.01 - c, z])


def short_site_path(K=6, x0=0.40, y=0.0):
    return np.array([[x0 + 0.008 * i, y, 0.45] for i in range(K)])           # 4 cm: start and end zones overlap


# ======================================================================================= 1-8: StepGuard (F8.1)
def test_f8_off_step_guard_is_v8(block):
    """1: align=None is v8: check(q) and check(q, k) return v8's exact dicts (verbatim reference) on a grid of poses in
    the start zone, the end zone, both and mid-path; the guard is not index-aware and holds no F8 state."""
    long_ = timed_of(block_path(block, [0.002] + [0.006] * 29 + [0.001]))
    short = timed_of(block_path(block, [0.002, 0.001, 0.0, 0.002, 0.003]))
    seen = {"start": 0, "end": 0, "both": 0, "mid": 0}
    stops = 0
    for timed in (long_, short):
        g = make_guard(block, timed, align=None)
        assert g.index_aware is False and g.align is None and not hasattr(g, "f8_events")
        K = len(timed.p)
        for i in range(K):
            for dz in (-0.004, -0.0015, 0.0, 0.003):
                q = qv(timed.p[i] + [0.0, 0.0, dz])
                ref = v8_check(g, q)
                assert g.check(q) == ref and g.check(q, i) == ref and g.check(q, k=max(i - 1, 0)) == ref
                stops += ref is not None
                near = [np.linalg.norm(q[:3] - e) < ZONE for e in g.ends]
                seen["both" if all(near) else "start" if near[0] else "end" if near[1] else "mid"] += 1
    assert min(seen.values()) > 0 and stops > 10


# Start anchors of tests 2 and 3 (replays/f8/fixpass/test1_band.py's cases): c <= 0; 0 < c < 4 mm, where an enabled
# positive-anchor floor would bind (it is disabled by default, DECISIONS D46); c >= 4 mm
C0_CASES = (-0.002, -0.0005, 0.0001, 0.0005, 0.001, 0.002, 0.0029, 0.0031, 0.0039, 0.0041, 0.006)


@pytest.mark.parametrize("c0", C0_CASES)
def test_certified_floor_sample_with_1_and_2_mm_tracking_error_passes(block, c0):
    """2 (the user's test 1): plan sample i = 2 lies in the start zone at TRACE's in-zone floor c_start - 3 mm; the
    measured state is sample i 1.0, 1.5 and 2.0 mm deeper (2 mm minus 1 nm: the tie need = P - a is exact in
    arithmetic) with k = i - 1. v8 stops (need min(guard, c_start - 1 mm)); F8 lets it pass and records the relief.
    Anchors c_start from -2 to +6 mm, including 0 < c_start < 4 mm (DECISIONS D46: no positive-anchor floor by default,
    so the need is P - a and nothing is clamped at any anchor)."""
    cs = [c0, c0, c0 - 0.003, c0, c0] + [0.02] * 26
    timed = timed_of(block_path(block, cs))
    i = 2
    for depth in (0.001, 0.0015, 0.002 - 1e-9):
        q = qv(timed.p[i] - [0.0, 0.0, depth])
        stop = make_guard(block, timed, align=None).check(q)
        assert stop is not None and stop["group"] == "finger"
        assert stop["need"] == approx(min(LADDER["guard"]["finger"], c0 - 0.001))
        g = make_guard(block, timed)
        assert g.check(q, i - 1) is None, depth
        (rel,) = [r for r in g.f8_events if r["check"] == "finger"]
        assert rel["kind"] == "relief" and (rel["k"], rel["k1"], rel["zone"]) == (i - 1, i, "start")
        assert rel["plan_clearance"] == approx(c0 - 0.003, abs=1e-9) and rel["plan_index"] == i
        assert rel["need"] == approx(c0 - 0.003 - A, abs=1e-9) and rel["clearance"] == approx(c0 - 0.003 - depth)
        assert rel["anchor_c"] == approx(c0, abs=1e-9) and rel["anchor_clamped"] is False
        assert g.f8_stats["relieved_steps"] == 1 and g.f8_stats["zone_steps"] == 1


@pytest.mark.parametrize("c0", C0_CASES)
def test_divergence_below_plan_minus_allowance_stops(block, c0):
    """3 (the user's test 2), at test 2's anchors: 2.5 mm deeper than the plan sample stops with need = P - a, and the
    stop carries zone, need_v8, plan_clearance and allowance (the same numbers in a zone_stop record); with the plan
    window 5 mm above the start, a step 1.5 mm below the start stops at v8's need (Zc binds)."""
    cs = [c0, c0, c0 - 0.003, c0, c0] + [0.02] * 26
    timed = timed_of(block_path(block, cs))
    g = make_guard(block, timed)
    stop = g.check(qv(timed.p[2] - [0.0, 0.0, 0.0025]), 1)
    assert stop["group"] == "finger" and stop["zone"] == "start" and stop["allowance"] == A
    assert stop["need"] == approx(c0 - 0.003 - A, abs=1e-9) and stop["clearance"] == approx(c0 - 0.0055, abs=1e-9)
    assert stop["plan_clearance"] == approx(c0 - 0.003, abs=1e-9)
    assert stop["need_v8"] == approx(min(LADDER["guard"]["finger"], c0 - 0.001))
    rec = g.f8_events[-1]
    assert rec["kind"] == "zone_stop" and {k: rec[k] for k in stop if k != "group"} == \
        {k: v for k, v in stop.items() if k != "group"} and rec["check"] == "finger"
    cs2 = [c0] + [c0 + 0.005] * 4 + [0.02] * 26
    timed2 = timed_of(block_path(block, cs2))
    stop = make_guard(block, timed2).check(qv(at_clear(block, timed2.p[2][0], c0 - 0.0015)), 1)
    assert stop["need"] == approx(stop["need_v8"]) and stop["need"] == approx(min(0.005, c0 - 0.001))
    assert stop["plan_clearance"] == approx(c0 + 0.005, abs=1e-9)


def test_bound_stops_below_zone_contract_minus_b(block):
    """4: a plan 10 mm under Zc (monkeypatched _plan_clear): a step at Zc - 3.5 mm passes, one at Zc - 4.5 mm stops
    with need = Zc - b, and its record says bound=True."""
    c0 = -0.002
    timed = timed_of(block_path(block, [c0] * 5 + [0.02] * 26))
    g = make_guard(block, timed)
    zc = c0 - 0.001
    real = g._plan_clear

    def low(i):
        out = dict(real(i))
        out["finger"] = (zc - 0.010, out["finger"][1])
        return out

    g._plan_clear = low
    x = timed.p[2][0]
    assert g.check(qv(at_clear(block, x, zc - 0.0035)), 1) is None
    assert g.f8_events[-1]["bound"] is True and g.f8_events[-1]["need"] == approx(zc - B)
    stop = g.check(qv(at_clear(block, x, zc - 0.0045)), 1)
    assert stop["need"] == approx(zc - B) and stop["plan_clearance"] == approx(zc - 0.010)
    rec = g.f8_events[-1]
    assert rec["kind"] == "zone_stop" and rec["bound"] is True and rec["zone_need"] == approx(zc)
    assert g.f8_stats["bound_binds"] >= 2


def test_f8_need_never_exceeds_v8_need(block):
    """5: 500 random measured poses near the block on a long path (start and end zones) and a short one (both): every
    evaluated check (hand groups, arm, scene and plane) has need_f8 <= need_v8 and need_f8 >= Zc - b with Zc <= need_v8;
    every F8 stop is a v8 stop; mid-path the result is v8's exactly."""
    rng = np.random.default_rng(5)
    paths = [[0.003] + list(rng.uniform(-0.006, 0.012, 29)) + [0.001], list(rng.uniform(-0.006, 0.012, 5))]
    n_checks = n_mid = n_stop = n_rel = 0
    for cs in paths:
        timed = timed_of(block_path(block, cs))
        g8, ref = make_guard(block, timed), make_guard(block, timed, align=None)
        seen = capture_needs(g8)
        K = len(timed.p)
        for _ in range(250):
            k = int(rng.integers(0, K))
            p = timed.p[min(k + 1, K - 1)] + [rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01),
                                              rng.uniform(-0.008, 0.004)]
            q = qv(p)
            r8, r0 = g8.check(q, k), ref.check(q)
            if r8 is not None:
                assert r0 is not None
                n_stop += 1
            if not any(np.linalg.norm(p - e) < ZONE for e in ref.ends):
                assert r8 == r0
                n_mid += 1
        for s in seen:
            assert s.need <= s.need_v8 + 1e-12 and s.need >= s.zc - B - 1e-12 and s.zc <= s.need_v8 + 1e-12, s
        n_checks += len(seen)
        n_rel += sum(r["kind"] == "relief" for r in g8.f8_events)
        assert {s.nj[1] for s in seen} == {0, 1} and {"arm", "finger", "palm"} <= {s.nj[0] for s in seen}
    assert n_checks > 1000 and n_mid > 20 and n_stop > 20 and n_rel >= 5


def test_window_is_k1_plus_minus_one(block):
    """6: the plan dips only at sample 3. At k = 1 (k1 = 2, window 1..3) a state 1 mm below the dip is released and
    the record says plan_ahead; at k = 0 (window 0..2) the same state stops; at k = K-1 and K-2, k1 is clipped at K-1
    (window K-2..K-1), as in run_timed."""
    c0 = -0.002
    cs = [c0, c0, c0, c0 - 0.003, c0] + [0.02] * 21 + [c0] * 5
    timed = timed_of(block_path(block, cs))
    K = len(cs)
    q = qv(at_clear(block, timed.p[2][0], c0 - 0.004))
    g = make_guard(block, timed)
    assert g.check(q, 1) is None
    (rec,) = [r for r in g.f8_events if r["check"] == "finger"]
    assert rec["plan_index"] == 3 and rec["plan_ahead"] is True and rec["need"] == approx(c0 - 0.003 - A, abs=1e-9)
    stop = make_guard(block, timed).check(q, 0)
    assert stop is not None and stop["need"] == approx(c0 - A, abs=1e-9) and stop["plan_clearance"] == approx(c0)
    q_end = qv(at_clear(block, timed.p[-1][0], c0 - 0.0015))
    for k in (K - 1, K - 2):
        g = make_guard(block, timed)
        assert make_guard(block, timed, align=None).check(q_end) is not None
        assert g.check(q_end, k) is None
        (rec,) = [r for r in g.f8_events if r["check"] == "finger"]
        assert rec["k1"] == K - 1 and rec["zone"] == "end" and rec["plan_index"] in (K - 2, K - 1)
        assert rec["plan_ahead"] is False


def test_arm_overlap_start_relief_until_the_destination():
    """7: a 4 cm path (zones overlap) with the arm starting 6 mm under its guard. v8 stops at k1 = 1 (arm need =
    guard). F8 passes while the plan stays low and k1 < K - 1 (Zc = min(guard, at0 - 1 mm, at1 - 1 mm)); at k1 = K - 1
    (plan at the guard on K-2..K-1; + 1 nm, so the SDF's rounding cannot put the plan under it) an arm at guard - 3 mm
    stops with need = guard - a."""
    snap = S.box_scene(boxes=[WALL])
    P = short_site_path()
    arm = np.array([arm_at(c) for c in [GUARD_ARM - 0.006] * 4 + [GUARD_ARM + 1e-9] * 2])
    timed = timed_of(P, arm)
    stop = make_guard(snap, timed, align=None).check(timed.q[1])
    assert stop == {"group": "arm", "clearance": approx(GUARD_ARM - 0.006), "need": approx(GUARD_ARM)}
    g = make_guard(snap, timed)
    for k in range(5):
        assert g.check(timed.q[k + 1], k) is None, k
    rel = [r for r in g.f8_events if r["check"] == "arm"]
    assert [r["k"] for r in rel] == [0, 1, 2] and all(r["kind"] == "relief" and r["zone"] == "both" for r in rel)
    assert rel[0]["zone_need"] == approx(GUARD_ARM - 0.007) and rel[0]["need"] == approx(GUARD_ARM - 0.006 - A)
    stop = g.check(qv(P[-1], arm_at(GUARD_ARM - 0.003)), 5)
    assert stop["group"] == "arm" and stop["need"] == approx(GUARD_ARM - A) and stop["zone"] == "both"
    assert stop["need_v8"] == approx(GUARD_ARM) and g.f8_events[-1]["zone_need"] == approx(GUARD_ARM)


# contact rig (test_trace_end_zone_and_arm_slack): a target between the open fingers, a neighbour beside the right one
PE = np.array([0.5, 0.0, 0.10])
TARGET = {"id": "target", "center": [0.5, 0.0, 0.06], "half": [0.042, 0.03, 0.05]}
NEIGHBOUR = {"id": "neighbour", "center": [0.556, -0.03325, 0.104], "half": [0.012, 0.01675, 0.014]}


def test_contact_companion_and_plane_follow_the_same_rule():
    """8: contact="target": the finger_except_target check gets the F8 need (a step v8 stops on it is relieved by the
    contract computed from its own plan values); a plane_finger check gets the F8 need; finger_except's infinite plane
    value is skipped (no record)."""
    snap = S.box_scene(boxes=[TARGET, NEIGHBOUR])
    timed = timed_of(np.array([PE + [0.0, 0.0, 0.01 * (7 - i)] for i in range(8)]))
    K = len(timed.p)
    ref = make_guard(snap, timed, align=None, contact="target")
    end_c = ref.at_ends[1]["finger_except_target"][0]
    found = None
    for dy in np.linspace(0.0, 0.004, 81):                             # toward the neighbour (-y)
        q = qv(PE - [0.0, dy, 0.0])
        g = make_guard(snap, timed, contact="target")
        seen = capture_needs(g)
        out = g.check(q, K - 1)
        fe = [s for s in seen if s.nj == ("finger_except_target", 0)]
        stop0 = ref.check(q)
        if out is None and fe and fe[0].val < fe[0].need_v8 and stop0 is not None \
                and stop0["group"] == "finger_except_target":
            found = (g, fe[0], stop0)
            break
    assert found is not None
    g, fe, stop0 = found
    assert stop0["need"] == approx(min(LADDER["guard"]["finger"], end_c - 0.001))
    assert fe.zc == approx(stop0["need"]) and fe.need <= fe.val < fe.need_v8
    assert fe.need == approx(min(fe.zc, max(fe.P - A, fe.zc - B))) and not fe.clamped      # D46: no floor by default
    assert any(r["check"] == "finger_except_target" and r["kind"] == "relief" for r in g.f8_events)
    assert not any(r["check"] == "plane_finger_except_target" for r in g.f8_events)
    assert all(s.nj != ("finger_except_target", 1) for s in seen)
    # plane_finger near the table, in the start zone (no boxes: the scene check is open air)
    empty = S.box_scene(boxes=[])
    zf = float(-(-HAND.centers[FINGER][:, 2] - HAND.radii[FINGER]).min())        # site height of plane clearance 0
    c0 = 0.006
    zs = [zf + c for c in [c0, c0, c0 - 0.003, c0, c0] + [0.03] * 26]
    timed = timed_of(np.array([[0.30 + 0.01 * i, 0.0, z] for i, z in enumerate(zs)]))
    q = qv(timed.p[2] - [0.0, 0.0, 0.001])
    stop = make_guard(empty, timed, align=None).check(q)
    assert stop["group"] == "plane_finger" and stop["need"] == approx(LADDER["guard_plane"]["finger"])
    g = make_guard(empty, timed)
    assert g.check(q, 1) is None
    (rec,) = [r for r in g.f8_events if r["check"] == "plane_finger"]
    assert rec["kind"] == "relief" and rec["need"] == approx(c0 - 0.003 - A, abs=1e-9)


# ============================================================================================ 9: run_timed
class _Bot:
    """Joint-PD robot whose joints follow the posture target (plus a scripted offset); q[:3] is the grip site."""
    sensorless = True

    def __init__(self, q0, offset=None):
        self.qv, self.steps, self.offset = np.r_[np.asarray(q0, float), 0.0, 0.0], 0, offset

    def step_joints(self, q_cmd, posture=None):
        self.qv[:7] = np.asarray(posture, float)[:7]
        if self.offset is not None:
            self.qv[:7] += self.offset(self.steps)
        self.steps += 1

    def q(self):
        return self.qv.copy()

    def eef_pose(self):
        return S.R_DOWN.copy(), self.qv[:3].copy()

    def joint_vel(self):
        return np.zeros(9)


class _RecGuard:
    def __init__(self, log, aware):
        self.log = log
        if aware:
            self.index_aware = True

    def check(self, *args):
        self.log.append(("guard", len(args), args[1] if len(args) > 1 else None))
        return None


@pytest.mark.parametrize("aware", [False, True])
def test_run_timed_passes_k_only_to_index_aware_guards(aware):
    """9: run_timed calls check(q) on a guard without index_aware (v8 StepGuard, fakes, lambdas) and check(q, k) for
    k = 0..K-1 on an index-aware one; per step the tube check comes first, then the guard, then the detector, and a
    tube exit still ends the run before the guard of that step."""
    timed = timed_of(np.array([[0.4 + 0.01 * i, 0.0, 0.3] for i in range(6)]))
    cm = SimpleNamespace(joint_feedforward=lambda q, qd, qdd: q)
    for exit_at in (None, 3):
        log = []
        offset = None if exit_at is None else \
            (lambda n, e=exit_at: np.r_[0.05, np.zeros(6)] if n == e else np.zeros(7))
        ex = Executor(_Bot(timed.q[0], offset), _PointArm())

        def det(robot, F, F0, step):
            log.append(("detector", step))
            return False

        res = ex.run_timed(timed, cm=cm, guard=_RecGuard(log, aware), detector=det, settle=False)
        K = len(timed.p)
        n = K if exit_at is None else exit_at
        want = []
        for k in range(n):
            want += [("guard", 2, k) if aware else ("guard", 1, None), ("detector", k + 1)]
        if exit_at is not None:
            want.append(("detector", exit_at + 1))
            assert res.status == "tube_exit" and res.info["step"] == exit_at + 1
        assert log == want


# ================================================================================ 11-13: PE-14 (F8.2)
def _ent(eid, pts, sd):
    return SimpleNamespace(id=eid, points=np.atleast_2d(np.asarray(pts, float)), cov=np.eye(3) * sd ** 2)


AT = np.array([0.5, 0.0, 0.2])


def _rows(term="clear_payload"):
    return [{"role": "safety", "prim": "clearance", "max_violation": 1.4, "r_max": 0.004, "sigma": 0.002,
             "at_x": AT.copy(), "term": term}]


def _snap(*ents):
    return SimpleNamespace(entities={e.id: e for e in ents})


def test_look_rule_skips_the_held_entity():
    """11: a held entity next to the binding point (sd 8 mm): v8 names it; exclude=(held,) answers None (no_path); an
    uncertain neighbour 3 cm away is named instead; a neighbour at sd 3 mm (look_sd 5 mm) gives None."""
    held = _ent("mug", AT + [0.01, 0.0, 0.0], 0.008)
    assert look_rule(_rows(), _snap(held), LADDER)["entity"] == "mug"
    assert nearest_entity(_snap(held), AT) == ("mug", approx(0.01))
    assert look_rule(_rows(), _snap(held), LADDER, ("mug",)) is None
    assert nearest_entity(_snap(held), AT, ("mug",)) == (None, np.inf)
    nb = _ent("bowl", AT + [0.0, 0.03, 0.0], 0.008)
    assert look_rule(_rows(), _snap(held, nb), LADDER)["entity"] == "mug"
    out = look_rule(_rows(), _snap(held, nb), LADDER, ("mug",))
    assert out["entity"] == "bowl" and out["term"] == "clear_payload"
    assert look_rule(_rows(), _snap(held, _ent("bowl", AT + [0.0, 0.03, 0.0], 0.003)), LADDER, ("mug",)) is None


def _plan(meta, holding="mug", ents=None):
    pl = _Plan.__new__(_Plan)
    pl.stats = {"budget_exhausted": False}
    pl.deadline = np.inf
    pl.req = SimpleNamespace(request_id="0007_v3_transit", holding=holding, meta=meta, margins=LADDER)
    pl.snap = _snap(*(ents or [_ent("mug", AT + [0.01, 0.0, 0.0], 0.008)]))
    return pl


def test_service_relabels_only_with_the_meta_key():
    """12: _Plan.diagnose without look_exclude_held answers not_certifiable naming the held entity, with no
    look_rule_f8 stat; with the key it answers no_path and records {held, v8_entity, v8_term, entity, result}; the key
    without a held entity, or an answer that does not change, records nothing."""
    best = (SimpleNamespace(index=0), None, None, None, _rows())
    resp = _plan({}).diagnose(best, False)
    assert resp.result == "not_certifiable" and resp.look_at["entity"] == "mug" and "look_rule_f8" not in resp.stats
    resp = _plan({"look_exclude_held": True}).diagnose(best, False)
    assert resp.result == "no_path" and resp.look_at is None
    assert resp.stats["look_rule_f8"] == {"held": "mug", "v8_entity": "mug", "v8_term": "clear_payload",
                                          "entity": None, "result": "no_path"}
    resp = _plan({"look_exclude_held": True}, holding=None).diagnose(best, False)
    assert resp.result == "not_certifiable" and "look_rule_f8" not in resp.stats
    far = [_ent("mug", AT + [0.3, 0.0, 0.0], 0.008), _ent("bowl", AT + [0.0, 0.02, 0.0], 0.008)]
    resp = _plan({"look_exclude_held": True}, ents=far).diagnose(best, False)
    assert resp.result == "not_certifiable" and resp.look_at["entity"] == "bowl" and "look_rule_f8" not in resp.stats


def _request_stub(monkeypatch, holding):
    """test_trace_margins._stub: TraceMotion.request on a stub harness."""
    from traceplan.contract import Spheres

    monkeypatch.setattr(TM, "safety_terms", lambda *a, **k: [])
    monkeypatch.setattr("reham.execution.trace.compile_terms", lambda *a, **k: [])
    monkeypatch.setattr(TM, "hand_spheres", lambda rm, finger: Spheres(np.zeros((1, 3)), np.full(1, 0.01),
                                                                            np.full(1, GROUPS.index("palm"))))
    monkeypatch.setattr(TM, "payload_spheres", lambda att, cfg=None: Spheres(
        np.zeros((1, 3)), np.full(1, 0.01), np.full(1, GROUPS.index("payload"))))
    h = SimpleNamespace(held=1 if holding else None, objects={1: object()}, id_map={"mug": 1},
                        cur_stage=None, checker=SimpleNamespace(attached=object()),
                        rm=None, rb=SimpleNamespace(eef_pose=lambda: (np.eye(3), np.zeros(3)), q=lambda: np.zeros(9)))
    return TM.TraceMotion(h, device="cpu")


@pytest.mark.parametrize("holding", [False, True])
def test_request_uses_c_profile(monkeypatch, holding):
    req = _request_stub(monkeypatch, holding).request(SimpleNamespace(version=3), [], "transit", 0.04, None, None,
                                                      False, "trace")
    assert req.holding == ("mug" if holding else None)
    assert req.meta["look_exclude_held"] is True
    assert req.meta["pose_search"] == {"seeds": 2, "posture_retry": 2, "start_slack": 0.8}
    assert req.budget_ms == 10000.0
    assert req.limits["qd_max"] == config.P_SELF_CLEARANCE.qd_max


# ======================================================================================= 14-15, 17, 20: F8.3
def _v8_zone_need(margin, c, p, zone, end_floor=None):
    """body._zone_need of v8 (5f476d5, body.py 153-163), verbatim."""
    need = np.full(len(c), margin, dtype=float)
    near0 = np.linalg.norm(p - p[0], axis=1) < zone
    need[near0] = np.minimum(need[near0], c[0] - 0.001)
    near1 = np.linalg.norm(p - p[-1], axis=1) < zone
    need[near1] = np.minimum(need[near1], c[-1] - 0.001)
    if end_floor is not None:
        need[near1] = np.maximum(need[near1], end_floor)
    return need


def test_arm_end_floor_on_the_destination_only():
    """14: with final_only, overlap samples keep min(m, c0 - 1 mm, c_end - 1 mm) and the last sample and end-zone-only
    samples get max(., end_floor); final_only=False is byte-equal to v8's function; new <= old elementwise on random
    inputs."""
    m, ef = 0.02425, GUARD_ARM
    p = np.array([[0.4 + 0.004 * i, 0.0, 0.3] for i in range(11)])               # 4 cm: all samples in both zones
    c = np.linspace(-0.006, 0.012, 11)
    new = _zone_need(m, c, p, ZONE, end_floor=ef, final_only=True)
    assert new[:-1] == approx(np.full(10, min(m, c[0] - 0.001, c[-1] - 0.001)))
    assert new[-1] == approx(ef)
    long_p = np.array([[0.3 + 0.01 * i, 0.0, 0.3] for i in range(21)])           # 20 cm: separate zones
    cl = np.linspace(0.0, 0.004, 21)
    new = _zone_need(m, cl, long_p, ZONE, end_floor=ef, final_only=True)
    end_only = np.linalg.norm(long_p - long_p[-1], axis=1) < ZONE
    assert (new[end_only] >= ef).all() and new[-1] == ef
    rng = np.random.default_rng(14)
    for _ in range(300):
        n = int(rng.integers(2, 40))
        p = np.cumsum(rng.normal(0.0, 0.006, (n, 3)), 0)
        c = rng.uniform(-0.02, 0.03, n)
        ef_r = None if rng.random() < 0.2 else float(rng.uniform(0.0, 0.02))
        old = _zone_need(m, c, p, ZONE, end_floor=ef_r)
        ref = _v8_zone_need(m, c, p, ZONE, end_floor=ef_r)
        assert old.dtype == ref.dtype and old.tobytes() == ref.tobytes()
        new = _zone_need(m, c, p, ZONE, end_floor=ef_r, final_only=True)
        assert (new <= old).all()
        if ef_r is not None:
            assert new[-1] >= ef_r
