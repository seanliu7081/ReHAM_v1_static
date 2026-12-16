"""DROID self-distance, directional escape, finger sweep and sag residual tests."""
import ast
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from reham.robots.droid import config
from reham.robots.droid import self_escape as native_self
from reham.execution import self_escape as se
from reham.robots.droid.droid_model import (
    DroidControllerModel,
    DroidRobotModel,
    DroidSelfCollisionCheck,
    SelfDistance,
    _sample_triangles,
    _voxel_downsample,
)

ROOT = Path(__file__).resolve().parents[2]
FIX = json.loads((Path(__file__).parent / "data" / "f7_stop_states.json").read_text())
STATES = {s["key"]: s for s in FIX["states"]}
STOPS = ("s1b_takemugs_657", "s1b_putmugs_1331", "s2_takemugs_1145", "full_toolorg_1741", "full_toolorg_2369")
P = config.P_SELF_COLLISION_ESCAPE


@pytest.fixture(scope="module")
def rm():
    return DroidRobotModel()


@pytest.fixture(scope="module")
def sg(rm):
    return DroidSelfCollisionCheck(rm)


def q9_of(key):
    return np.array(STATES[key]["q9"], dtype=float)


def _brute(sg, q, cap):
    """Independent reference: world-frame samples, a KD tree per body, every guarded pair, no sphere cull."""
    R, Pw = sg.rm.fk(np.atleast_2d(q)[:1])
    world = {b: Pw[0, b] + pts @ R[0, b].T for b, pts in sg.samples.items()}
    trees, best, arg = {}, float(cap), None
    for k, (a, b) in enumerate(sg.pairs):
        if a not in trees:
            trees[a] = cKDTree(world[a])
        dd, _ = trees[a].query(world[b], k=1, distance_upper_bound=cap)
        m = float(dd.min())
        if m < best:
            best, arg = m, k
    return best, arg


def _postures(rm, n_random=500, n_near=40, seed=0):
    rng = np.random.default_rng(seed)
    lim = rm.limits[:7]
    f_lo, f_hi = native_self.finger_target(rm, "close"), native_self.finger_target(rm, "open")
    out = [q9_of(k) for k in STATES]
    for key in STOPS:
        q0 = q9_of(key)
        for _ in range(n_near):
            q = q0.copy()
            q[:7] = np.clip(q[:7] + rng.normal(0.0, 0.02, 7), lim[:, 0], lim[:, 1])
            out.append(q)
    for _ in range(n_random):
        out.append(se.full_q(rng.uniform(lim[:, 0], lim[:, 1]), rng.uniform(f_lo, f_hi)))
    return out


# ------------------------------------------------------------------------------------------------ PLAN 1.1 (droid_model)

def test_distance_matches_check(rm, sg):
    """F7-1: on the fixtures, 200 perturbed stop postures and 500 seeded random postures, distance(q).d < 4 mm iff
    check(q) fires, and d equals an independent brute-force minimum within 1e-9 (exact cap: d == min(true, cap))."""
    n_band = 0
    for q in _postures(rm):
        sd = sg.distance(q)
        in_band = sd.d < 0.004
        n_band += in_band
        assert in_band == (sg.check(q) is not None)
        ref, _ = _brute(sg, q, 0.06)
        assert abs(sd.d - ref) <= 1e-9
    assert n_band >= 50                       # both sides of the band are exercised
    for key in STATES:                        # an uncapped call returns the true minimum
        q = q9_of(key)
        assert abs(sg.distance(q, cap=1.0).d - _brute(sg, q, 1.0)[0]) <= 1e-9
        assert abs(sg.distance(q, cap=1.0).d - STATES[key]["golden"]["d12_m"]) <= 1e-9


def test_distance_witness_consistent(rm, sg):
    """F7-2: the pair is a guarded pair and |pa - pb| == d; no pair iff d == cap."""
    names = rm.body_names
    for q in _postures(rm, n_random=100, n_near=20, seed=1):
        sd = sg.distance(q)
        if sd.pair is None:
            assert sd.d == 0.06 and sd.pa is None and sd.pb is None
            continue
        assert sd.pair in sg.pairs and sd.d < 0.06
        assert abs(float(np.linalg.norm(sd.pa - sd.pb)) - sd.d) <= 1e-9
        assert sg.pair_name(sd.pair) == f"{names[sd.pair[0]]}-{names[sd.pair[1]]}"
    for key in STOPS:
        assert sg.pair_name(sg.distance(q9_of(key)).pair) == STATES[key]["golden"]["d12_pair"]
    assert sg.pair_name(None) is None and sg.pair_name(-1) is None
    assert sg.pair_name(0) == sg.pair_name(sg.pairs[0])


def test_distance_many_matches_distance(rm, sg):
    """F7-3: a 128-sample Q (the TM 638 -> 657 lead-up and perturbed stops): element k of distance_many(Q, cap) equals
    min(distance(Q[k]).d, cap), and its pair index names the same pair."""
    q0, q1 = q9_of("s1b_takemugs_638"), q9_of("s1b_takemugs_657")
    Q = [q0 + s * (q1 - q0) for s in np.linspace(0.0, 1.0, 48)]
    rng = np.random.default_rng(3)
    for i in range(48):
        q = q9_of(STOPS[i % len(STOPS)]).copy()
        q[:7] += rng.normal(0.0, 0.01, 7)
        Q.append(q)
    Q.extend(_postures(rm, n_random=32, n_near=0, seed=5)[len(STATES):])
    Q = np.array(Q)
    for cap in (0.006, 0.02, 0.06):
        d, idx = sg.distance_many(Q, cap)
        assert d.shape == (128,) and idx.shape == (128,)
        for k in range(len(Q)):
            ref = sg.distance(Q[k], cap=cap)
            assert abs(d[k] - min(ref.d, cap)) <= 1e-12
            if ref.pair is None:
                assert idx[k] == -1 and d[k] == cap
            else:
                assert sg.pairs[idx[k]] == ref.pair
        assert ((d < cap) == (idx >= 0)).all() and (d < cap).any()
        assert cap == 0.06 or (d >= cap).any()           # every guarded posture here has a pair within 6 cm
    d, idx = sg.distance_many(np.zeros((0, 9)), 0.06)
    assert d.shape == (0,) and idx.shape == (0,)


def _dense_pair(rm, q, pair, spacing=0.0015):
    R, Pw = rm.fk(q[None])
    pts = []
    for b in pair:
        rng = np.random.default_rng(7)
        local = _voxel_downsample(
            np.concatenate([_sample_triangles(v, f, spacing, rng) for v, f in rm.body_meshes[b]], axis=0), spacing)
        pts.append(Pw[0, b] + local @ R[0, b].T)
    return float(cKDTree(pts[0]).query(pts[1], k=1)[0].min())


def test_fine_distance_tracks_dense(rm, sg):
    """F7-4: at the five stops, fine <= d12 (+1e-9) and |fine - dense| <= 0.5 mm, against the design's dense
    reference (1.5 mm samples, every guarded pair) and against 1.5 mm samples of the fine witness pair built here."""
    for key in STOPS:
        q = q9_of(key)
        d12, fine = sg.distance(q), sg.fine_distance(q)
        assert fine.d <= d12.d + 1e-9
        assert abs(fine.d - STATES[key]["dense_m"]) <= 0.0005
        assert abs(fine.d - _dense_pair(rm, q, fine.pair)) <= 0.0005
        assert abs(float(np.linalg.norm(fine.pa - fine.pb)) - fine.d) <= 1e-9


def test_witness_gradient_matches_finite_difference(rm, sg):
    """F7-6: at each stop, g . dq matches fine(q + dq) - fine(q) within 20 % for dq = +-1e-4 rad along the gradient,
    whenever the fine witness samples do not change. (Off the gradient direction the curvature of |pa - pb| at 0.13 mm
    (PM 1331) alone gives errors up to 24 %, so only the gradient direction is pinned.)"""
    for key in STOPS:
        q = q9_of(key)
        fd = sg.fine_distance(q)
        g = se.witness_gradient(rm, q, fd)
        R, Pw = rm.fk(q[None])
        a, b = fd.pair
        la, lb = R[0, a].T @ (fd.pa - Pw[0, a]), R[0, b].T @ (fd.pb - Pw[0, b])
        dirs = [g / np.linalg.norm(g), -g / np.linalg.norm(g)]
        checked = 0
        for u in dirs:
            dq = 1e-4 * u
            qn = q.copy()
            qn[:7] += dq
            fn = sg.fine_distance(qn)
            if fn.pair != fd.pair:
                continue
            Rn, Pn = rm.fk(qn[None])
            same = (np.allclose(Rn[0, a].T @ (fn.pa - Pn[0, a]), la, atol=1e-9)
                    and np.allclose(Rn[0, b].T @ (fn.pb - Pn[0, b]), lb, atol=1e-9))
            pred = float(g @ dq)
            if not same:
                continue
            assert abs((fn.d - fd.d) - pred) <= 0.2 * abs(pred), (key, fn.d - fd.d, pred)
            checked += 1
        assert checked >= 1, key
    assert np.array_equal(se.witness_gradient(rm, q9_of(STOPS[0]), SelfDistance(0.03, None, None, None)), np.zeros(7))


def test_fine_distance_order_independent_and_golden(rm):
    """F7-25: two guards whose fine samples were built in different body orders give identical fine_distance and
    fine_pairs; the golden values of PLAN 1.1 hold (exactly, so within 1e-6 m), with the golden pair and witness."""
    g1, g2 = DroidSelfCollisionCheck(rm), DroidSelfCollisionCheck(rm)
    for b in reversed(range(len(rm.body_names))):
        g2._fine_body(b, 0.003)
    for key in STATES:
        q = q9_of(key)
        f1, f2 = g1.fine_distance(q), g2.fine_distance(q)
        assert f1.d == f2.d and f1.pair == f2.pair
        assert np.array_equal(f1.pa, f2.pa) and np.array_equal(f1.pb, f2.pb)
        p1, p2 = g1.fine_pairs(q), g2.fine_pairs(q)
        assert [(p.d, p.pair) for p in p1] == [(p.d, p.pair) for p in p2]
        gold = STATES[key]["golden"]
        assert abs(f1.d - gold["fine_m"]) <= 1e-6
        assert g1.pair_name(f1.pair) == gold["fine_pair"]
        assert np.allclose(f1.pa, gold["fine_pa"], atol=1e-9) and np.allclose(f1.pb, gold["fine_pb"], atol=1e-9)
        # fine_pairs: ascending, within the window, element 0 is fine_distance
        assert p1[0].d == f1.d and p1[0].pair == f1.pair
        assert all(p.d <= f1.d + 0.001 for p in p1) and [p.d for p in p1] == sorted(p.d for p in p1)
        # clearance(): one FK for the three calls, same values
        c = g1.clearance(q, window=0.001)
        d12 = g1.distance(q)
        assert c.d12.d == d12.d and c.d12.pair == d12.pair
        assert c.fine.d == f1.d and c.fine.pair == f1.pair and np.array_equal(c.fine.pa, f1.pa)
        assert [(p.d, p.pair) for p in c.pairs] == [(p.d, p.pair) for p in p1]
        assert g1.clearance(q).pairs is None
        c2 = g1.clearance(q, window=0.001, d12=d12)                     # a caller's own d12 is reused
        assert c2.d12 is d12 and c2.fine.d == c.fine.d and [p.d for p in c2.pairs] == [p.d for p in c.pairs]
    golden = {k: STATES[k]["golden"]["fine_m"] for k in STOPS}
    assert [round(1e3 * golden[k], 2) for k in STOPS] == [1.57, 0.13, 0.28, 0.46, 2.23]   # PLAN 1.1's list
    far = q9_of("s1b_takemugs_638")                                                        # d12 29.5 mm
    fd = g1.fine_distance(far, cap=0.02)                                                   # nothing within the cap
    assert (fd.d, fd.pair, fd.pa, fd.pb) == (0.02, None, None, None) and g1.fine_pairs(far, cap=0.02) == []
    c = g1.clearance(far, window=0.001, fine_cap=0.02)
    assert c.pairs == [] and c.fine.pair is None and c.fine.d == 0.02 and c.d12.d == g1.distance(far).d


# ------------------------------------------------------------------------------------------ PLAN 1.2 (self_escape)

def test_self_escape_is_pure():
    """F7-22: self_escape imports only numpy, scipy, dataclasses / typing / weakref, droid_model and geometry (AST)."""
    root = ROOT / "src" / "reham"
    shared = ast.parse((root / "execution" / "self_escape.py").read_text())
    assert all(n.level == 0 and n.module in ("typing", "numpy") for n in ast.walk(shared)
               if isinstance(n, ast.ImportFrom))
    tree = ast.parse((root / "robots" / "droid" / "self_escape.py").read_text())
    tree.body.extend(shared.body)
    allowed_abs = {"numpy", "scipy", "dataclasses", "typing", "weakref"}
    allowed_rel = {"droid_model", "geometry"}
    seen = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                seen.append(alias.name)
                assert alias.name.split(".")[0] in allowed_abs, alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                assert node.module in allowed_rel, node.module
            else:
                assert node.module == "reham.geometry" or node.module.split(".")[0] in allowed_abs, node.module
            seen.append(f"{'.' * node.level}{node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in ("__import__", "exec", "eval")
    assert ".droid_model" in seen
    src = (ROOT / "src" / "reham" / "robots" / "droid" / "self_escape.py").read_text()
    for word in ("config", "droid_sim", "robolab", "isaac", "protocol"):
        assert f"import {word}" not in src and f"from .{word}" not in src


def test_f7_shared_entry_points(rm, sg):
    """full_q / finger_target / preview_clearance / has_finger / guard_of (PLAN 1.2)."""
    q = q9_of("s1b_putmugs_1331")
    for f in (0.04, 0.0123, -0.0015):
        assert np.array_equal(se.full_q(q[:7], f), rm.full_q(q[:7], f)[0])
    assert native_self.finger_target(rm, "open") == float(rm.f_eff_from_theta(0.0)) == pytest.approx(0.04)
    assert native_self.finger_target(rm, "close") == float(rm.f_eff_from_theta(rm.theta_max))
    with pytest.raises(ValueError):
        native_self.finger_target(rm, "half")
    pc = se.preview_clearance(sg, q[:7], q[7])
    assert pc.d == sg.distance(q).d and pc.pair == sg.distance(q).pair
    names = rm.body_names
    idx = {n: i for i, n in enumerate(names)}
    assert se.has_finger(rm, (idx["panda_link5"], idx["left_outer_finger"]))
    assert not se.has_finger(rm, (idx["panda_link1"], idx["panda_link5"]))
    assert se.has_finger(rm, (idx["panda_link1"], idx["base_link"])) and not se.has_finger(rm, None)

    class H:
        pass

    h = H()
    h.rm = rm
    g1 = native_self.guard_of(h)
    assert isinstance(g1, DroidSelfCollisionCheck) and native_self.guard_of(h) is g1        # one guard per rm
    assert not any(isinstance(v, DroidSelfCollisionCheck) for v in vars(rm).values())   # nothing set on rm
    assert g1.distance(q).d == sg.distance(q).d
    h.motion = H()
    h.motion.self_guard = sg
    assert native_self.guard_of(h) is sg                                                     # the motion's own guard first
    h2 = H()
    h2.rm = DroidRobotModel()
    g2 = native_self.guard_of(h2)
    assert g2 is not g1 and g2.distance(q).d == sg.distance(q).d
    assert h2.rm in native_self._GUARDS
    rm2_id = id(h2.rm)
    del h2, g2
    import gc
    gc.collect()
    assert all(id(k) != rm2_id for k in native_self._GUARDS.keys())                         # the cache entry died with rm


def test_f7_zone_verdict_branches():
    """zone_verdict (F7_DESIGN 2.1 + R9 momentum_band), mm values."""
    z, b, e = 0.0055, 0.004, 1e-4
    v = lambda now, pred, zero: se.zone_verdict(now * 1e-3, pred * 1e-3, zero * 1e-3, z, b, e)
    assert v(8.0, 6.0, 7.0) == "clear"                    # stays outside the zone
    assert v(8.0, 9.0, 3.0) == "clear"                    # does not approach
    assert v(5.0, 5.2, 3.0) == "clear"                    # inside, but not approaching (d_pred >= d_now)
    assert v(8.0, 5.0, 4.5) == "better_than_coast"
    assert v(8.0, 5.0, 5.05) == "momentum"                # not worse than the coast, coast outside the band
    assert v(8.0, 3.55, 3.6) == "momentum_band"           # R9: the coast itself enters the band
    assert v(8.0, 3.45, 3.6) == "enter_zone"              # worse than a coast that enters the band
    assert v(8.0, 5.0, 6.0) == "enter_zone"


def test_f7_scale_to_zone_bisection():
    calls = []

    def d_of(s):
        calls.append(s)
        return 0.0065 - 0.002 * s                         # crosses 5.5 mm at s = 0.5

    s = se.scale_to_zone(d_of, 0.0055, 5)
    assert s == 0.5 and len(calls) == 6 and calls[0] == 0.0
    assert se.scale_to_zone(lambda s: 0.0065 - 0.0032 * s, 0.0055, 5) == 0.3125    # largest multiple of 1/32 below
    assert se.scale_to_zone(lambda s: 0.005, 0.0055, 5) == 0.0                        # the coast is in the zone


def test_f7_relief_ratchet_calibration():
    """ReliefRatchet (R8) on the unrounded relief_pd fine sequences: TM 657 progresses at every relieved step, S2 1145
    progresses at step 7 and keeps relieving, TO 1741 / TO 2369 stop after step 8, PM 1331 after step 10."""
    expect = {"S1b TakeMugs 657": None, "S1b PutMugs 1331": 10, "S2 TakeMugs 1145": None,
              "full ToolOrg a 1741": 8, "full ToolOrg b 2369": 8}
    for name, seq in FIX["relief_pd_fine_m"].items():
        r = se.ReliefRatchet(P)
        off_after, progress = None, []
        for k in range(1, len(seq)):
            assert r.active
            progress.append(r.observe(seq[k - 1], seq[k]))
            if not r.active:
                off_after = k
                break
        assert off_after == expect[name], name
        if name == "S1b TakeMugs 657":
            assert all(progress)
        if name == "S2 TakeMugs 1145":
            assert progress[:6] == [False] * 6 and progress[6]
    r = se.ReliefRatchet(replace(P, relief_patience=0))
    assert not r.active


def test_f7_null_relief_and_escape_twist(rm, sg):
    """null_relief_posture (F7_DESIGN 2.3 (b)) and escape_twist (2.6): unit directions with the design's values at the
    five stops; a 1 mm damped-least-squares hand step along the direction raises the fine clearance at every stop.
    (At 5 mm, TO 1741 dips from 0.46 to 0.40 mm: another sample pair of link1-link5 closes first; the design's own
    escape_dirs.json shows the same at 5 mm on d12, 2.65 -> 2.23. PLAN r6 / test 11 state 5 mm; see step-1 notes.)"""
    cm = DroidControllerModel(rm)
    design = {"s1b_takemugs_657": ([0.61, -0.79, -0.07], 9.1), "s1b_putmugs_1331": ([0.62, -0.71, -0.33], 2.2),
              "s2_takemugs_1145": ([-0.14, 0.29, 0.95], 2.5), "full_toolorg_1741": ([0.92, 0.26, 0.30], 4.9),
              "full_toolorg_2369": ([0.79, 0.20, 0.58], 9.4)}
    for key in STOPS:
        q = q9_of(key)
        fd = sg.fine_distance(q)
        g = se.witness_gradient(rm, q, fd)
        tw = se.escape_twist(rm, q, g, cm.lam)
        assert abs(np.linalg.norm(tw["translation_dir"]) - 1.0) <= 0.01
        assert abs(np.linalg.norm(tw["rotation_axis"]) - 1.0) <= 0.01
        assert np.allclose(tw["translation_dir"], design[key][0], atol=0.006)
        assert abs(tw["mm_per_cm"] - design[key][1]) <= 0.06
        J = rm.jacobian(q[None])[0]
        Jp = J.T @ np.linalg.inv(J @ J.T + cm.lam ** 2 * np.eye(6))
        qn = q.copy()
        qn[:7] += Jp @ np.r_[0.001 * tw["translation_dir"], 0.0, 0.0, 0.0]
        assert sg.fine_distance(qn).d > fd.d, key
        post = se.null_relief_posture(J, g, q[:7], 0.1, cm.lam)
        assert abs(np.linalg.norm(post - q[:7]) - 0.1) <= 1e-12
        assert float(g @ (post - q[:7])) > 0.0                       # relief raises clearance to first order
        gn = se.null_component(J, g, cm.lam)                         # damped projection: task motion shrinks
        assert np.allclose(post - q[:7], 0.1 * gn / np.linalg.norm(gn), atol=1e-15)
        assert np.linalg.norm(J @ gn) < np.linalg.norm(J @ g)
        assert se.null_relief_posture(J, g, q[:7], 0.0, cm.lam) is None
    assert se.null_relief_posture(np.eye(6, 7), np.r_[np.ones(6), 0.0], np.zeros(7), 0.1, 0.0) is None


def test_f7_escape_line_search_rule():
    """D26: escape_profile / escape_line_search on a linear stand-in robot (hand twist = q[:6]): the valid length is
    the last step with fine non-decreasing within 0.01 mm, the walk stops at the first larger drop or before a step
    that leaves the joint limits; the reported candidate has the largest fine at its valid length among those valid
    for >= 5 mm (0.04 rad), the first on a tie (the gradient direction before the base axes); none -> null."""
    class _LinRM:
        limits = np.array([[-1.0, 1.0]] * 9)

        def jacobian(self, q):
            J = np.zeros((len(q), 6, 7))
            J[:, :, :6] = np.eye(6)
            return J

    rm_ = _LinRM()
    q0 = np.zeros(9)
    up = {"translation_dir": np.array([1.0, 0.0, 0.0]), "rotation_axis": np.zeros(3)}
    # fine = hand x (a 6 mm ridge along +x) plus a 4e-6 m per-step wobble along y (inside the 0.01 mm tolerance)
    def fine(q):
        return min(q[0], 0.012 - q[0]) + (4e-6 if round(q[1] / 0.001) % 2 else 0.0)

    fines, valid = se.escape_profile(rm_, fine, q0, (1.0, 0.0, 0.0), False, 0.001, 10, 0.0)
    assert valid == 6 and len(fines) == 8 and abs(fines[6] - 0.006) < 1e-12       # stops after the first drop
    fines, valid = se.escape_profile(rm_, fine, q0, (0.0, -1.0, 0.0), False, 0.001, 10, 0.0)
    assert valid == 10 and len(fines) == 11                                        # the wobble is tolerated
    ls = se.escape_line_search(rm_, fine, q0, up, 0.0)
    assert ls["translation_candidate"] == "grad" and abs(ls["valid_m"] - 0.006) < 1e-12
    assert abs(ls["gain_m"] - 0.006) < 1e-12 and [c["candidate"] for c in ls["translation_candidates"]] == [
        "grad", "+x", "-x", "+y", "-y", "+z", "-z"]                                 # +x ties grad: grad is first
    assert ls["rotation_candidate"] == "+x" and ls["valid_rad"] == 0.1 and ls["rot_gain_m"] == 0.0
    assert [c["candidate"] for c in ls["rotation_candidates"]][0] == "+x"          # zero gradient axis: skipped
    # joint limits: q0 + 3 steps is the last inside, so +x is valid for 3 < 5 steps and not reported
    rm_.limits = np.array([[-1.0, 0.0035]] * 9)
    ls = se.escape_line_search(rm_, lambda q: q[0], q0, up, 0.0)
    assert [c["valid_steps"] for c in ls["translation_candidates"]][:2] == [3, 3]
    assert ls["translation_candidate"] not in ("grad", "+x") and ls["gain_m"] == 0.0
    # every direction dips at once: null translation and rotation
    rm_.limits = np.array([[-1.0, 1.0]] * 9)
    ls = se.escape_line_search(rm_, lambda q: -float(np.linalg.norm(q[:6])), q0, up, 0.0)
    assert ls["translation_dir"] is None and ls["valid_m"] is None and ls["gain_m"] is None
    assert ls["rotation_axis"] is None and ls["valid_rad"] is None and ls["rot_gain_m"] is None
    assert ls["evals"] == 7 * 2 + 6 * 2


def test_f7_finger_sweep_rule(rm, sg):
    """SegmentGuard.start for set_gripper (F7_DESIGN 2.3 (a) with R9: sweep_enter uses band_m), on the S1b PutMugs
    1331 arm posture at several finger openings, and TM 657 (no finger in the pair)."""
    q = q9_of("s1b_putmugs_1331")
    fo, fc = native_self.finger_target(rm, "open"), native_self.finger_target(rm, "close")
    at = lambda f: se.full_q(q[:7], f)

    def start(q9, target, skill="set_gripper"):
        ev = []
        g = se.SegmentGuard(sg, rm, P, skill, lambda n, **kw: ev.append((n, kw)))
        return g.start(q9, target), ev

    kind, ev = start(at(fc), fo)                        # closed (13.4 mm) commanded open: the sweep reaches 2.6 mm
    assert kind == "sweep_enter" and [n for n, _ in ev] == ["v9_f7_stopped"]
    assert ev[0][1]["kind"] == "sweep_enter" and ev[0][1]["decision"] == "stopped" and ev[0][1]["actions"] == 0
    kind, ev = start(at(0.0301), 0.03406)               # 7.1 mm -> 4.76 mm: between band and zone, allowed (R9)
    assert kind is None and ev == []
    kind, ev = start(at(0.03406), fo)                   # inside Z (4.76 mm), finger pair, opening lowers fine
    assert kind == "sweep_worse"
    assert [n for n, _ in ev] == ["v9_f7_segment_start", "v9_f7_stopped"]
    st = ev[0][1]
    assert st["decision"] == "info" and st["verdict"] == "sweep_worse" and st["finger_in_pair"] is True
    assert st["sweep"]["min_fine"] < st["fine"] - 0.0008 and st["sweep"]["target_opening_m"] == round(fo, 5)
    kind, ev = start(q, fc)                             # PM 1331 close: the sweep rises, allowed in the band
    assert kind is None and ev[0][1]["decision"] == "allowed" and ev[0][1]["verdict"] == "sweep_ok"
    assert ev[0][1]["v8_would_stop"] is True and ev[0][1]["in_band"] is True
    kind, ev = start(q9_of("s1b_takemugs_657"), fo)    # link1-link5: no finger in the pair, allowed (user item 3)
    assert kind is None and ev[0][1]["verdict"] == "no_finger_pair" and ev[0][1]["sweep"]["min_fine"] is None
    kind, ev = start(q, None, skill="wait")             # wait does not sweep
    assert kind is None and ev[0][1]["verdict"] == "no_sweep" and ev[0][1]["sweep"] is None
    kind, ev = start(q, None, skill="move_relative")    # a moving skill is never refused at the start
    assert kind is None and ev[0][1]["verdict"] == "moving"


def test_f7_segment_guard_on_real_states(rm, sg):
    """SegmentGuard on the TM 657 stop (moving skill), DECISIONS D27: in-band start (the segment-entry d12), relief
    (passed explicitly), the step away from the witness allowed, the step toward it refused as worse_than_coast (below
    the entry clearance minus noise and below the plain coast), measured_in_band, measured_worse; entered_band from
    the PM lead-up; scaling on the TM lead-up."""
    cm = DroidControllerModel(rm)
    ev = []
    log = lambda n, **kw: ev.append((n, kw))
    q = q9_of("s1b_takemugs_657")
    d0 = sg.distance(q).d
    g = se.SegmentGuard(sg, rm, replace(P, relief_rad=0.10), "move_relative", log)
    assert g.start(q) is None and g.inside() and g.inside(q) and g.d_entry == d0
    assert ev[-1][0] == "v9_f7_segment_start" and ev[-1][1]["decision"] == "allowed" and ev[-1][1]["in_band"]
    J = rm.jacobian(q[None])[0]
    post = g.relief(q, J, cm.lam)
    assert post is not None and g.relief_skip is None and abs(np.linalg.norm(post - q[:7]) - 0.1) <= 1e-12
    assert g.relief_info["pair"] == "panda_link1-panda_link5" and g.relief_info["expected_gain"] > 0
    fd = sg.fine_distance(q)
    u = se.witness_gradient(rm, q, fd)
    u = u / np.linalg.norm(u)
    away, toward = q.copy(), q.copy()
    away[:7] += 0.004 * u
    toward[:7] -= 0.004 * u
    assert g.preview(q, away, q) == "in_zone_ok"
    n, rec = ev[-1]
    assert n == "v9_f7_allowed" and rec["kind"] == "in_zone_ok" and rec["v8_would_stop"] is True
    assert rec["s_dir"] > 0 and rec["n_dir_pairs"] >= 1 and rec["fine_min"] == round(fd.d, 5)
    assert rec["ref"] == round(d0, 5) and rec["d_zero"] == round(d0, 5) and rec["d_pred"] > rec["d_now"]
    assert rec["f_pred"] > rec["f_now"] and rec["seg_step"] == 0 and "step" not in rec and "event" not in rec
    n_ev = len(ev)
    assert g.preview(q, toward, q) == "worse_than_coast" and len(ev) == n_ev  # stops are logged by stop()
    assert g.last["d_pred"] < d0 - P.noise_m and g.last["s_dir"] < 0
    assert g.stop("worse_than_coast") == "worse_than_coast"
    n, rec = ev[-1]
    assert n == "v9_f7_stopped" and rec["kind"] == "worse_than_coast" and rec["pair"] == "panda_link1-panda_link5"
    assert rec["d_pred"] < rec["d_now"] and rec["f9_biased"] is False and rec["actions"] == 0
    assert g.preview(q, q, q) == "coast" and ev[-1][1]["kind"] == "coast"     # coasting inside Z: allowed, logged
    # escape step executed exactly as predicted: not stopped, still in the band -> measured_in_band
    assert g.preview(q, away, q) == "in_zone_ok"
    assert g.measured(away) is None
    n, rec = ev[-1]
    assert n == "v9_f7_allowed" and rec["kind"] == "measured_in_band" and rec["v8_would_stop"] is True
    assert g.actions == 1 and g.d_entry == d0 and rec["ref"] == round(d0, 5) and rec["bound"] == round(d0, 5)
    # a step that ends below the entry clearance minus noise and more than noise below its plain coast's prediction
    # (here the coast at `away` itself) -> measured_worse (post-step stop)
    assert g.preview(away, away, away) == "coast"
    deep = q.copy()
    deep[:7] -= 0.004 * u
    assert g.measured(deep) == "measured_worse"
    assert ev[-1][0] == "v9_f7_stopped" and ev[-1][1]["kind"] == "measured_worse" and ev[-1][1]["actions"] == 2
    assert ev[-1][1]["bound"] == round(sg.distance(away).d, 5) and ev[-1][1]["ref"] == round(d0, 5)

    # entered_band: the look-ahead said "clear", the measured state is in the band
    ev.clear()
    q_far, q_in = q9_of("s1b_putmugs_1296"), q9_of("s1b_putmugs_1331")
    g = se.SegmentGuard(sg, rm, P, "move_relative", log)
    assert g.start(q_far) is None and ev == [] and not g.inside()
    q_step = q_far.copy()
    q_step[0] += 0.002
    assert g.preview(q_far, q_step, q_far) == "clear" and ev == []
    assert g.measured(q_in) == "entered_band"
    assert ev[-1][0] == "v9_f7_stopped" and ev[-1][1]["kind"] == "entered_band"

    # outside the zone, a command entering it is scaled to the largest fraction that keeps d12 >= zone_m
    ev.clear()
    q0, q1 = q9_of("s1b_takemugs_638"), q9_of("s1b_takemugs_657")
    q_now, q_pred = q0 + 0.85 * (q1 - q0), q0 + 0.90 * (q1 - q0)
    g = se.SegmentGuard(sg, rm, P, "move_relative", log)
    assert g.start(q_now) is None and not g.inside()
    assert g.preview(q_now, q_pred, q_now) == "enter_zone" and ev == []
    s = g.scale(lambda s: q_now + s * (q_pred - q_now))
    assert P.min_scale <= s < 1.0
    assert sg.distance(q_now + s * (q_pred - q_now)).d >= P.zone_m
    assert sg.distance(q_now + (s + 1 / 32) * (q_pred - q_now)).d < P.zone_m
    g.scaled(s, joint_blocked=False, obstacle_stop=False)
    n, rec = ev[-1]
    assert n == "v9_f7_scaled" and rec["decision"] == "scaled" and rec["scale"] == round(s, 6)
    assert rec["d_pred_scaled"] >= round(P.zone_m, 5) > rec["d_pred_full"] and g.d_pred >= P.zone_m
    assert g.measured(q_now + s * (q_pred - q_now)) is None


class _StubGuard:
    """Stands in for DroidSelfCollisionCheck: a state is identified by q9[0]; TABLE[id] = (d12, fine, extra pairs)."""

    def __init__(self, table):
        self.table = table

    def _sd(self, d, cap, pair=(1, 5)):
        return SelfDistance(min(d, cap), pair if d < cap else None, np.zeros(3), np.full(3, d))

    def distance(self, q, cap=0.06):
        return self._sd(self.table[round(float(q[0]), 6)][0], cap)

    def clearance(self, q, cap=0.06, window=None, slack=0.0045, spacing=0.003, fine_cap=0.03, d12=None):
        d, f, extra = (self.table[round(float(q[0]), 6)] + ((),))[:3]
        fine = self._sd(f, fine_cap)
        pairs = None if window is None else [fine] + [self._sd(x, fine_cap, pair=(2, 6)) for x in extra]
        return se.SelfClearance(self._sd(d, cap), fine, pairs)

    def pair_name(self, pair):
        return None if pair is None else f"b{pair[0]}-b{pair[1]}"


class _StubModel:
    arm_chain = tuple(range(6))
    body_names = ["panda_link0", "panda_link1", "panda_link2", "panda_link3", "panda_link4", "panda_link5",
                  "left_outer_finger"]


def _q(i):
    q = np.zeros(9)
    q[0] = i
    q[7], q[8] = 0.04, -0.04
    return q


def test_f7_preview_decision_table(monkeypatch):
    """Every SegmentGuard verdict on stub clearances (mm), DECISIONS D27: the look-ahead outside Z against the coast
    passed (the plain coast); inside Z a step is allowed iff its d12 stays >= the segment-entry d12 - noise and >= the
    floor, or is no worse (eps) than the plain coast, else floor / worse_than_coast (moving) or hold_worse (hold); the
    directional value (every window pair) and the fine metric are logged, never refusals; coast; the measured rules
    and the segment-entry clearance; the ReliefRatchet."""
    T = {}

    def state(i, d, f, extra=()):
        T[round(float(i), 6)] = (d / 1000.0, f / 1000.0, tuple(x / 1000.0 for x in extra))
        return _q(i)

    grads = {}
    monkeypatch.setattr(se, "witness_gradient", lambda rm, q9, sd: grads.get(sd.pair, np.zeros(7)))
    sg = _StubGuard(T)
    ev = []
    log = lambda n, **kw: ev.append((n, kw))
    mk = lambda skill="move_relative", **kw: se.SegmentGuard(sg, _StubModel(), replace(P, **kw), skill, log)

    out, p_far, p_clear, p_btc, z_btc, p_mom, z_mom, p_mb, z_mb, p_ez, z_ez = (
        state(1, 8, 7), state(2, 9, 8), state(3, 6, 5), state(4, 5, 4), state(5, 4.5, 4), state(6, 5, 4),
        state(7, 5.05, 4), state(8, 3.55, 3), state(9, 3.6, 3), state(10, 5, 4), state(11, 6, 5))
    g = mk()
    g.start(out)
    assert g.preview(out, p_far, out) == "clear" and g.preview(out, p_clear, out) == "clear"
    assert g.preview(out, p_btc, z_btc) == "better_than_coast" and ev[-1][1]["kind"] == "better_than_coast"
    assert g.preview(out, p_mom, z_mom) == "momentum" and ev[-1][1]["d_zero"] == 0.00505
    assert g.preview(out, p_mb, z_mb) == "momentum_band" and ev[-1][1]["v8_would_stop"] is False
    n_ev = len(ev)
    assert g.preview(out, p_ez, z_ez) == "enter_zone" and len(ev) == n_ev
    assert g.stop("enter_zone", f9_biased=True) == "preview_enter_zone"
    assert ev[-1][1]["kind"] == "preview_enter_zone" and ev[-1][1]["f9_biased"] is True
    assert ev[-1][1]["fine_min"] == 0.007                               # every pre-step event carries fine_min

    now = state(20, 3, 1.5)                                              # entry 3 mm: 2.7 mm with noise
    grads[(1, 5)] = np.r_[1.0, np.zeros(6)]                              # g . dq = dq[0] (state ids differ by 1)
    g = mk()
    assert g.start(now) is None and g.d_entry == pytest.approx(0.003)
    # clause 1: >= entry - noise and >= floor, even when worse than the plain coast
    assert g.preview(now, state(21, 2.75, 1.0), state(22, 3.5, 1.5)) == "in_zone_ok"
    rec = ev[-1][1]
    assert rec["kind"] == "in_zone_ok" and rec["ref"] == 0.003 and rec["d_zero"] == 0.0035 and rec["d_pred"] == 0.00275
    # neither clause: worse_than_coast
    assert g.preview(now, state(23, 2.65, 1.5), state(24, 3.0, 1.5)) == "worse_than_coast"
    # clause 2: no worse than the plain coast within eps (0.1 mm), even below entry - noise
    assert g.preview(now, state(25, 2.0, 1.5), state(26, 2.08, 1.5)) == "in_zone_ok"
    assert g.preview(now, state(27, 2.0, 1.5), state(28, 2.15, 1.5)) == "worse_than_coast"
    # floor: below 1 mm and worse than the plain coast; allowed when the coast goes there too
    assert g.preview(now, state(29, 0.8, 1.5), state(30, 2.0, 1.5)) == "floor"
    assert g.preview(now, state(31, 0.8, 1.5), state(32, 0.85, 1.5)) == "in_zone_ok"
    # the directional value on every window pair (R9) and the fine metric are logged, not refusals (D27.3)
    two = state(40, 3, 1.5, extra=(2.2,))
    grads[(2, 6)] = np.r_[-1.0, np.zeros(6)]
    p, z = state(42.00003, 2.9, 0.1), state(42, 3, 1.5)
    assert g.preview(two, p, z) == "in_zone_ok"
    assert g.last["n_dir_pairs"] == 2 and g.last["s_dir"] < -P.dir_eps_m and ev[-1][1]["f_pred"] == 0.0001
    # coast inside Z: always allowed and logged
    assert g.preview(now, now, now) == "coast" and ev[-1][1]["kind"] == "coast"
    # hold skills (D27.4): the same rule against the plain hold, hold_worse; no directional value
    gh = mk("wait")
    gh.start(now)
    assert gh.preview(now, state(60, 2.65, 1.5), state(59, 3.0, 1.5)) == "hold_worse"
    assert gh.preview(now, state(61, 2.75, 0.2), state(59, 3.0, 1.5)) == "in_zone_ok"
    assert ev[-1][1]["s_dir"] is None and "s_dir" not in gh.last
    assert gh.preview(now, state(62, 0.9, 0.2), state(63, 0.95, 1.5)) == "in_zone_ok"   # no worse than the hold
    assert gh.preview(now, state(64, 0.9, 1.5), state(65, 1.2, 1.5)) == "hold_worse"    # below the floor and the hold
    assert gh.relief(now, np.eye(6, 7), 0.025) is None and gh.relief_skip == "hold"

    # measured rule (D27.3, d12): below entry - noise (or the floor) and more than noise below the plain coast's
    # predicted d12 of the step (`bound`)
    g = mk()
    g.start(now)
    assert g.preview(now, state(70, 2.8, 1.5), state(69, 3.0, 1.5)) == "in_zone_ok"   # plain coast 3.0 mm
    assert g.measured(state(71, 2.75, 1.5)) is None                                    # >= entry - noise
    assert g.preview(state(71, 2.75, 1.5), state(72, 2.0, 1.5), state(72.5, 2.05, 1.5)) == "in_zone_ok"
    assert g.measured(state(73, 1.8, 1.5)) is None                                     # within noise of 2.05
    assert g.preview(state(73, 1.8, 1.5), state(74, 1.8, 1.5), state(74.5, 1.85, 1.5)) == "in_zone_ok"
    assert g.measured(state(75, 1.5, 1.5)) == "measured_worse"                         # < 2.7 and < 1.85 - 0.3
    rec = ev[-1][1]
    assert rec["kind"] == "measured_worse" and rec["ref"] == 0.003 and rec["bound"] == 0.00185 and rec["actions"] == 3
    g = mk()
    g.start(state(76, 1.2, 0.5))                                                       # entry 1.2 mm
    assert g.preview(state(76, 1.2, 0.5), state(77, 1.1, 0.5), state(77.5, 1.3, 0.5)) == "in_zone_ok"
    assert g.measured(state(78, 0.95, 0.5)) == "measured_worse"                        # below the floor, < 1.3 - 0.3
    # the segment-entry clearance: the first in-zone measured state when the segment starts outside; leaving Z resets
    g = mk()
    g.start(out)
    assert g.d_entry is None
    assert g.preview(out, state(80, 3.7, 1), state(81, 3.75, 1)) == "momentum_band"
    assert g.measured(state(82, 3.5, 1)) is None and g.d_entry == pytest.approx(0.0035)   # predicted 3.7: noise
    assert g.preview(state(82, 3.5, 1), state(83, 3.25, 1), state(83.5, 3.4, 1)) == "in_zone_ok"
    assert g.measured(state(84, 7, 6)) is None and g.d_entry is None
    # entered_band only when the look-ahead missed by more than noise_m
    g = mk()
    g.start(out)
    assert g.preview(out, state(85, 6, 5), out) == "clear"
    assert g.measured(state(86, 3.5, 1)) == "entered_band"

    # ReliefRatchet through measured(): relieved steps without progress switch relief off after relief_patience
    J = np.c_[np.eye(6), np.zeros(6)]                                                   # joint 7 is the null space
    grads[(1, 5)] = np.r_[np.zeros(6), 1.0]
    g = mk(relief_rad=0.1, relief_patience=3)
    cur = state(100, 3, 1.5)
    g.start(cur)
    for k in range(3):
        assert g.relief(cur, J, 0.0) is not None and g.relief_info["null_norm"] == pytest.approx(1.0)
        assert g.preview(cur, state(101 + k, 3, 1.6), state(100.5 + k, 3, 1.5), relief_rad=0.1) == "in_zone_ok"
        cur = state(101 + k, 3, 1.6)
        assert g.measured(cur) is None                                                  # 1.6 <= 1.5 + 0.3: no progress
    assert not g.ratchet.active and g.ratchet.best == pytest.approx(0.0015)
    assert g.relief(cur, J, 0.0) is None and g.relief_skip == "ratchet"
    g = mk(relief_rad=0.0)
    g.start(now)
    assert g.relief(now, J, 0.0) is None and g.relief_skip == "off"
    g = mk(relief_rad=0.1)
    g.start(out)
    assert g.relief(out, J, 0.0) is None and g.relief_skip == "outside"
    assert all("step" not in kw and "event" not in kw and "t" not in kw for _, kw in ev)
    assert all(kw["decision"] in ("allowed", "scaled", "stopped", "info") for _, kw in ev)


def test_f7_segment_guard_logging_never_raises(rm, sg):
    def bad_log(name, **kw):
        raise RuntimeError("log down")

    g = se.SegmentGuard(sg, rm, P, "move_relative", bad_log)
    q = q9_of("s1b_takemugs_657")
    assert g.start(q) is None and g.preview(q, q, q) == "coast"
    assert [e[0] for e in g.log_errors] == ["v9_f7_segment_start", "v9_f7_allowed"]


def test_wrist_residual_on_sagging_plant(rm, sg):
    """F7-33 (pure part): a plant whose J5-J7 equilibrium sags 40 mrad below the command (holding) against the plain
    joint-PD predictor; with the EMA residual (R10) the d12 preview error is <= 0.3 mm from the second step on
    (without it, it is larger); the residual resets on a grip change and is not used with an empty hand."""
    cm = DroidControllerModel(rm)
    sag = np.r_[np.zeros(4), 0.04, 0.04, 0.04]
    q = q9_of("s2_takemugs_1145")
    finger = q[7]
    q7, qd7 = q[:7].copy(), np.zeros(7)
    fd = sg.fine_distance(q)
    u = se.witness_gradient(rm, q, fd)
    u = u / np.linalg.norm(u)
    res = se.WristResidual(P)
    assert res.on_segment(("mug", "close")) is False and res.applied() is None
    plain_err, corr_err = [], []
    for k in range(8):
        q_cmd = q7 + 0.004 * u                       # a moving command away from the contact
        q_pred, _ = cm.predict_joint_step(q7, qd7, q_cmd)
        q_true, qd7 = cm.predict_joint_step(q7, qd7, q_cmd, tau_load=cm.kp_q * sag)
        d_true = sg.distance(se.full_q(q_true, finger)).d
        plain_err.append(abs(sg.distance(se.full_q(q_pred, finger)).d - d_true))
        corr_err.append(abs(sg.distance(se.full_q(res.correct(q_pred), finger)).d - d_true))
        res.update(q_true, q_pred, holding=True)
        q7 = q_true
    assert max(corr_err[1:]) <= 0.0003 and max(plain_err) > 0.0003
    assert len(res.applied()) == 3 and all(x < 0 for x in res.applied())
    q9c = res.correct(se.full_q(q7, finger))
    assert np.array_equal(q9c[:4], q7[:4]) and np.array_equal(q9c[7:], [finger, -finger])
    assert res.on_segment(("mug", "close")) is False and res.e is not None             # same grip: kept
    assert res.on_segment((None, "open")) is True and res.e is None                    # grip change: reset
    res.update(q7, q7 + 0.01, holding=True)
    res.update(q7, q7, holding=False)                                                   # empty hand: reset, unused
    assert res.e is None and res.correct(q9c) is q9c and res.applied() is None
    # SegmentGuard judges corrected copies and logs the residual it applied
    res.update(q7 + np.r_[0, 0, 0, 0, 0.001, 0.001, 0.001], q7, holding=True)
    ev = []
    g = se.SegmentGuard(sg, rm, P, "move_relative", lambda n, **kw: ev.append((n, kw)), resid=res)
    g.start(q)
    assert g.preview(q, q, q) == "coast" and ev[-1][1]["resid_applied"] == [0.001, 0.001, 0.001]
