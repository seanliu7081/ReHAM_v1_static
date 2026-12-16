from dataclasses import replace

import numpy as np
import pytest

from traceplan import service
from traceplan.contract import ArmResult, Term
from traceplan.synthetic import _scene, box_scene, make_request, trivial_arm_check


@pytest.fixture(scope="module")
def corridor():
    return _scene("corridor", box_scene(), [0.32, -0.14, 0.35], [0.40, 0.15, 0.34])


def request(corridor, mode="straight", terms=()):
    a = corridor["ends"][0]
    b = replace(a, p=a.p + [0.02, -0.02, 0])
    return make_request(corridor, ends=[a, b], terms=corridor["terms"] + list(terms), mode=mode)


def test_lazy_ties_check_preferred_goal_first(corridor):
    req = request(corridor)
    ik, arm = [], []
    def posture(R, p, q):
        ik.append(p.copy())
        return True, q
    def arm_check(R, p, ts, q):
        arm.append(p.copy())
        return trivial_arm_check(R, p, ts, q)
    svc = service.TraceService({"device": "cpu", "lazy_first_end": True})
    res = svc.plan(req, corridor["snap"], arm_check, posture)
    assert res.result == "certified" and res.end_index == 0 and res.stats["ends_unscreened"] == 1
    assert len(ik) == len(arm) == 1 and np.array_equal(ik[0], req.ends[0].p)


def test_lazy_failed_straight_falls_back_without_rechecking(corridor):
    req = request(corridor)
    arm_calls = []
    def arm_check(R, p, ts, q):
        arm_calls.append(p.copy())
        if np.allclose(p[-1], req.ends[0].p):
            return ArmResult(False, q, "arm_clearance")
        return trivial_arm_check(R, p, ts, q)
    svc = service.TraceService({"device": "cpu", "lazy_first_end": True})
    res = svc.plan(req, corridor["snap"], arm_check)
    assert (res.result, res.end_index, res.stats["candidates_tried"]) == ("certified", 1, 2)
    assert len(arm_calls) == 2


def test_lazy_positive_score_obeys_stable_terminal_ranking(corridor):
    term = Term("preferred_reach", "reach_point", {"a": "eef", "b": "start"}, "eq", "prefer",
                "terminal", .001)
    req = request(corridor, terms=[term])
    for lazy in (False, True):
        svc = service.TraceService({"device": "cpu", "lazy_first_end": lazy})
        res = svc.plan(req, corridor["snap"], trivial_arm_check)
        assert (res.result, res.end_index) == ("certified", 1)


@pytest.mark.parametrize("accept_seed", [True, False])
def test_provided_seed_certified_before_search_and_failed_geometry_checked_once(corridor, monkeypatch, accept_seed):
    req = request(corridor, mode="trace")
    p0, pg = req.start_p, req.ends[0].p
    s = np.linspace(0, 1, 21)
    path = p0 + (pg-p0) * s[:, None]
    path[:, 2] += .05 * np.sin(np.pi * s)
    req.ends = [replace(req.ends[0], p_path=path)]
    arms, searches = [], []
    def arm_check(R, p, ts, q):
        curved = bool(p[:, 2].max() > .38)
        arms.append(curved)
        if curved and accept_seed:
            return trivial_arm_check(R, p, ts, q)
        return ArmResult(False, q, "arm_clearance")
    def continuation(obj, sp, seeds, gen, cfg, deadline, provided, **kw):
        # A budget-cut search may hand back the original provided spline, unaltered.
        searches.append(1)
        k = obj.levels[-1]["K"]
        sp = sp.like(K=k)
        obj.set_level(len(obj.levels)-1, sp)
        return sp, provided, None, {"levels_run": 0}
    monkeypatch.setattr(service, "continuation", continuation)
    svc = service.TraceService({"device": "cpu", "lazy_first_end": True, "certify_seed_first": True})
    res = svc.plan(req, corridor["snap"], arm_check)
    assert arms == [False, True]
    if accept_seed:
        assert (res.result, res.stats["stage"]) == ("certified", "seed") and not searches
    else:
        assert res.result == "no_path" and searches == [1]


def test_later_supplied_seed_cannot_jump_a_higher_ranked_search(corridor, monkeypatch):
    req = request(corridor, mode="trace")
    s = np.linspace(0, 1, 21)
    later = req.ends[1]
    path = req.start_p + (later.p-req.start_p) * s[:, None]
    path[:, 2] += .06 * np.sin(np.pi * s)
    req.ends[1] = replace(later, p_path=path)
    attempts = []
    def arm_check(R, p, ts, q):
        curved = bool(p[:, 2].max() > .38)
        attempts.append((p[-1].copy(), curved))
        return trivial_arm_check(R, p, ts, q) if curved else ArmResult(False, q, "arm_clearance")
    def continuation(obj, sp, seeds, gen, cfg, deadline, provided, **kw):
        assert provided is None and np.allclose(sp.pg, req.ends[0].p)
        sp = sp.like(K=obj.levels[-1]["K"])
        first_path = req.start_p + (sp.pg-req.start_p) * s[:, None]
        first_path[:, 2] += .06 * np.sin(np.pi * s)
        th = sp.theta_from_path(first_path)[None]
        obj.set_level(len(obj.levels)-1, sp)
        return sp, th, None, {"levels_run": 0}
    monkeypatch.setattr(service, "continuation", continuation)
    svc = service.TraceService({"device": "cpu", "lazy_first_end": True, "certify_seed_first": True})
    res = svc.plan(req, corridor["snap"], arm_check)
    assert (res.result, res.end_index, res.stats["stage"]) == ("certified", 0, "search")
    assert len(attempts) == 3


def test_retry_dense_reuses_only_identical_geometry_and_terms(monkeypatch):
    import copy
    import time
    from traceplan.retry_certificate import check_straight_cached

    obstacle = {"id": "block", "center": [.36, 0, .31], "half": [.03, .04, .07]}
    scene = _scene("blocked", box_scene(boxes=[obstacle]), [.32, -.18, .34], [.4, .18, .34])
    svc = service.TraceService({"device": "cpu"})
    shared, arm_calls = {}, []
    def arm(*_):
        arm_calls.append(1)
        raise AssertionError("dense rejection should precede ArmClear")
    def inputs(mode, snap=None):
        req = make_request(scene, mode=mode)
        plan = service._Plan(svc, req, snap or scene["snap"], arm, None, time.perf_counter())
        c = plan.candidate(0, req.ends[0])
        obj, spline = plan.objective(c, plan.levels[0]["K"])
        return plan, obj, spline.straight_theta(), c
    def check(args):
        return check_straight_cached(*args, shared)
    base = inputs("straight")
    ok, fail = check(base)
    assert not ok and fail["reason"].startswith("terms:")
    for change in ("none", "q_reference", "threshold", "body", "start", "end", "rotation",
                   "flags", "theta", "samples", "snapshot"):
        plan, obj, theta, c = inputs("trace", copy.copy(scene["snap"]) if change=="snapshot" else None)
        if change == "q_reference":
            c.src = replace(c.src, q_path=np.ones((3, 7)))
        elif change == "threshold":
            obj.terms = [replace(obj.terms[0], sigma=obj.terms[0].sigma*1.001), *obj.terms[1:]]
        elif change == "body":
            obj.bodies = replace(obj.bodies, radii=obj.bodies.radii + 1e-8)
        elif change == "start":
            obj.start = {**obj.start, "p": obj.start["p"] + [1e-8, 0, 0]}
        elif change == "end":
            obj.end = {**obj.end, "p": obj.end["p"] + [1e-8, 0, 0]}
        elif change == "rotation":
            obj.spline.R0 = -obj.spline.R0
        elif change == "flags":
            obj.flags = {"test": {"certifiable": False}}
        elif change == "theta":
            theta[0] += 1e-4
        elif change == "samples":
            plan.n_dense += 1
        needed = []
        def original(*args):
            needed.append(1)
            return False, {"reason": "terms:changed", "report": []}
        monkeypatch.setattr(plan, "certify", original)
        check((plan, obj, theta, c))
        assert bool(needed) == (change not in ("none", "q_reference")), change


def test_retry_dense_never_stores_arm_failure(corridor):
    import time
    req = request(corridor)
    shared = {}
    arms = []
    def arm(R, p, ts, q):
        arms.append(1)
        return ArmResult(len(arms) == 2, q, None if len(arms) == 2 else "joint_limit")
    svc = service.TraceService({"device": "cpu"})
    for mode in ("straight", "trace"):
        req = replace(req, mode=mode)
        req._turbo_dense_failures = shared
        plan = service._Plan(svc, req, corridor["snap"], arm, None, time.perf_counter())
        resp, _ = plan.check_straight(plan.candidate(0, req.ends[0]))
        assert (resp is not None) == (mode == "trace")
    assert len(arms) == 2 and len(shared) == 1
