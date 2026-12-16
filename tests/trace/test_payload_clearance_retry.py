"""Strict carry retry on the original scene, constraints and absolute deadline."""
import time

import numpy as np
import pytest
import torch

from traceplan import service, synthetic as S
from traceplan.contract import ArmResult, GROUPS, Spheres, Term
from traceplan.retry_certificate import payload_lift
from traceplan.service import TraceService, _Plan
from traceplan.spline import basis_matrix


DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))]


def case(*, unknown_z=.235, ceiling=None, device="cpu"):
    unknown = [dict(center=[.285, .005, unknown_z], half=[.012, .01, .008])]
    boxes = [] if ceiling is None else [
        dict(id="shelf", center=[.285, .005, ceiling + .002], half=[.012, .011, .002])]
    snap = S.box_scene(boxes=boxes, unknown=unknown, bounds=((.10, -.2, .0), (.46, .2, .45)))
    term = Term("visibility", "clearance",
                {"body": "payload", "field": {"unknown": True}, "margin": .007, "zone": .05},
                "ineq", "require", sigma=.002, src="perception", level="strict", relax_to="slow",
                param="margin", unit="m")
    payload = Spheres(np.array([[0., 0., .05]]), np.array([.004]), np.array([GROUPS.index("payload")]))
    scene = S._scene("carry", snap, [.285, -.12, .3], [.285, .12, .3], holding="load", payload=payload)
    scene["bodies"] = payload
    req = S.make_request(scene, terms=S.safety_terms(payload, "load", snap.table_z) + [term],
                         budget_ms=5000.)
    plan = _Plan(TraceService({"device": device, "search": {"H": 1}}), req, snap, S.trivial_arm_check,
                 None, time.perf_counter())
    c = plan.candidate(0, req.ends[0])
    obj, sp = plan.objective(c, 11)
    th = sp.straight_theta()
    rows = obj.dense_report(th)["rows"]
    assert [r["term"] for r in service._violated(rows)] == ["visibility"]
    return plan, (c, obj, sp, th, rows)


@pytest.mark.parametrize("device", DEVICES)
def test_one_voxel_translation_keeps_endpoints_tangents_rotation_and_constraints(device):
    plan, best = case(device=device)
    c, obj, sp, th, rows = best
    th[3*sp.n_ctrl:] = torch.linspace(-.1, .1, 3*sp.n_ctrl, device=device)
    saved = th.clone()
    trial = payload_lift(plan.req, plan.snap, obj, sp, th, rows)
    assert torch.equal(saved, th)
    assert torch.equal(th[3*sp.n_ctrl:], trial[3*sp.n_ctrl:])
    change = (trial - th)[:3*sp.n_ctrl].cpu().numpy().reshape(-1, 3)
    assert not change[:, :2].any() and not change[[0, -1]].any()
    active = basis_matrix([rows[-1]["at_t"]], sp.K)[0, 1:-1] > 0.
    active[0] = active[-1] = False
    np.testing.assert_allclose(change[:, 2], active * plan.snap.res, atol=3.e-8)
    ts = np.linspace(0., 1., 128)
    R, p = sp.sample_np(th, ts)
    R2, p2 = sp.sample_np(trial, ts)
    np.testing.assert_array_equal(R2, R)
    np.testing.assert_array_equal(p2[[0, -1]], p[[0, -1]])
    assert (p2[:, 2] - p[:, 2]).max() == pytest.approx(plan.snap.res, abs=3.e-8)
    assert obj.terms[-1].role == "require" and obj.terms[-1].level == "strict"


@pytest.mark.parametrize("exclude", ["empty", "straight", "contact", "unpinned", "terminal", "start", "end",
                                     "hand", "solid", "safety", "other_failure", "slow", "pass", "no_plane",
                                     "invalid_time", "invalid_voxel", "invalid_violation"])
def test_no_ineligible_detour(exclude):
    plan, (_, obj, sp, th, rows) = case()
    term = obj.terms[-1]
    if exclude == "empty":
        plan.req.holding = None
    elif exclude == "straight":
        plan.req.mode = "straight"
    elif exclude == "contact":
        obj.program.allow_contact = [dict(body="finger", entity="goal")]
    elif exclude == "unpinned":
        sp = sp.like(pin_end=False)
    elif exclude == "terminal":
        term.scope = "terminal"
    elif exclude in ("start", "end", "invalid_time"):
        rows[-1]["at_t"] = {"start": 0., "end": 1., "invalid_time": np.nan}[exclude]
    elif exclude == "hand":
        term.args["body"] = "finger"
    elif exclude == "solid":
        term.args["field"]["unknown"] = False
    elif exclude == "safety":
        term.role = rows[-1]["role"] = "safety"
    elif exclude == "other_failure":
        rows[0]["max_violation"] = 1.01
    elif exclude == "slow":
        term.level = "slow"
    elif exclude == "pass":
        rows[-1]["max_violation"] = 1.
    elif exclude == "no_plane":
        plan.snap.table_z = None
    elif exclude == "invalid_voxel":
        plan.snap.res = np.nan
    elif exclude == "invalid_violation":
        rows[-1]["max_violation"] = np.nan
    assert payload_lift(plan.req, plan.snap, obj, sp, th, rows) is None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grouped", [True, False])
@pytest.mark.parametrize("cut", [False, True])
def test_only_completed_search_gets_one_new_dense_arm_and_retime(monkeypatch, device, grouped, cut):
    plan, _ = case(device=device)
    if grouped:
        plan.req.meta["pose_search"] = dict(seeds=1)
    calls = []

    def search(obj, sp, seeds, *args, **kwargs):
        # Reproduce a converged path that clips only the unobserved slab.
        calls.append("search")
        obj.spline = sp = sp.like(K=11)
        return sp, sp.straight_theta()[None], None, dict(levels_run=4, cut=cut)

    def arm(R, p, s, q):
        calls.append("arm")
        assert len(p) == plan.n_dense and p[:, 2].max() == pytest.approx(.31)
        return ArmResult(True, q)

    plan.arm = arm
    monkeypatch.setattr(service, "continuation", search)
    result = plan.run()
    if cut:
        assert result.result == "no_path" and result.stats["budget_exhausted"]
        assert "payload_lift" not in result.stats and calls == ["search"]
        return
    assert result.result == "certified" and calls == ["search", "arm"]
    assert result.stats["payload_lift"]["status"] == "certified"
    assert result.stats["diagnose_probes"] == 0
    assert result.timed is not None and result.timed.t[-1] > 0.
    assert not service._violated(result.report)
    assert next(x for x in result.report if x["term"] == "visibility")["role"] == "require"


@pytest.mark.parametrize("reject_arm", [False, True])
def test_one_eligible_smallest_detour_keeps_ranked_diagnostic(monkeypatch, reject_arm):
    from copy import copy

    plan, (candidate, obj, sp, th, rows) = case()
    failures = []
    for index, loss in enumerate([1.34, 1.001, 1.00204, 1.00203, 1.00203]):
        c = copy(candidate)
        c.index = index
        # The smallest violation is at an endpoint, so it cannot be repaired.
        r = rows[:-1] + [dict(rows[-1], max_violation=loss, at_t=1. if index == 1 else rows[-1]["at_t"])]
        failures.append(dict(group=[c], fail=(c, obj, sp, th, r, None), levels_run=4, cut=False, ms=1.))
    original = plan.report_pose(failures)
    assert original[0].index == 0
    checked = []
    certify = plan.certify

    def check(objective, trial, end, report):
        checked.append(end.index)
        return certify(objective, trial, end, report)

    def diagnose(best, search):
        assert best is original and search
        return plan.resp("no_path")

    if reject_arm:
        plan.arm = lambda R, p, s, q: ArmResult(False, q, "arm_clearance", .5, -.001)
    monkeypatch.setattr(plan, "certify", check)
    monkeypatch.setattr(plan, "diagnose", diagnose)
    response = plan.finish_search(original, failures)
    assert checked == [3]  # use the unrounded loss, with stable rank for ties
    assert response.stats["payload_lift"]["end"] == 3
    if reject_arm:
        assert response.result == "no_path" and "arm" not in response.stats
    else:
        assert response.result == "certified" and response.end_index == 3


@pytest.mark.parametrize("blocked", ["arm", "ceiling", "unknown", "cut"])
def test_failed_retry_diagnoses_original_path_without_relaxation(monkeypatch, blocked):
    plan, best = case(unknown_z=.24 if blocked == "unknown" else .235,
                      ceiling=.274 if blocked == "ceiling" else None)
    plan.stats["budget_exhausted"] = blocked == "cut"
    calls = []

    def arm(R, p, s, q):
        calls.append("arm")
        return ArmResult(False, q, "arm_clearance", .51, -.001)

    def diagnose(original, search):
        assert original is best and search
        calls.append("diagnose")
        return plan.resp("no_path")

    plan.arm = arm
    monkeypatch.setattr(plan, "diagnose", diagnose)
    result = plan.finish_search(best)
    assert result.result == "no_path" and result.timed is None
    assert calls == (["arm", "diagnose"] if blocked == "arm" else ["diagnose"])
    assert "arm" not in result.stats
    if blocked == "cut":
        assert "payload_lift" not in result.stats
    else:
        reason = {"arm": "arm:arm_clearance", "ceiling": "terms:clear_payload",
                  "unknown": "terms:visibility"}[blocked]
        assert result.stats["payload_lift"]["status"] == reason
    assert best[1].terms[-1].role == "require" and best[-1][-1]["max_violation"] > 1.


@pytest.mark.parametrize("expire", ["before", "dense", "arm"])
def test_deadline_at_any_gate_never_returns_a_late_path(monkeypatch, expire):
    plan, best = case()
    now = [plan.deadline - 1.]
    monkeypatch.setattr(service, "time", type("Clock", (), {"perf_counter": lambda: now[0]}))
    calls = []
    actual_dense = plan.dense

    def dense(obj, th):
        calls.append("dense")
        if expire == "dense":
            now[0] = plan.deadline
        return actual_dense(obj, th)

    def arm(R, p, s, q):
        calls.append("arm")
        now[0] = plan.deadline
        return ArmResult(True, q)

    if expire == "before":
        now[0] = plan.deadline
    plan.dense, plan.arm = dense, arm
    result = plan.finish_search(best)
    assert result.result == "no_path" and result.stats["stage"] == "budget"
    assert result.timed is None and result.quote is None
    assert calls == {"before": [], "dense": ["dense"], "arm": ["dense", "arm"]}[expire]
