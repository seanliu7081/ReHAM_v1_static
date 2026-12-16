"""Regression coverage for profile boundaries and combinations on CPU."""
from dataclasses import replace
import time

import numpy as np
import pytest
import torch

from traceplan import TraceService
from traceplan import synthetic as S
from traceplan.contract import ArmResult
from traceplan.service import _Plan
from traceplan.support import support_distance, support_witness


def _compile(scene, req, **options):
    svc = TraceService(dict(device="cpu", **options))
    plan = _Plan(svc, req, scene["snap"], S.trivial_arm_check, None, time.perf_counter())
    return plan.candidate(0, req.ends[0])


def test_support_clearance_applies_to_grid_and_dense_path_below_table_height():
    xy = (.10, .32, -.20, .20)
    x = np.array([[.36, .0, -.01], [.20, .0, -.01], [.35, .0, .04]])
    np.testing.assert_allclose(support_distance(x, 0., xy), [.04, -.01, .05])
    np.testing.assert_allclose(support_distance(torch.from_numpy(x), 0., xy).numpy(), [.04, -.01, .05])
    np.testing.assert_allclose(support_witness(x[2], 0., xy), [.32, 0., 0.])
    scene = S._scene("side", S.box_scene(table_z=.2), [.50, -.12, .16], [.5, .10, .16])
    req = S.make_request(scene, mode="straight")
    svc = TraceService({"device": "cpu"})
    snap = scene["snap"]
    assert svc.plan(req, snap, S.trivial_arm_check).result == "no_path"
    bounded = replace(snap, meta={"table_xy": xy})
    result = svc.plan(req, bounded, S.trivial_arm_check)
    assert result.result == "certified"
    assert all(r["max_violation"] <= 1 for r in result.report if r["prim"] == "plane_clearance")


def test_per_request_floor_overrides_do_not_mutate_companions_or_default():
    target = dict(id="target", center=[.5, .0, .06], half=[.042, .03, .05])
    scene = S._scene("grasp", S.box_scene(boxes=[target]), [.5, -.06, .4], [.5, 0., .1])
    end = replace(scene["ends"][0], approach=np.array([0., 0., -1.]), standoff=0., entity="target")
    req = S.make_request(scene, ends=[end])
    svc = TraceService(dict(device="cpu", zone_acceptance=True, cache_exact_queries=True))
    for override, active in [({}, True), ({"zone_acceptance": False}, False), ({}, True)]:
        plan = _Plan(svc, replace(req, meta=override), scene["snap"], S.trivial_arm_check, None, time.perf_counter())
        terms = {t.id: t for t in plan.candidate(0, end).program.terms}
        for name in ("clear_finger", "clear_finger_except_target", "plane_finger"):
            assert terms[name].args.get("zone_acceptance", 0.) == (terms[name].sigma if active else 0.)
        assert "zone_acceptance" not in terms["reach"].args
    assert all("zone_acceptance" not in t.args for t in req.terms)
    unpaired = _compile(scene, req, contact_companions=False)
    assert all("parent" not in t.args for t in unpaired.program.terms)


def test_standoff_clipping_and_rejection_are_profile_controlled():
    scene = S._scene("approach", S.box_scene(), [.33, -.12, .24], [.35, .10, .24])
    end = replace(scene["ends"][0], approach=np.array([0., 0., -1.]), standoff=(0., .01))
    req = S.make_request(scene, mode="straight", ends=[end])
    assert _compile(scene, req).standoff == pytest.approx(.01)
    resp = TraceService({"device": "cpu", "clip_standoff": False}).plan(req, scene["snap"], S.trivial_arm_check)
    assert resp.result == "no_path"
    assert resp.stats["ends_dropped"] == [{"end": 0, "why": "empty_standoff_range"}]


def test_grouped_posture_retry_disables_lazy_first_and_rechecks_self_collision():
    scene = S._scene("same_end", S.box_scene(), [.33, -.12, .24], [.35, .10, .24])
    first = scene["ends"][0]
    ends = [first, replace(first, q=np.r_[.5, np.zeros(6)])]
    req = S.make_request(scene, mode="straight", ends=ends, meta={"pose_search": {"posture_retry": 1}})
    seen = []

    def arm_check(R, p, t, q):
        seen.append(q[-1, 0])
        if q[-1, 0] < .1:
            return ArmResult(False, q, reason="self_collision", detail={"group": "arm"})
        return ArmResult(True, q)

    svc = TraceService({"device": "cpu", "lazy_first_end": True, "cache_exact_queries": True})
    response = svc.plan(req, scene["snap"], arm_check)
    assert response.result == "certified" and response.end_index == 1
    assert response.stats["n_poses"] == 1 and response.stats["candidates_tried"] == 1
    assert seen == [0., .5]
