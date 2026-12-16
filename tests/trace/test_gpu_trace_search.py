"""Equivalence gates for the opt-in compiled corridor and graph search."""
import time

import numpy as np
import pytest
import torch

from traceplan.certify import certify
from traceplan.contract import Term
try:
    from traceplan.fast_search import astar
except (ImportError, AttributeError):
    astar = None
from traceplan.program import Program, run_program_tests
from traceplan.scene import device_snapshot, trilinear_np
from traceplan.search import CFG, _astar, astar_paths
from traceplan.service import TraceService, _Plan
from traceplan.spline import SE3Spline
from traceplan.synthetic import make_request, standard_scenes, trivial_arm_check


def test_trilinear_certificate_matches_cast_then_interpolate():
    from scipy import ndimage
    snap = standard_scenes()["S1"]["snap"]
    rng = np.random.default_rng(12)
    grid = rng.normal(size=snap.shape).astype(np.float32)
    pts = snap.origin + rng.uniform(-3, np.array(snap.shape) + 3, (5120, 3)) * snap.res
    idx = (pts - snap.origin) / snap.res - 0.5
    orig = ndimage.map_coordinates(grid.astype(np.float64), idx.T, order=1, mode="nearest")
    orig[pts[:, 2] >= snap.origin[2] + grid.shape[2] * snap.res] = 1.0
    np.testing.assert_array_equal(orig, trilinear_np(device_snapshot(snap, "cuda:0"), grid, pts))


def test_batched_zone_clearances_identical_to_per_group_queries():
    sc = standard_scenes()["S4"]
    req = make_request(sc)
    plans = [_Plan(TraceService({"device": "cpu", "gpu_trace": on}), req, sc["snap"], trivial_arm_check,
                   None, time.perf_counter()) for on in (True, False)]
    for pose in (sc["start"], {"R": sc["ends"][0].R, "p": sc["ends"][0].p}):
        for t in req.terms:
            if t.prim in ("clearance", "plane_clearance"):
                assert plans[0].group_clear(t, pose) == plans[1].group_clear(t, pose)


@pytest.mark.skipif(astar is None, reason="optional compiled A* unavailable")
def test_numba_astar_matches_reference():
    rng = np.random.default_rng(42)
    for _ in range(8):
        cost = rng.choice([1., 2., 30., np.inf], (12, 17, 9))
        s, g = rng.integers(cost.shape), rng.integers(cost.shape)
        for limit in (3, cost.size):
            a, b = (fn(cost, s, g, 1.5, limit) for fn in (_astar, astar))
            if a is None:
                assert b is None
            else:
                np.testing.assert_array_equal(a, b)


@pytest.mark.skipif(astar is None, reason="optional compiled A* unavailable")
@pytest.mark.parametrize("case", ["S1", "S2", "S3", "S4", "S5", "S6"])
def test_numba_diverse_corridors(case):
    sc = standard_scenes()[case]
    args = sc["snap"], sc["start"]["p"], sc["ends"][0].p, 0.04, 3
    orig, compiled = (astar_paths(*args, dict(CFG, gpu_trace=fast)) for fast in (False, True))
    assert len(orig) == len(compiled) == 3
    np.testing.assert_array_equal(orig[0], compiled[0])
    assert len({p.tobytes() for p in compiled}) == 3
    for a, b in zip(orig, compiled):
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a[[0, -1]], b[[0, -1]])
        assert np.max(np.abs(np.diff(b[1:-1], axis=0))) <= CFG["astar_res"] + 1e-12
        assert np.linalg.norm(np.diff(b, axis=0), axis=-1).sum() <= 1.25 * np.linalg.norm(np.diff(a, axis=0), axis=-1).sum()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_program_findings_are_identical():
    sc = standard_scenes()["S1"]
    st, e = sc["start"], sc["ends"][0]
    terms = [Term("static", "above", {"a": "payload.base", "b": "block.top_center", "h": 0.0}, "ineq", "prefer"),
             Term("literal", "reach_point", {"a": "eef", "b": [0.45, 0.15, 0.22]}, "eq", "prefer", "terminal"),
             Term("start", "above", {"a": "eef", "b": "block.top_center", "h": 0.4}, "ineq", "require")]
    p = Program(sc["terms"] + terms, sc["holding"])
    def check(device):
        def make():
            return SE3Spline(st["R"], st["p"], e.R, e.p, 4, False, device=device, dtype=torch.float64)
        return run_program_tests(p, sc["snap"], make, sc["bodies"], np.random.default_rng(123),
                                 allow_flat_harness_terms=False)
    cpu, gpu = check("cpu"), check("cuda")
    assert {row["test"] for row in cpu} >= {"invariance", "theta_dependence", "start_feasibility"}
    assert cpu == gpu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_graphed_search_passes_original_cpu_certificate():
    sc = standard_scenes()["S2"]
    req = make_request(sc, seed=0, budget_ms=60_000)
    r = TraceService({"device": "cuda:0", "gpu_trace": True}).plan(req, sc["snap"], trivial_arm_check)
    assert r.result == "certified" and r.stats["stage"] == "search"
    assert r.stats["graph_replays"] > r.stats["graph_captures"] > 0
    assert not r.stats.get("graph_fallbacks", 0)
    # Reconstruct from the wire-format spline against the CPU source snapshot.
    cpu = _Plan(TraceService({"device": "cpu"}), req, sc["snap"], trivial_arm_check, None, time.perf_counter())
    cand = cpu.candidate(r.end_index, req.ends[r.end_index])
    sp, theta = SE3Spline.from_dict(r.spline)
    obj, _ = cpu.objective(cand, sp.K)
    obj.spline = sp
    seen = []
    def arm(R, p, ts, qref):
        seen.append((len(ts), R.dtype, p.dtype))
        return trivial_arm_check(R, p, ts, qref)
    accepted, cert = certify(obj, theta, req, cand, arm, 128)
    assert accepted and cert["timed"] is not None
    assert seen == [(128, np.float64, np.float64)]
