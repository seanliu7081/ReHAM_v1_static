"""Leave-one-out probes share the absolute TRACE deadline and the request accounting."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from traceplan import diagnose, search, service, solvers, synthetic
from traceplan.objective import Objective


@pytest.fixture(scope="module")
def tilted():
    return synthetic.standard_scenes()["S6"]


def run(tilted):
    # A 40 degree endpoint violates only the five degree tilt constraint.
    # Removing it succeeds, but a second independent probe is still required.
    e = tilted["ends"][0]
    path = np.linspace(tilted["start"]["p"], e.p, 12)
    terms = tilted["terms"] + [synthetic.tilt_term(level="loose", tid="safe_tilt", relax_to=None)]
    request = synthetic.make_request(tilted, budget_ms=60_000, terms=terms, ends=[replace(e, p_path=path)],
                                     meta={"pose_search": dict(seeds=2, posture_retry=2, start_slack=.8)})
    fast = dict(n_samples=8, explore_iters=(2,)*4, exploit_iters=(2,)*4)
    solver = service.TraceService(dict(device="cpu", search=fast))
    return solver.plan(request, tilted["snap"], synthetic.trivial_arm_check)


def test_complete_diagnosis_reproduces_original_quotes_and_counts_each_evaluation(tilted, monkeypatch):
    fits = []
    original = service._Plan.provided

    def fitted(plan, candidate):
        fits.append(candidate.index)
        return original(plan, candidate)

    monkeypatch.setattr(service._Plan, "provided", fitted)
    resp = run(tilted)
    # Measured on the previous unbounded solve with the same seed and scene.
    assert resp.result == "conflict" and resp.end_index == 0
    assert resp.quote == [dict(term="upright", prim="tilt_limit", level="upright", relax_to="tilted",
                               param="max", value=pytest.approx(np.deg2rad(5)),
                               needed=pytest.approx(np.deg2rad(40)), unit="rad")]
    assert [(x["term"], x["max_violation"]) for x in resp.report if x["role"] == "require"] == [
        ("upright", pytest.approx(17.5)), ("safe_tilt", 0.)]
    st = resp.stats
    assert not st["budget_exhausted"] and st["diagnose_probes"] == 2
    # Two MPPI batches, the initial objective and two L-BFGS line searches, final ranking.
    assert st["diagnose_evals"] == 2 * (2*8 + 1 + 2*10 + 1)
    assert st["evals"] == 226 + st["diagnose_evals"]
    assert 0 < st["diagnose_ms"] <= st["solve_ms"]
    # The provided spline was already fitted for seed certification.
    assert fits == [0] and st["candidates_tried"] == 2 and st["seeds"] == 3


@pytest.mark.parametrize("expire, probes, evals", [
    ("before", 0, 0), ("explore", 2, 38 + 8), ("exploit", 2, 38 + 16 + 1 + 10), ("dense", 2, 76)])
def test_no_partial_conflict_can_trigger_relaxation(tilted, monkeypatch, expire, probes, evals):
    clock = SimpleNamespace(now=100.)
    clock.perf_counter = lambda: clock.now
    for mod in (diagnose, service, search, solvers):
        monkeypatch.setattr(mod, "time", clock)
    original = service._Plan.diagnose
    demote, evaluate, dense = Objective.demote, Objective.__call__, Objective.dense_report
    quote = diagnose.quote_entry
    quotes = []

    def entered(plan, best, search):
        assert plan.deadline == 160.
        clock.now = 160. if expire == "before" else 159.
        return original(plan, best, search)

    def probe(obj, term):
        child = demote(obj, term)
        child.testing_term = term
        return child

    def cost(obj, theta):
        out = evaluate(obj, theta)
        if getattr(obj, "testing_term", None) == "safe_tilt":
            if (expire == "explore" and len(theta) == 8) or (expire == "exploit" and len(theta) == 10):
                clock.now = 160.
        return out

    def check(obj, theta, n):
        rep = dense(obj, theta, n)
        if expire == "dense" and getattr(obj, "testing_term", None) == "safe_tilt":
            clock.now = 160.
        return rep

    def quoted(term, row):
        quotes.append(term.id)
        return quote(term, row)

    monkeypatch.setattr(service._Plan, "diagnose", entered)
    monkeypatch.setattr(Objective, "demote", probe)
    monkeypatch.setattr(Objective, "__call__", cost)
    monkeypatch.setattr(Objective, "dense_report", check)
    monkeypatch.setattr(diagnose, "quote_entry", quoted)
    resp = run(tilted)
    assert quotes == ([] if expire == "before" else ["upright"])
    assert resp.result == "no_path" and resp.quote is None and resp.look_at is None
    assert not resp.report and resp.end_index is None and resp.timed is None
    st = resp.stats
    assert st["stage"] == "budget" and st["budget_exhausted"]
    assert st["diagnose_probes"] == probes and st["diagnose_evals"] == evals
    assert st["diagnose_ms"] == (0 if expire == "before" else 1000)
    assert st["evals"] == 226 + evals and st["solve_ms"] == 60_000


def test_outer_timeout_keeps_costs_without_stale_advice():
    from reham.execution.trace import TraceSession

    measured = dict(solve_ms=123.4, evals=314, certify_ms=28., diagnose_ms=44.2,
                    diagnose_evals=88, diagnose_probes=2)
    previous = dict(**measured, arm={"reason": "incomplete"}, stage="search", budget_exhausted=False)
    expired = TraceSession._timeout(SimpleNamespace(request_id="probe"), previous)
    assert expired.stats == dict(measured, stage="budget", budget_exhausted=True)
    assert expired.quote is None and expired.look_at is None and expired.report == []
    assert previous["stage"] == "search" and previous["budget_exhausted"] is False
