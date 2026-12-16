"""Held targets are optionally excluded from requests for a closer look."""
from types import SimpleNamespace

import numpy as np
from pytest import approx

from traceplan.diagnose import look_rule, nearest_entity
from traceplan.service import _Plan
from traceplan.synthetic import MARGINS as LADDER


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
