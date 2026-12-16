"""Boundary cases for a guarded approach and the contact that will follow it."""
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from traceplan import TraceService, synthetic
from reham.execution.handoff import Handoff
from test_transit_policy import contact, motion_rig


@pytest.mark.parametrize("slide", [.02, .03])
def test_relay_respects_nominal_span_and_lateral_error(slide):
    relay = Handoff(np.zeros(3), np.array([0., 0., 1.]), slide)
    target = [0., 0., .075]
    assert relay.accepts(target, relay.standoff_p)
    assert not relay.accepts(target, relay.standoff_p + [.02, 0., 0.])
    assert not relay.accepts([0., 0., .081], relay.standoff_p)


def test_missing_successor_is_reported_after_measured_arrival():
    motion = motion_rig()
    tm, target = motion.h.tm, np.array([.01, 0., .012])
    motion.rb.eef_pose = lambda: (np.eye(3), target)

    def move(ends, tag, **kwargs):
        assert [end.standoff for end in ends] == [0., (0., .03)]
        np.testing.assert_array_equal(ends[0].p, target)
        tm.last_executed = NS(), NS(standoff=0.), ends[0]
        return NS(status="done")

    tm.move = move
    following = dict(candidates=[dict(contact(None), anchor_id="missing")], _candidate_indices=[12])
    ok, reason, result = motion._transit([(2, np.eye(3), target)], None, next_segment=following)
    assert ok and reason == "arrived" and result["candidate"] == 2
    assert result["next_entry"]["status"] == "infeasible"
    assert result["next_entry"]["candidates"][0]["reason"] == "anchor_measurement_unavailable"


@pytest.mark.parametrize("interval", [(.029, .022), (-.002, -.001), (.029, np.inf)])
def test_trace_rejects_an_invalid_explicit_interval_before_ik(interval):
    scene = synthetic._scene("approach", synthetic.box_scene(), [.33, -.12, .24], [.35, .10, .24])
    end = replace(scene["ends"][0], approach=np.array([0., 0., -1.]), standoff=interval)
    req = synthetic.make_request(scene, mode="straight", ends=[end])
    def unreachable(*args):
        pytest.fail("an empty slide interval has no reachable postures to solve")

    result = TraceService({"device": "cpu"}).plan(req, scene["snap"], synthetic.trivial_arm_check, unreachable)
    assert result.result == "no_path"
    assert result.stats["ends_dropped"] == [{"end": 0, "why": "empty_standoff_range"}]


def test_trace_checks_off_grid_upper_boundary_when_preferred_posture_fails():
    scene = synthetic._scene("approach", synthetic.box_scene(), [.33, -.12, .24], [.35, .10, .24])
    end = replace(scene["ends"][0], approach=np.array([0., 0., -1.]), standoff=(.021, .027))
    req = synthetic.make_request(scene, mode="straight", ends=[end])
    tried = []

    def ik(R, p, q):
        tried.append(float(p[2] - end.p[2]))
        return np.isclose(tried[-1], .027), np.zeros(7)

    result = TraceService({"device": "cpu"}).plan(req, scene["snap"], synthetic.trivial_arm_check, ik)
    assert result.result == "certified" and result.standoff == pytest.approx(.027)
    assert len(tried) == 2 and .021 - 1.e-12 <= tried[0] < .027
    assert tried[1] == pytest.approx(.027)
