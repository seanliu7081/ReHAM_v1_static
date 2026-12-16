"""Cross-driver TRACE decisions and invalidation at the checked launch boundary."""
from dataclasses import replace
from types import SimpleNamespace as NS
import time

import numpy as np
import pytest

from reham.execution.trace import TraceSession, TraceGeometry, unique_goals
from traceplan.contract import SceneSnapshot, EndCandidate, Spheres, TraceResponse, Timed


P = np.array([.10, .10, .10])
R = np.eye(3)
ELBOW = np.array([.25, .25, .25])


def trajectory(dt):
    return Timed(np.array([0., dt]), np.stack([P, P]), np.stack([R, R]),
                 np.zeros((2, 7)), np.zeros(2), np.zeros(2))


def clear_snapshot():
    zeros = np.zeros((32,)*3, bool)
    return SceneSnapshot(1, np.zeros(3), .01, zeros, zeros, zeros, zeros, 0., {})


def make_session(dt=.05, *, straight_miss=False):
    checker = NS(attached=None, pr=np.array([.002]), pg=np.array([0]),
                 world_points=lambda qs, f: (np.tile(ELBOW, (len(qs), 1, 1)), None))
    rb = NS(dt_s=dt, steps=0, eef_pose=lambda: (R,P),
            q=lambda: np.zeros(9), joint_vel=lambda: np.zeros(9))
    h = NS(rb=rb, held=None, rm=NS(), id_map={}, objects={}, checker=checker, cur_stage=None,
           log=lambda *a, **k: None, carve_robot=lambda: None, _tick=lambda *a:None)
    snap = clear_snapshot()
    h.snap, h.commands, h.requests, h.solves = snap, [], [], []

    class Probe(TraceSession):
        def robot_geometry(self):
            limits = {"dt": .05}
            hand = Spheres(np.zeros((1,3)), np.array([.002]), np.array([2]))
            def ik(R, p, q):
                h.solves.append(p.copy())
                return True, np.zeros(7)
            return TraceGeometry({"guard":{"arm": .010}}, limits, limits, lambda *a: hand,
                                 lambda *a: hand, lambda *a: None, lambda *a: ik, lambda *a: [], RuntimeError)

        def _snapshot(self, tag):
            return h.snap

        def execute(self, req, resp, snap, grip, finger):
            h.commands.append(req.request_id)
            return True

    def plan(req, snap, arm, ik):
        h.requests.append(req)
        q = ik(R, P)[1]
        assert q[0] == 0.
        q[0] = .001  # A downstream change must not mutate a cached IK answer.
        if straight_miss and req.mode == "straight":
            return TraceResponse(req.request_id, "no_path", stats=dict(straight_failed=[0]))
        return TraceResponse(req.request_id, "certified", timed=trajectory(dt), end_index=0,
                             valid_while=dict(scene_version=snap.version, start_q=np.zeros(7), holding=req.holding))

    tm = h.tm = Probe(h, device="cpu", budget_ms=60000.)
    tm._svc = NS(plan=plan)
    return tm


def test_protocol_shared_across_both_drives():
    from reham.robots.panda.tracemotion import TraceMotion as Osc
    from reham.robots.droid.tracemotion import TraceMotion as Joint
    for name in ("move", "request", "_flow", "plan", "execute", "valid", "begin_search"):
        assert getattr(Osc, name) is getattr(Joint, name) is getattr(TraceSession, name)


def test_one_straight_trial_and_one_full_request_reuse_ik():
    tm = make_session(straight_miss=True)
    end = EndCandidate(R, P)
    assert tm.move([end, replace(end)], "goal")
    req, retry = tm.h.requests
    assert req.mode == "straight" and retry.mode == "trace"
    assert len(req.ends) == 1 and retry.meta["straight_failed"] == [0]
    assert len(tm.h.solves) == 1 and len(tm.h.commands) == 1
    assert all(0 < step.budget_ms <= 10_000. for step in (req, retry))
    assert tm.move([end], "other")
    assert len(tm.h.solves) == 2
    assert [i for i, _, _ in unique_goals([(7, R, P), (13,R,P.copy()), (9,R,P+1e-9)])] == [7, 9]


@pytest.mark.parametrize("change", ["payload", "elbow", "hand", "deadline", "control", "subvoxel"])
def test_cannot_launch_an_old_certificate(change):
    tm = make_session()
    h = tm.h
    h.checker.attached = NS(pts_site=np.ones((1, 3)))

    def invalidate(*args):
        if change == "payload":
            h.checker.attached.pts_site[0, 0] += .005
        elif change == "control":
            h.rb.max_steps = h.rb.steps
        elif change == "subvoxel":
            h.snap = replace(h.snap, version=2, meta={"exact_revision": "same occupancy, new surface"})
        elif change == "deadline":
            tm._deadline = time.monotonic() - .1
        else:
            occ = h.snap.occ.copy()
            p = ELBOW if change == "elbow" else P
            occ[tuple((p / h.snap.res).astype(int))] = True
            h.snap = replace(h.snap, version=2, occ=occ)

    tm.record_plan = invalidate
    assert tm.move([EndCandidate(R, P)], "goal", single_request=True) is None
    assert not h.commands and h.last_move["status"] == "void_certificate"


@pytest.mark.parametrize("case", ["terminal_reserve", "deadline", "wrong_period"])
def test_refuse_launch_outside_the_remaining_host_window(case):
    tm = make_session()
    h = tm.h
    if case == "terminal_reserve":
        h.rb.max_steps = 11
        h.terminal_observation_steps = 10
    elif case == "deadline":
        h.deadline = time.monotonic() - .001
    else:
        h.rb.dt_s = 1/15  # Planner returned a stale 20 Hz grid.
    assert tm.move([EndCandidate(R,P)], "host") is None
    assert not h.commands


@pytest.mark.parametrize("limit", ["search", "host_deadline", "wall", "partial"])
@pytest.mark.parametrize("cap", [2_000., 10_000.])
def test_per_request_budget_never_overrides_the_host_deadline(monkeypatch, limit, cap):
    from reham.execution import trace
    from reham.execution.transit import TransitPolicy

    tm = make_session()
    h = tm.h
    h.rb.grip_cmd = -1.
    h.rm.limits = np.tile([-3., 3.], (7, 1))
    tm.budget_ms = cap
    t = NS(wall=0.)
    monkeypatch.setattr(trace, "time", NS(monotonic=lambda: t.wall, time=lambda: t.wall))
    motion = TransitPolicy()
    motion.h, motion.rb, motion.gripper_command = h, h.rb, "open"
    motion._refresh = lambda: None
    motion._attach = lambda name: True
    motion.transit_failure = RuntimeError
    start = []

    def observe(name, goals):
        t.wall += 20.
        return ()

    def posture(*args, **kwargs):
        start.append(tm.remaining_ms())
        t.wall += .8
        return np.zeros((1, 7))

    def seeds(*args):
        t.wall += 2.

    monkeypatch.setattr(trace, "add_seeds", seeds)

    def plan(req, snap, arm, ik):
        h.requests.append(req)
        t.wall += 1.
        return TraceResponse(req.request_id, "no_path", stats={"stage": "search"})

    motion._object_points, h.rm.solve_ik, tm._svc.plan = observe, posture, plan
    if limit == "host_deadline":
        h.deadline = 15.
    if limit == "wall":
        h.max_wall_s, h.elapsed = 14., lambda: t.wall
    if limit == "partial":
        h.deadline = 24.3
    result = motion._transit([(0, R, P)], "object")
    assert not result[0] and not h.commands
    if limit == "search":
        assert start == [cap]
        assert [req.budget_ms for req in h.requests] == pytest.approx([cap, cap])
    elif limit == "partial":
        # Observation, IK, first search and seeds used 23.8 seconds of host time.
        assert [req.budget_ms for req in h.requests] == pytest.approx([min(cap, 3500.), 500.])
    else:
        assert not h.requests and not start
        assert result[1] == "certificate_deadline"
