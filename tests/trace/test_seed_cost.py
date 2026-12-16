"""CPU equivalence of optional joint seeds and the exact support-distance guard."""
from types import SimpleNamespace

import numpy as np
import pytest

from reham.execution import trace_seeds
from reham.execution.motion import Planner
from reham.execution.trace_seeds import SeedPlanner, _SeedExpired
from reham.robots.droid.droid_model import DroidRobotModel
from traceplan.support import support_distance


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_support_distance_matches_original_reduction(dtype):
    points = np.random.default_rng(4).normal(size=(9, 117, 3)).astype(dtype)
    points[0, :5] = [[0, 0, .25], [-1, -2, .25], [1, 2, 0], [1, 1, 1], [0, 0, -2]]
    points[1, :3] = [[np.inf, 1, 0], [0, np.nan, 1], [0, 0, -np.inf]]
    for p in (points, points[::-1, ::3], points[0, 0], points[:, :0]):
        dz = p[..., 2] - .25
        sides = np.stack((abs(p[..., 0] - 0.) - 1., abs(p[..., 1] - 0.) - 2., dz), axis=-1)
        expected = np.linalg.norm(np.maximum(sides, 0), axis=-1) + np.minimum(sides.max(axis=-1), 0)
        actual = support_distance(p, .25, (-1., 1., -2., 2.))
        np.testing.assert_array_equal(actual, expected, strict=True)
        np.testing.assert_array_equal(support_distance(p, .25), dz, strict=True)


class Blocked:
    def __init__(self, rm):
        self.rm = rm
        self.paths = []

    def ok(self, q, *args):
        self.paths.append(q.copy())
        return np.zeros(len(q), dtype=bool), {}


def test_shared_lift_ik_keeps_all_goals_and_exact_route_samples(monkeypatch):
    arm = DroidRobotModel()
    ref = Planner(Blocked(arm))
    seed = SeedPlanner(Planner(Blocked(arm)), float("inf"))
    q0 = arm.init_q7
    _, p = arm.site_pose(arm.full_q(q0))
    goals = [q0 + np.r_[i, np.zeros(6)] for i in (.12, .08, .14)]
    opts = dict(finger=.03, lift_z=[p[0, 2] + .04, p[0, 2] + .08], allow_rrt=False)
    calls = []
    solve = Planner._lift_ik

    def counted(self, *args):
        calls.append(self)
        return solve(self, *args)

    monkeypatch.setattr(Planner, "_lift_ik", counted)
    assert ref.plan(q0, goals, {}, **opts) == (None, "no_simple_route")
    assert calls.count(ref) == 12
    assert len(ref.ck.paths) == 9  # Three straight, then two heights per goal.
    for run in (1, 2):
        seed.ck.paths.clear()
        assert seed.plan(q0, goals, {}, **opts) == (None, "no_simple_route")
        assert calls.count(seed) == run * 8  # Only the two shared start lifts recur.
        assert len(seed.ck.paths) == len(ref.ck.paths)
        for actual, expected in zip(seed.ck.paths, ref.ck.paths):
            np.testing.assert_array_equal(actual, expected)


def test_custom_solver_runs_even_on_duplicate_lifts():
    class StatefulArm:
        limits = np.tile([-1., 1.], (7, 1))
        calls = 0

        def full_q(self, q, finger):
            return q

        def site_pose(self, q):
            return np.eye(3)[None], q[:, :3]

        def solve_ik(self, R, p, q, **options):
            self.calls += 1
            return q[None]

    rm = StatefulArm()
    seed = SeedPlanner(Planner(Blocked(rm)), float("inf"))
    seed.plan(np.zeros(7), [np.full(7, .1)] * 2, {}, lift_z=.1, allow_rrt=False)
    assert rm.calls == 4


def test_shortcut_preserves_stream_and_rechecks_after_removing_waypoints():
    arm = SimpleNamespace(limits=np.tile([-1., 1.], (7, 1)))
    seed = SeedPlanner(Planner(Blocked(arm)), float("inf"))
    reference = Planner(Blocked(arm))
    path = np.repeat(np.arange(8.)[:, None], 7, axis=1)
    for limit in (2, 3, 1):
        attempted = []

        def edge(a, b, *args):
            attempted.append((a[0], b[0]))
            return b[0] - a[0] <= limit

        reference.edge_ok = seed.edge_ok = edge
        expected = reference.shortcut(path, {})
        count = len(attempted)
        attempted.clear()
        actual = seed.shortcut(path, {})
        np.testing.assert_array_equal(actual, expected)
        assert reference.rng.bit_generator.state == seed.rng.bit_generator.state
        assert len(attempted) < count
        if limit == 1:
            assert len(set(attempted)) == len(attempted)


def test_deadline_interrupts_late_lift_before_reuse(monkeypatch):
    arm = DroidRobotModel()
    now = [0.]
    monkeypatch.setattr(trace_seeds, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    seed = SeedPlanner(Planner(Blocked(arm)), 1.)

    def late(*args):
        now[0] = 1.
        return np.zeros((1, 7))

    monkeypatch.setattr(Planner, "_lift_ik", late)
    with pytest.raises(_SeedExpired):
        seed.plan(arm.init_q7, [arm.init_q7], {}, lift_z=.4, allow_rrt=False)
    assert seed.checked_path is None and seed._lift_cache is None


def test_deadline_still_polled_on_rejected_shortcut_cache_hits(monkeypatch):
    arm = SimpleNamespace(limits=np.tile([-1., 1.], (7, 1)))
    seed = SeedPlanner(Planner(Blocked(arm)), 3.)
    polls = iter(range(4))
    monkeypatch.setattr(trace_seeds, "time", SimpleNamespace(perf_counter=lambda: next(polls)))
    seed.rng = SimpleNamespace(choice=lambda *a, **k: [0, 2])
    attempts = []
    seed.edge_ok = lambda *args: attempts.append(1) or False
    path = np.eye(3, 7)
    with pytest.raises(_SeedExpired):
        seed.shortcut(path, {})
    assert attempts == [1]
    np.testing.assert_array_equal(seed.checked_path, path)
