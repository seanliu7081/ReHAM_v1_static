"""Executable parity gates for finite support, evidence, certificate and admission."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from reham.execution.guard import StepGuard
from reham.execution.levels import ZONE, drive_limits
from reham.execution.motion import Checker
from reham.execution.steps import StepLedger, issue_step
from reham.robots.droid.motion import Executor
from reham.world.gpu_esdf import DeviceESDF, accelerate_geometry, near_backend
from reham.world.scene import SceneMap, FREE, OCC, UNKNOWN, NearField, ObjectModel
from reham.world.snapshot import build_snapshot
from traceplan import synthetic as S
from traceplan.clearance import endpoint_floor, zone_floor
from traceplan.contract import GROUPS, Spheres, Timed
from traceplan.service import TraceService

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a visible CUDA device"))]


def finite_scene(device):
    scene = SceneMap([0., 0., 0.], [.5, .5, .3], res=.01, table_z=.15,
                     table_xy=(.15, .35, .15, .35))
    scene.state.fill(FREE)
    cells = np.array([[4, 4, 5], [44, 44, 5], [25, 25, 5]])
    scene.state[tuple(cells.T)] = [OCC, UNKNOWN, UNKNOWN]
    rm = SimpleNamespace(points=SimpleNamespace(group=None, radius=None))
    checker = Checker(rm, scene)
    active = accelerate_geometry(checker, device)
    if device.startswith("cuda") and near_backend() is not None:
        assert active and isinstance(checker.near.gpu, near_backend())
    if device == "cpu":
        scene.device_esdf = DeviceESDF(device)
    assert str(scene.device_esdf.device) == device
    return scene, checker, cells, (cells + .5) * scene.res


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("unknown, expected", [(False, [1, 0, 0]), (True, [1, 1, 0])])
def test_finite_support_does_not_remove_low_obstacles(device, unknown, expected):
    scene, checker, cells, points = finite_scene(device)
    mask = scene.obstacles(include_unknown=unknown)
    np.testing.assert_array_equal(mask[tuple(cells.T)], expected)
    field = scene.device_esdf.field(scene, (), unknown)
    np.testing.assert_array_equal(field.cpu().numpy(), scene.esdf(include_unknown=unknown))
    near = checker.near
    np.testing.assert_allclose(near.distance(points, unknown=unknown), .08 * (1 - np.array(expected)), atol=1e-12)
    if getattr(near, "gpu", None) is not None:
        with torch.cuda.stream(near.gpu.stream):
            geom = near.gpu._geometry(near, scene, (), None, None, unknown)
            np.testing.assert_array_equal(geom.full.cpu().numpy(), mask)
    # The guard first uses the voxel bound and then refines nearby points.
    d = checker.point_clearance(points, unknown=unknown)
    np.testing.assert_array_equal(d < .005, expected)
    # Temporary target labels and shadow exclusions cannot leak between queries.
    scene.label[tuple(cells[0])] = 3
    scene.shadow[tuple(cells[1])] = 3
    scene._touch()
    assert (near.distance(points, exclude=(3,), unknown=unknown) > .005).all()
    np.testing.assert_array_equal(near.distance(points, unknown=unknown) < .005, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a visible CUDA device")
def test_cuda_near_refreshes_same_sum_exemptions_and_in_place_models():
    if near_backend() is None:
        pytest.skip("optional Numba CUDA near-field unavailable")
    scene, checker, _, points = finite_scene("cuda:0")
    near = checker.near
    reference = NearField(lambda: scene, near.objects)
    p = points[[0]]
    count = near.gpu.query_rows
    for q, expected in ((p, .08), (p[:, [0, 2, 1]], 0.)):
        for backend in (reference, near):
            np.testing.assert_allclose(backend.distance(p, free_near=[(q, .001, False)]), expected, atol=1e-12)
    scene.cloud = p.copy()
    scene.cloud_version += 1
    model = ObjectModel(8, "box", "solid", "target", 0.)
    model.set_points(p)
    near.objects[8] = model
    for backend in (reference, near):
        assert backend.distance(p, exclude=(8,))[0] == pytest.approx(.08)
    model.points[0, 1] += .03
    model._finalize()
    for backend in (reference, near):
        assert backend.distance(p, exclude=(8,))[0] == pytest.approx(-near.SAMPLING)
    assert near.gpu.query_rows - count == 4


def follow_path(h, snap, req, x):
    """Exercise the actual gate including preflight, transport, and measured postcheck.

    Ideal position tracking makes the chosen path independent of drive tuning.
    Both the blocked proposal and the accepted proposal go through the same gate.
    """
    xyz = np.array([[x, .045, .055], [x, .155, .055], [x, .255, .055]])
    q = np.column_stack((xyz, np.zeros((3, 4))))
    dt = 1. / 15.
    timed = Timed(np.arange(3) * dt, xyz, np.tile(np.eye(3), (3, 1, 1)), q, np.full(3, .02), np.zeros(3))
    state = np.r_[q[0], .04, -.04]
    h.rm = rm = h.checker.rm
    rm.limits = np.tile([-2., 2.], (9, 1))
    rm.points.group = np.array([0])
    h.checker.pr = np.array([.002])
    rm.full_q = np.atleast_2d
    rm.site_pose = lambda poses: (np.tile(np.eye(3), (len(poses), 1, 1)), poses[:, :3])
    rm.points_world = lambda poses, groups: np.tile([[[.40, .05, .25]]], (len(poses), 1, 1))
    h.rb = rb = SimpleNamespace(steps=0, dt_s=dt, sensorless=True, step_ledger=StepLedger(),
                                q=lambda: state.copy(), joint_vel=lambda: np.zeros(9),
                                eef_pose=lambda: (np.eye(3), state[:3].copy()))

    def step_joints(target, posture):
        def apply():
            state[:7] = posture
        issue_step(rb, np.r_[target, posture], apply, "trajectory")

    rb.step_joints = step_joints
    cm = SimpleNamespace(joint_feedforward=lambda q, v, a: q)
    run = Executor(rb, rm)
    gate = run._gate(cm)
    rb.step_ledger.bind(gate)
    run._gate = lambda controller: gate
    limits = drive_limits(dt, tube0=.004, tube_k=.022, tube_w=.003)[0]
    guard = StepGuard(h, snap, req, timed, limits, ZONE)
    return run.run_timed(timed, cm, guard=guard, settle=False)


@pytest.mark.parametrize("device", DEVICES)
def test_subtable_sweep_and_zone_admission(device):
    scene, checker, cells, points = finite_scene(device)
    h = SimpleNamespace(scene=scene, checker=checker, held=None, objects={}, id_map={},
                        rb=SimpleNamespace(eef_pose=lambda: (np.eye(3), np.zeros(3))))
    body = Spheres(np.zeros((1, 3)), np.array([.002]), np.array([GROUPS.index("finger")]))
    svc = TraceService({"device": device, "gpu_trace": device.startswith("cuda"), "zone_acceptance": True, "cache_exact_queries": True})
    # A horizontal flight passes under the table height, entirely outside its footprint.
    # An observed voxel blocks the middle of one path. An offset copy is clear.
    scene.state[tuple(cells[0])] = FREE
    scene.state[4, 15, 5] = OCC
    scene._touch()
    snap = build_snapshot(h)
    for x, expected in ((.045, False), (.095, True)):
        path = S._scene("edge", snap, [x, .045, .055], [x, .255, .055])
        path.update(bodies=body, terms=S.safety_terms(body, None, .15))
        req = S.make_request(path, mode="straight", budget_ms=10000.,
                             meta={"pose_search": {"posture_retry": 2, "seeds": 2}})
        resp = svc.plan(req, snap, S.trivial_arm_check)
        assert (resp.result == "certified") is expected
        c = checker.point_clearance(np.array([[x, .155, .055]]), unknown=False)[0] - .002
        need, _, _ = zone_floor(.005, .009, .010)
        assert bool(c >= need) is expected
        result = follow_path(h, snap, req, x)
        receipts = h.rb.step_ledger.receipts
        if expected:
            assert result.status == "done" and result.steps == h.rb.steps == len(receipts) == 3
            assert all(r.acknowledged and r.post_status == "ok" and r.predicted == r.measured[:7]
                       for r in receipts)
        else:
            assert result.status == "guard_stop" and result.info["group"] == "finger"
            assert result.steps == h.rb.steps == 0 and not receipts


@pytest.mark.parametrize("delta", [-.0001, .0001])
def test_solver_tolerance_is_spent_once(delta):
    sigma = .002
    original = .009
    zc = endpoint_floor(original)
    solver = endpoint_floor(original, sigma)
    actual = zc + delta
    assert (solver - actual <= sigma) is (delta >= 0.)
    need, bound, clamped = zone_floor(zc, zc - .003, original)
    assert need == pytest.approx(zc - .004)
    assert bound and not clamped
    assert (need + delta >= need) is (delta >= 0.)
