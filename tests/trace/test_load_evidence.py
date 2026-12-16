"""Identical map ownership and measured jaw evidence on both physical drivers."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution.motion import Attached
from reham.execution.observation import BoxChecker, LoadObservation, SceneHistory
from reham.geometry import rotvec_to_mat
from reham.robots.droid.reham import ReHAMHarness, ReHAMMotion
from reham.robots.panda.harness import Harness
from reham.robots.panda.servo import PandaServo
from reham.world.scene import FREE, OCC, UNKNOWN, SceneMap


@pytest.fixture(params=[(Harness, PandaServo), (ReHAMHarness, ReHAMMotion)])
def drive(request):
    host, drive_cls = request.param
    h, m = host.__new__(host), drive_cls.__new__(drive_cls)
    h.log = lambda *a, **kw: None
    h.scene = SceneMap([0., 0., .1], [.1, .1, .3], .01, table_z=.12, table_xy=(0., .05, 0., .05))
    h.free_mem = np.ones(h.scene.shape, bool)
    h.rm = NS(points=NS(local=[], group=np.empty(0), radius=np.empty(0)))
    h.held, h.objects = None, {}
    h.checker = BoxChecker(h.rm, h.scene, h.objects)
    m.box_revision, m.h, h.motion = 0, h, m
    return h, m


def test_same_methods_on_both_drivers():
    for drive in (PandaServo, ReHAMMotion):
        for name in ("_contact_checker", "_object_points", "_pad_component", "_retire_grasp", "set_obstacles"):
            assert getattr(drive, name) is getattr(LoadObservation, name)
    for host in (Harness, ReHAMHarness):
        for name in ("_remember_free", "_recall_free", "_clear_vacated", "_clear_held_ghost", "carve_robot"):
            assert getattr(host, name) is getattr(SceneHistory, name)


def test_carving_follows_each_pair_of_encoder_slides_without_assuming_empty_means_open(drive):
    h, _ = drive
    measured = np.zeros((3, 9))
    measured[:, 7:] = [[.002, -.005], [.009, -.012], [.016, -.014]]
    h.rb = NS(q=lambda: measured[-1])
    assert h.held is None and h._finger() == pytest.approx(.015)
    encoders = []
    def sample(arm, finger):
        encoders.append(np.column_stack((arm, finger)))
        return np.array([[[.005 + gap, .055, .205]] for gap in finger[:, 0]]), None
    h.checker.world_points = sample
    h.carve_robot(measured, hulls=False)
    np.testing.assert_equal(encoders[0], measured)
    assert h.scene.state[tuple(h.scene.index([.021, .055, .205]))] == FREE
    assert h.scene.state[tuple(h.scene.index([.045, .055, .205]))] == UNKNOWN
    with pytest.raises(ValueError, match="both jaw positions"):
        h.carve_robot(measured[:, :7], hulls=False)


def test_finite_edge_calibrated_pad_and_avoidance_boxes(drive):
    h, m = drive
    p = np.array([.075, .025, .102])
    h.gripper_geom = dict(pad_z=(0.,.001), pad_y=.003, pad_inner_open=.042)
    h.rm.gripper_sweep = lambda before, after: NS(axial_delta_m=.013)
    pts = p + np.array([[0., 0., .013], [.005, 0., .013], [.010, 0., .013]])
    m.frames = [NS(backproject=lambda *a: (pts,None),robot_mask=np.zeros(1,bool))]
    selected = m._pad_component(np.eye(3), p, .05)
    np.testing.assert_allclose(selected, pts)
    h.rm.gripper_sweep = lambda before, after: NS(axial_delta_m=0.)
    assert not len(m._pad_component(np.eye(3), p, .05))
    h.scene.state.fill(FREE)
    wall = np.array([[.055, .055, .255]])
    h.scene.add_surface(wall)
    h.checker.free_near = [(wall, .008, True)]
    m.set_obstacles(dict(clearance_m=.002, avoid_boxes=[
        dict(lower_xyz_m=[.02,.02,.19], upper_xyz_m=[.04,.04,.21])]))
    ck = m._contact_checker()
    assert ck.free_near is None and h.checker.free_near
    assert ck.point_clearance(wall, unknown=False)[0] <= 0.
    assert ck.point_clearance([[.03,.03,.20]])[0] == pytest.approx(-.012)


def test_carve_hollow_payload_at_each_site_pose_preserves_occupied_voxels(drive):
    # The shell lies 40 mm to 160 mm forward of the site, away from the arm.
    grid = np.stack(np.meshgrid([-.05, 0., .05], [-.06, 0., .06], [.04, .10, .16], indexing="ij"), -1)
    surface = np.delete(grid.reshape(-1, 3), 13, axis=0)
    rotation = rotvec_to_mat(np.array([0., np.pi / 2, 0.]))
    rm = NS(points=NS(local=[np.array([[0., 0., -.30]])], group=[0], radius=[.01]),
            full_q=lambda q, finger: q)
    rm.fk = lambda q: (np.tile(np.eye(3), (len(q), 1, 1, 1)), np.zeros((len(q), 1, 3)))
    rm.site_pose = lambda q, R, P: (np.tile(rotation, (len(q), 1, 1)), q[:, :3])
    h, _ = drive
    h.scene = SceneMap([-.2, -.2, -.1], [.5, .5, .3], res=.01)
    h.checker = BoxChecker(rm, h.scene, {})
    h.rm = rm
    h.checker.attached = Attached(1, surface, .04)
    poses = np.zeros((2, 9))
    poses[1, :3] = [.07, .20, .05]
    interior = poses[:, :3] + np.array([0., 0., .10]) @ rotation.T
    occupied = interior + [0., .015, 0.]
    h.scene.add_surface(occupied)
    empty_cells, occupied_cells = tuple(h.scene.index(interior).T), tuple(h.scene.index(occupied).T)
    h.scene.label[occupied_cells] = 7
    h.carve_robot(poses, hulls=False)
    assert np.all(h.scene.state[empty_cells] == UNKNOWN)
    h.carve_robot(poses)
    assert np.all(h.scene.state[empty_cells] == FREE)
    assert np.all(h.scene.state[occupied_cells] == OCC) and np.all(h.scene.label[occupied_cells] == 7)
    np.testing.assert_allclose(h.scene.cloud, occupied)
    outside = interior + [0., .09, 0.]
    assert np.all(h.scene.state[tuple(h.scene.index(outside).T)] == UNKNOWN)
