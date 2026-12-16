"""Replay identical generated RGB-D measurements against frozen backend outputs.

The fixtures store numerical arrays only. They were captured independently on CPU from
the static Panda and three-view DROID implementations before unification.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from reham.perception.frames import Frame, FrameSet
from reham.world import scene as world
from reham.world.snapshot import build_snapshot

PROBES = np.array([[.408, .011, .147], [.42, .01, .076], [.344, .012, .09],
                   [.33, .016, .26], [.227, .142, .043], [.281, -.014, .014]])


def _frame(name, x, step, *, finite=False):
    """Top-down view of a support, a central block, and a removable second return."""
    depth = np.full((24, 32), .46, np.float32)
    if finite:
        depth[:, :3] = .525
        depth[:2] = .525
    depth[8:16, 12:20] = .365
    depth[0:2, 27:30] = np.nan
    depth[-2:, -2:] = np.inf
    robot = np.zeros_like(depth, bool)
    robot[16:22, 20:25] = True
    robot[5, 9] = True
    K = np.array([[49., 0, 16.], [0, 51., 12.], [0, 0, 1.]])
    T = np.diag([1., -1., -1., 1.])
    T[:3, 3] = [x, .011, .511]
    meta = {}
    if finite:
        edge = np.zeros_like(robot)
        edge[:, 3] = True
        edge[8, 12:20] = True
        meta["edge_mask"] = edge
    return Frame(name, np.zeros((*depth.shape, 3), np.uint8), depth, K, T, robot, step, np.zeros(9), meta)


def _snapshots(scene, obj):
    objects = {obj.oid: obj}
    near = world.NearField(lambda: scene, objects)
    checker = SimpleNamespace(point_clearance=near.distance,
                              attached=SimpleNamespace(model_site=obj.points - obj.centroid))
    rb = SimpleNamespace(eef_pose=lambda: (np.eye(3), np.array([.40, .02, .29])))
    h = SimpleNamespace(scene=scene, checker=checker, objects=objects, held=None, rb=rb,
                        id_map={"block": obj.oid}, table_z_visual=.051)
    h.wrist_views = (obj.views[-1][0],)
    snap = build_snapshot(h)
    assert build_snapshot(h) is snap
    out = dict(occ=snap.occ, unknown=snap.unknown, labels=snap.labels, shadows=snap.shadow,
               exact=snap.exact(PROBES, (), False), hidden=snap.exact(PROBES, (), True),
               excluded=snap.exact(PROBES, ("block",), False), cov=snap.entities["block"].cov,
               top=snap.entities["block"].keypoints["top_center"],
               bounds=np.array(snap.meta.get("table_xy") or ()))
    obj.held, h.held = True, obj.oid
    held = build_snapshot(h)
    assert held.version == snap.version + 1
    out.update(held_occ=held.occ, held_unknown=held.unknown, held_points=held.entities["block"].points,
               held_exact=held.exact(PROBES, (), False))
    return out


def _replay(case):
    finite = case == "droid"
    names = ("external_left", "external_right", "wrist") if finite else ("agentview", "robot0_eye_in_hand")
    positions = (.369, .448, .409) if finite else (.409, .416)
    frames = [_frame(name, x, 4, finite=finite) for name, x in zip(names, positions)]
    first = frames[0]
    xyz, rc = first.backproject(~first.robot_mask, stride=2)
    uv, optical_depth = first.project(xyz)
    out = dict(xyz=xyz, rc=rc, uv=uv, depth=optical_depth,
               rays=np.stack([first.pixel_ray_point(*i) for i in [(16, 12), (3, 5), (28, 0)]]))
    lo, hi = [.12, -.21, -.065], [.69, .23, .409]
    if finite:
        z, bounds = world.estimate_table_support(frames[:2], [0., 0.])
        scene = world.SceneMap(lo, hi, res=.017, table_z=z, table_xy=bounds)
        out["support"] = scene.plane_distance(PROBES)
    else:
        z, _ = world.estimate_table_support((first,), [0., 0.])
        scene = world.SceneMap(lo, hi, res=.017, table_z=z)
    out["table_z"] = z
    scene.out_of_view_free_z = .22
    scene.robot_zone = (.179, .016, .07, .05, .35)
    labels = np.zeros_like(first.depth, np.int16)
    labels[8:16, 12:20] = 7
    obj = world.ObjectModel(7, "block", "box", "target", z)
    for f in frames:
        obj.add_points(f.backproject(mask=(labels == 7))[0])
        obj.views.append((f.name, f.step))
        scene.integrate(f, labels)
    scene.finalize()
    if finite:
        out.update(seen_clear=scene.seen_clear, prior_free=scene.prior_free)
    out.update(state=scene.state, inferred=scene.inferred, seen=scene.seen, skin=scene.skin,
               cloud=scene.cloud, grid_distance=scene.clearance(PROBES))
    out.update(_snapshots(scene, obj))
    return out


def _reversible_support(reference):
    """Account for intentional differences against the original irreversible occupancy grid.

    The raw fixtures stay frozen. Derive changed cells from the analytic test
    geometry, including the occluded object edge that lost its last witness.
    """
    expected = dict(reference)
    # k=6 contains the support. Its observed surface is a plane constraint.
    # k=16 is at z=.2155, below the .22 headroom prior. Only camera rays and
    # the occupied base volume can establish free space at that height.
    i, j = np.mgrid[:34, :26]
    xy = np.stack([.12 + .017 * (i + .5), -.21 + .017 * (j + .5)], -1)
    points = np.column_stack([xy.reshape(-1, 2), np.full(i.size, .2155)])
    free = np.linalg.norm(xy - [.179, .016], axis=2) <= .07
    for x in (.409, .416):
        frame = _frame("pinhole", x, 4)
        uv, z = frame.project(points)
        u, v = np.floor(uv).astype(int).T
        valid = np.flatnonzero((u >= 0) & (u < 32) & (v >= 0) & (v < 24))
        free.flat[valid] |= z[valid] < frame.depth[v[valid], u[valid]] - .0255
    assert free.sum() == 146
    a = expected["state"]
    plane = a[:, :, 6]
    plane[plane == world.OCC] = world.FREE
    a[:, :, 16] = np.where(free, world.FREE, world.UNKNOWN)
    # A missing depth ray across a labelled shadow is not free space.
    a[19, 14, 26] = world.UNKNOWN
    unknown = expected["state"] == world.UNKNOWN
    unknown[:, :, :6] = False
    expected["unknown"] = unknown
    expected["held_unknown"] = unknown & (reference["shadows"] != 7)
    # The last three probes are closer to the newly retained unknown cells.
    # The observed-only distances and collision masks must still match exactly.
    for name, distances in (("grid_distance", [.0442943722, -.017, .0310832597]),
                            ("hidden", [.0427200187, 0., .0339705755])):
        assert np.all(np.asarray(distances) < expected[name][3:])
        expected[name][3:] = distances
    return expected


def _simultaneous_returns(reference):
    """Recover only the synchronous witnesses erased by a later camera in the old export."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    expected = dict(reference)
    original = cKDTree(reference["cloud"])
    xmin, xmax, ymin, ymax = reference["bounds"]
    extra = []
    # All wrist returns reached the old export. Backproject the two earlier
    # views independently, excluding the calibrated table and robot footprint.
    for camera, camera_x, count in (("external_left", .369, 59), ("external_right", .448, 28)):
        frame = _frame(camera, camera_x, 4, finite=True)
        xyz, _ = frame.backproject(~ndimage.binary_dilation(frame.robot_mask, iterations=2))
        x, y, z = xyz.T
        support = ((abs(z-reference["table_z"]) < .008) & (x >= xmin) & (x <= xmax)
                   & (y >= ymin) & (y <= ymax))
        missing = xyz[(original.query(xyz)[0] > 1.e-7) & ~support]
        assert len(missing) == count
        extra.append(missing)
    new = np.vstack(extra)
    block = new[:, 2] > .10
    assert block.sum() == 82 and (~block).sum() == 5
    all_points = np.vstack([original.data, new])
    _, order = np.unique(np.floor(all_points/.003), axis=0, return_index=True)
    assert len(order) == len(all_points)
    expected["cloud"] = all_points[order]
    cells = np.floor((new-[.12, -.21, -.065])/.017).astype(int)
    fresh = ~reference["occ"][tuple(cells.T)]
    assert len(np.unique(cells[fresh], axis=0)) == 13
    for name, condition, value in (("state", fresh, world.OCC), ("occ", fresh, True),
                                    ("labels", fresh & block, 7), ("held_occ", fresh & ~block, True)):
        expected[name][tuple(cells[condition].T)] = value
    nearest = cKDTree(new).query(PROBES)[0] - .002
    for name in ("exact", "hidden"):
        np.testing.assert_array_equal(np.flatnonzero(nearest < reference[name]), [2])
        expected[name][2] = nearest[2]
    return expected


@pytest.mark.parametrize("case", ["static", "droid"])
def test_world_matches_source_measurements(case):
    actual = _replay(case)
    with np.load(Path(__file__).with_name(case + ".npz"), allow_pickle=False) as reference:
        assert actual.keys() == set(reference.files)
        expected = _simultaneous_returns(reference) if case == "droid" else _reversible_support(reference)
        for name, values in actual.items():
            context = f"{case}/{name}"
            if reference[name].dtype.kind == "f":
                np.testing.assert_allclose(values, expected[name], atol=1.e-7, rtol=0., equal_nan=True,
                                           err_msg=context)
            else:
                np.testing.assert_array_equal(values, expected[name], err_msg=context)


def test_named_views_belong_to_one_physical_step():
    names = ("external_left", "external_right", "wrist")
    frames = [_frame(name, .405, 4, finite=True) for name in names]
    batch = FrameSet(names, frames)
    assert tuple(batch) == names and batch.step == 4 and batch["wrist"] is frames[-1]
    frames[-1].step += 1
    with pytest.raises(ValueError):
        FrameSet(names, frames)
