"""A cached exclusion or scene must describe exactly the inputs of this query."""
from types import SimpleNamespace as NS

import numpy as np

from reham.world.scene import FREE, NearField, ObjectModel, SceneMap, near_filter_key
from reham.world.snapshot import build_snapshot


def make_scene():
    scene = SceneMap([0., 0., 0.], [.20, .20, .20], res=.01)
    scene.state.fill(FREE)
    point = np.array([[.025, .105, .125]])
    scene.add_surface(point)
    return scene, point


def test_equal_coordinate_sums_cannot_reuse_a_contact_exemption():
    scene, point = make_scene()
    near = NearField(lambda: scene, {})
    q = point.copy()
    free_near = [(q, .001, True)]
    assert near.distance(point, free_near=free_near)[0] > .07
    q[0, :2] = q[0, :2][::-1]
    cached = near.distance(point, free_near=free_near)
    fresh = NearField(lambda: scene, {}).distance(point, free_near=free_near)
    np.testing.assert_array_equal(cached, fresh)
    assert cached[0] <= 0.
    assert near_filter_key(None, [(point, .001, True)]) == near_filter_key(None, [(point.tolist(), .001, True)])


def test_submillimetre_exclusions_remain_distinct():
    scene, point = make_scene()
    near = NearField(lambda: scene, {})
    box = (np.zeros(2), np.ones(2), .12501)
    assert near.distance(point, ignore_box=box)[0] > .07
    assert near.distance(point, ignore_box=(*box[:2], .12499))[0] <= 0.
    q = point + [.001, 0., 0.]
    assert near.distance(point, free_near=[(q, .00101, True)])[0] > .07
    assert near.distance(point, free_near=[(q, .00099, True)])[0] <= 0.
    assert near.distance(point, free_near=[(q, .00101, False)])[0] <= 0.


def test_point_labels_and_snapshot_follow_material_not_x_sum_or_order_independent_ids():
    scene, point = make_scene()
    target = ObjectModel(1, "a", "part", "target", .10)
    wall = ObjectModel(2, "b", "part", "obstacle", .10)
    for model in (target, wall):
        model.set_points(point)
    objects = {1: target, 2: wall}
    near = NearField(lambda: scene, objects)
    rig = NS(scene=scene, objects=objects, held=None, id_map={"goal": 1},
             checker=NS(point_clearance=near.distance), rb=NS(eef_pose=lambda: (np.eye(3), np.zeros(3))),
             wrist_views=("mobile",))
    first = build_snapshot(rig)
    assert build_snapshot(rig) is first
    assert near.distance(point, exclude=(1,))[0] > .07
    objects[1] = objects.pop(1)
    assert near.distance(point, exclude=(1,))[0] <= 0.
    wall.virtual = True
    assert near.distance(point, exclude=(1,))[0] > .07
    target.set_points(point + [0., .012, 0.])
    assert near.distance(point, exclude=(1,))[0] <= 0.
    second = build_snapshot(rig)
    assert second.meta["exact_revision"] != first.meta["exact_revision"]
    np.testing.assert_equal(second.occ, first.occ)
    np.testing.assert_equal(first.entities["goal"].points, point)
    np.testing.assert_allclose(second.entities["goal"].points - point, [[0., .012, 0.]])
    target.views.append(("mobile", 2))
    third = build_snapshot(rig)
    assert third.entities["goal"].cov[0, 0] < second.entities["goal"].cov[0, 0]
    rig.id_map = {"new_name": 1}
    fourth = build_snapshot(rig)
    assert "new_name" in fourth.entities and "goal" not in fourth.entities
    assert fourth.meta["exact_revision"] != third.meta["exact_revision"]


def test_same_grid_new_surface_requires_a_new_snapshot():
    scene, point = make_scene()
    near = NearField(lambda: scene, {})
    rig = NS(scene=scene, objects={}, held=None, id_map={}, checker=NS(point_clearance=near.distance),
             rb=NS(eef_pose=lambda: (np.eye(3), np.zeros(3))))
    old = build_snapshot(rig)
    scene.add_surface(point + [0., .004, 0.])
    new = build_snapshot(rig)
    np.testing.assert_equal(old.occ, new.occ)
    np.testing.assert_equal(old.unknown, new.unknown)
    assert new.meta["exact_revision"] != old.meta["exact_revision"]
    rig.checker.free_near = [(point, .003, True)]
    filtered = build_snapshot(rig)
    assert filtered.meta["exact_revision"] != new.meta["exact_revision"]
    point[0, 1] += .00001
    moved = build_snapshot(rig)
    assert moved.meta["exact_revision"] != filtered.meta["exact_revision"]
    rig.checker.boxes = [(point[0], point[0] + .02)]
    assert build_snapshot(rig).meta["exact_revision"] != moved.meta["exact_revision"]
