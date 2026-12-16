"""An occupied neighbor near a held object must block the native finger sweep."""
from types import SimpleNamespace as NS

import numpy as np

from reham.execution.finger import static_fingers
from reham.execution.motion import Attached, Checker
from reham.world.scene import OCC, SceneMap


def test_unlabelled_neighbor_remains_a_collision_even_while_holding():
    scene = SceneMap([-0.2, -0.2, 0.0], [0.2, 0.2, 0.4], res=0.005, table_z=0.02, table_xy=(-0.2, 0.2, -0.2, 0.2))
    R, site = np.eye(3), np.array([0.0, 0.0, 0.20])
    # Confirmed payload wall at x in [-0.020, 0.020]; independent neighbor wall 6 mm away at x = 0.026.
    yg, zg = np.meshgrid(np.linspace(-0.02, 0.02, 16), np.linspace(-0.04, 0.0, 16), indexing="ij")
    payload_local = np.column_stack((np.full(yg.size, 0.020), yg.ravel(), zg.ravel()))
    neighbor_local = np.column_stack((np.full(yg.size, 0.026), yg.ravel(), zg.ravel()))
    neighbor_world = site + neighbor_local @ R.T
    scene.add_surface(neighbor_world)
    before_rows = len(scene.cloud)
    assert before_rows >= 64

    att = Attached(1, payload_local, -0.04, payload_local)
    checker = Checker(NS(points=NS(group=np.array([2]), radius=np.array([.005]))), scene)
    checker.attached = att
    probe = neighbor_world[:1]
    hit = static_fingers(checker, probe, np.array([.005]), np.array([.0025]))
    assert hit["group"] == "finger" and hit["margin_m"] < 0.
    assert static_fingers(checker, probe + [.04, 0., 0.], np.array([.005]), np.array([.0025])) is None
    assert len(scene.cloud) == before_rows
    assert np.all(scene.state[tuple(scene.index(neighbor_world).T)] == OCC)
