"""Mixed depth pixels can still bound free space in front of them."""
import numpy as np
from reham.perception.frames import Frame
from reham.world.scene import FREE, SceneMap


POINT = np.array([[.015, .005, .185]])


def frame(depth, edge):
    K = np.array([[65., 0., 16.], [0., 65., 16.], [0., 0., 1.]])
    rgb = np.zeros((32, 32, 3), np.uint8)
    view = Frame("outside", rgb, np.full((32, 32), depth), K, np.eye(4),
                 np.zeros((32, 32), bool), 6, np.zeros(9))
    if edge is not None:
        u, v = view.project(POINT)[0][0].astype(int)
        view.meta["edge_mask"] = np.zeros_like(view.robot_mask)
        view.meta["edge_mask"][v, u + edge] = True
    return view


def test_new_unknown_cells_can_still_use_conservative_front_range():
    scene = SceneMap([-.08, -.08, .1], [.08, .08, .32], res=.01)
    cell = tuple(scene.index(POINT[0]))
    scene.integrate(frame(.28, 0))
    assert scene.state[cell] == FREE
