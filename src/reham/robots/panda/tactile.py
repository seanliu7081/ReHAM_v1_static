"""Measured containment in the robot's own MuJoCo collision meshes and boxes."""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from reham.geometry import quat_wxyz_to_mat


class MeasuredRobotSweep:
    """MuJoCo mesh collisions use the convex hull. Each geometry keeps its own solid."""

    def __init__(self, model):
        import mujoco
        m = model.m
        self.solids = []
        self.complete = True
        for link, body in enumerate(model.bodies):
            start = int(m.body_geomadr[body])
            for g in range(start, start + int(m.body_geomnum[body])):
                if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                    continue
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                    half = m.geom_size[g]
                    planes = np.column_stack((np.vstack((np.eye(3), -np.eye(3))), -np.tile(half, 2)))
                    low, high = -half, half.copy()
                elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    mesh = m.geom_dataid[g]
                    first = m.mesh_vertadr[mesh]
                    vertices = m.mesh_vert[first:first + m.mesh_vertnum[mesh]].astype(float)
                    low, high = vertices.min(0), vertices.max(0)
                    try:
                        planes = ConvexHull(vertices).equations
                    except QhullError:
                        planes = None
                else:
                    self.complete = False
                    continue
                self.solids.append((link, m.geom_pos[g].copy(), quat_wxyz_to_mat(m.geom_quat[g]),
                                    low, high, planes))

    def excludes(self, points, poses):
        """Only a complete, measured sweep can rule out the robot itself as the contact."""
        if not self.complete or not self.solids:
            return np.ones(len(points), bool)
        R, p = poses
        hit = np.zeros(len(points), bool)
        for link, origin, rotation, low, high, planes in self.solids:
            for start in range(0, len(p), 64):
                idx = np.flatnonzero(~hit)
                if not len(idx):
                    return hit
                t = slice(start, start + 64)
                local = ((points[idx] - p[t, link, None]) @ R[t, link] - origin) @ rotation
                rows, cols = np.where(np.all((local >= low) & (local <= high), axis=2))
                if planes is None:
                    hit[idx[cols]] = True
                    continue
                # Bound workspace for long measured histories and detailed CAD meshes.
                for begin in range(0, len(rows), 256):
                    sl = slice(begin, begin + 256)
                    x = local[rows[sl], cols[sl]]
                    inside = (x @ planes[:, :3].T + planes[:, 3] <= 1e-10).all(1)
                    hit[idx[cols[sl][inside]]] = True
        return hit
