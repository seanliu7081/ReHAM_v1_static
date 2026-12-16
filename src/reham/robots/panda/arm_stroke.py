"""MuJoCo self-collision pairs and measured clearances for Panda contact."""
from itertools import combinations
from reham.execution.self_escape import SelfDistance, SelfClearance

import mujoco
import numpy as np

from reham.geometry import quat_wxyz_to_mat
from traceplan.support import support_distance


class ArmStrokeCheck:
    """Check robot-only self-collisions, observed arm clearance and the table along the IK chain."""

    def __init__(self, h):
        self.h = h
        self.arm = h.rm.points.group == 0
        self.pr = h.rm.points.radius[self.arm]
        self.held = (h.held,) if h.held is not None else ()
        rm, m = h.rm, h.rm.m
        self.rm = rm
        self.samples = {i: row for i, row in enumerate(rm.points.local) if len(row)}
        self.data = mujoco.MjData(m)
        geoms = [g for b in rm.bodies for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])
                 if m.geom_contype[g] or m.geom_conaffinity[g]]
        excluded = set(map(int, m.exclude_signature))
        gripper = {b for b, n in zip(rm.bodies, rm.body_names) if n.startswith("gripper0_")}
        pairs = []
        for ga, gb in combinations(geoms, 2):
            ba, bb = sorted((int(m.geom_bodyid[ga]), int(m.geom_bodyid[gb])))
            wa, wb = int(m.body_weldid[ba]), int(m.body_weldid[bb])
            if wa == wb or wa == m.body_weldid[m.body_parentid[wb]] or wb == m.body_weldid[m.body_parentid[wa]]:
                continue
            if (ba in gripper and bb in gripper) or ((ba << 16) + bb) in excluded:
                continue
            if (m.geom_contype[ga] & m.geom_conaffinity[gb]) or (m.geom_contype[gb] & m.geom_conaffinity[ga]):
                pairs.append((ga, gb))
        self.ga, self.gb = np.array(pairs, dtype=int).reshape(-1, 2).T
        self.radii = m.geom_rbound[self.ga] + m.geom_rbound[self.gb]
        self.geoms = np.asarray(geoms, dtype=int)
        self.bodies = np.array([rm.bodies.index(int(m.geom_bodyid[g])) for g in geoms],dtype=int)
        self.local_p = m.geom_pos[self.geoms].copy()
        self.local_R = quat_wxyz_to_mat(m.geom_quat[self.geoms])
        self.rejected = {"self": 0, "arm": 0, "table": 0}

    def pair_name(self, pair):
        if isinstance(pair, tuple):
            return " / ".join(self.rm.body_names[i] for i in pair)
        if pair is None or pair < 0:
            return None
        m = self.h.rm.m
        return " / ".join(m.body(m.geom_bodyid[g]).name for g in (self.ga[pair], self.gb[pair]))

    def distance_many_fk(self, R, P, cap):
        """Evaluate robot-only convex distances from the same FK as the arm certificate."""
        m, data = self.h.rm.m, self.data
        rotations = R[:, self.bodies]
        centers = P[:, self.bodies] + np.einsum("nkij,kj->nki", rotations, self.local_p)
        matrices = (rotations @ self.local_R).reshape(len(R),len(self.geoms),9)
        ds, pairs = np.full(len(R),float(cap)), np.full(len(R),-1,dtype=int)
        for i,(p,rot) in enumerate(zip(centers,matrices)):
            data.geom_xpos[self.geoms] = p
            data.geom_xmat[self.geoms] = rot
            sep = np.linalg.norm(data.geom_xpos[self.ga] - data.geom_xpos[self.gb], axis=1)
            for k in np.flatnonzero(sep < self.radii + cap):
                d = mujoco.mj_geomDistance(m, data, self.ga[k], self.gb[k], cap, None)
                if d < ds[i]:
                    ds[i], pairs[i] = d, k
        return ds, pairs

    def _witness(self, k, cap):
        if k < 0:
            return SelfDistance(float(cap), None, None, None)
        m = self.rm.m
        a, b = int(self.ga[k]), int(self.gb[k])
        line = np.empty(6)
        d = mujoco.mj_geomDistance(m, self.data, a, b, cap, line)
        if d >= cap:
            return SelfDistance(float(cap), None, None, None)
        pair = tuple(self.rm.bodies.index(int(m.geom_bodyid[x])) for x in (a, b))
        return SelfDistance(float(d), pair, line[:3], line[3:])

    def distance(self, q, cap=.06):
        _, pairs = self.distance_many_fk(*self.rm.fk(np.atleast_2d(q)), cap=cap)
        return self._witness(pairs[0], cap)

    def fine_distance(self, q, *, cap, **_):
        # Native geometry is exact at both requested sampling resolutions.
        return self.distance(q, cap=cap)

    def fine_distance_fk(self, R, P, *, cap, **_):
        _, pairs = self.distance_many_fk(R[None], P[None], cap=cap)
        return self._witness(pairs[0], cap)

    def clearance(self, q, *, cap, fine_cap, window=None, **_):
        # The witness is read from this evaluation's private MjData. A cached
        # scalar from another FK evaluation cannot supply its endpoint pair.
        best = self.distance(q, cap)
        fine = best if best.d < fine_cap else SelfDistance(float(fine_cap), None, None, None)
        if window is None or fine.pair is None:
            return SelfClearance(best, fine, None if window is None else [])
        p = self.data.geom_xpos
        sep = np.linalg.norm(p[self.ga] - p[self.gb], axis=1)
        near = np.flatnonzero(sep < self.radii + max(fine.d + window, 0.))
        ties = [w for k in near if (w := self._witness(k, fine_cap)).pair is not None
                and w.d <= fine.d + window]
        return SelfClearance(best, fine, sorted(ties, key=lambda w: w.d))

    def __call__(self, q, finger, step_i, progress):
        h = self.h
        full = h.rm.full_q(q, finger)
        if self.distance(full,cap=.002).d < -.0005:
            self.rejected["self"] += 1
            return False
        pts = h.rm.points_world(full, groups=[0])[0]
        if np.min(support_distance(pts, h.table_z, getattr(h.scene, "table_xy", None)) - .5 * self.pr) < .012:
            self.rejected["table"] += 1
            return False
        coarse = h.scene.clearance(pts, self.held, include_unknown=False) - self.pr
        near = coarse < .02
        if near.any() and np.min(h.checker.point_clearance(pts[near], self.held, unknown=False) - self.pr[near]) < .008:
            self.rejected["arm"] += 1
            return False
        return True
