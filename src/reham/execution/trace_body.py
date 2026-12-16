"""Hand and payload envelopes for TRACE plans, flight checks and braking."""
from __future__ import annotations

import numpy as np

from traceplan.contract import GROUPS, Spheres
from .finger import StaticFingerCover
from .motion import collision_surface


BODY = {"palm": 0.012, "finger": 0.008, "link": 0.02, "payload": 0.015, "payload_r": 0.009, "payload_gap": 0.003}


def _cover(pts, spacing, r0):
    """Voxel-downsample at `spacing`: one sphere per occupied voxel at the middle of its points' box, radius = its
    farthest point + r0, so the spheres cover every sample sphere."""
    _, inv = np.unique(np.floor(pts / spacing).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.ravel()
    n = inv.max() + 1
    lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    np.minimum.at(lo, inv, pts)
    np.maximum.at(hi, inv, pts)
    c = 0.5 * (lo + hi)
    r = np.zeros(n)
    np.maximum.at(r, inv, np.linalg.norm(pts - c[inv], axis=1))
    return c, r + r0


def hand_spheres(rm, finger, cfg=BODY):
    """Palm and finger collision samples at this finger opening plus link 7 (rigid with the hand), as spheres in
    the grip-site frame (groups palm, finger, link)."""
    qf = rm.full_q(np.zeros((1, 7)), finger)
    Rs, ps = rm.site_pose(qf)
    L = (rm.points_world(qf)[0] - ps[0]) @ Rs[0]
    g, rad, body = rm.points.group, rm.points.radius, rm.points.body
    parts = (("palm", g == 1), ("finger", g == 2), ("link", body == rm.arm_body_of_joint[-1]))
    C, R, G = [], [], []
    for name, sel in parts:
        c, r = _cover(L[sel], cfg[name], rad[sel].max())
        C.append(c)
        R.append(r)
        G.append(np.full(len(c), GROUPS.index(name)))
    return Spheres(np.concatenate(C), np.concatenate(R), np.concatenate(G))


def open_hand_spheres(rm, hand, hold, cfg=BODY):
    """Include the same curved linkage bins and padding used for each transit tick."""
    cover = StaticFingerCover(rm)
    cover._local(*hold.bounds)
    points, radii, _ = cover.fine
    c, r = _cover(points, cfg["finger"], radii.max() + hold.padding)
    group = GROUPS.index("finger")
    keep = hand.groups != group
    return Spheres(hand.centers[keep], hand.radii[keep], hand.groups[keep]) + Spheres(c, r, np.full(len(c), group))


def payload_spheres(attached, cfg=BODY):
    """The held object's closed collision model as spheres (group payload). Radius at least 0.9 cm and always the
    voxel's farthest sample plus half the hull-sample spacing, so the surface between samples is covered too."""
    c, r = _cover(collision_surface(attached), cfg["payload"], cfg["payload_gap"])
    return Spheres(c, np.maximum(r, cfg["payload_r"]), np.full(len(c), GROUPS.index("payload")))
