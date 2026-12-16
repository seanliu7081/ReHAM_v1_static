"""Observation, rigid payload acquisition and gripper evidence for every drive."""
from __future__ import annotations

from copy import copy

import numpy as np
from scipy import ndimage
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from reham.world.scene import ObjectModel, depth_disproves_points, hull_surface_samples, project_mask, voxel_down
from .motion import Attached, Checker
from .observation import HELD_MASK_MARGIN, HELD_MAX_RADIUS, LoadObservation, _support
from .payload import PayloadOwner, ThinHoldWindow


def _set_held_masks(frames, R, p, site_points):
    world = p + site_points @ R.T
    box = (R.copy(), p.copy(), site_points.min(0) - HELD_MASK_MARGIN, site_points.max(0) + HELD_MASK_MARGIN)
    for frame in frames:
        frame.meta["held_mask"] = ndimage.binary_fill_holes(project_mask(frame, world, radius_px=5))
        frame.meta["held_box"] = box


class HeldObjectPolicy(PayloadOwner, LoadObservation):
    """Use encoder residuals, two-pad RGB-D and measured swing for both release and carrying."""

    def _init_grasp(self):
        from collections import deque

        self.gripper_command = "close" if self.rb.grip_cmd > 0 else "open"
        self.grasp_name = self.close_pose = self.close_step = self.gap_floor = None
        self.gaps = deque(maxlen=5)
        self.frames, self.box_revision = (), 0
        self._obstacle_stop = None
        self._held_radius, self._held_span_ref = HELD_MAX_RADIUS, 0.

    def _disproved_held_surface(self, att, R, p):
        old_world = p + att.model_site @ R.T
        return np.logical_or.reduce([
            depth_disproves_points(fr, old_world, 0.012, occlusion_mask=fr.robot_mask) for fr in self.frames
        ])

    def _update_held_surface(self, att, live, R, p, opening, disproved=None):
        """Fuse an accepted pad observation with the held surface at the capture pose."""
        h = self.h
        old = att.model_site
        if disproved is None:
            disproved = self._disproved_held_surface(att, R, p)
        old_span = np.linalg.norm(np.ptp(old, axis=0))
        live_span = np.linalg.norm(np.ptp(live, axis=0))
        pivot = (disproved.sum() >= 30 and disproved.mean() >= 0.25
                 and len(live) >= 48 and live_span >= 0.65 * old_span)
        width_changed = abs(opening - h.held_width) >= 0.004
        if pivot:
            # Occluded points can belong to the pivoted body if they remain connected to a live return.
            combined = np.concatenate([live, old[~disproved]])
            tree = cKDTree(combined)
            graph = tree.sparse_distance_matrix(tree, 0.010, output_type="coo_matrix")
            _, labels = connected_components(graph, directed=False)
            base = voxel_down(combined[np.isin(labels, labels[:len(live)])], 0.004)
        elif width_changed and len(live) >= 32 and live_span >= 0.75 * old_span:
            base = live
        else:
            base = voxel_down(np.concatenate([old[~disproved], live]), 0.004)
            if len(base) < 16:
                base = voxel_down(np.concatenate([old, live]), 0.004)
        if width_changed:
            h.held_width = opening
        c_pad = np.array([0.0, 0.0, np.mean(h.gripper_geom["pad_z"])])
        radius = np.linalg.norm(base - c_pad, axis=1)
        keep = radius <= HELD_MAX_RADIUS
        if np.count_nonzero(keep) < 3:
            return att
        base = base[keep]
        self._held_span_ref = max(float(getattr(self, "_held_span_ref", 0.0)),
                                  float(np.linalg.norm(np.ptp(base, axis=0))))
        self._held_radius = float(np.clip(radius[keep].max() + 0.030, 0.080 if pivot else self._held_radius,
                                          HELD_MAX_RADIUS))
        if pivot:
            h.log("v3_payload_pivot", previous=len(old), disproved=int(disproved.sum()), live=len(live),
                  retained=len(base), held_radius_m=round(self._held_radius, 4))
        hull = hull_surface_samples(base)
        shape = voxel_down(np.concatenate([base, hull]), 0.005) if len(hull) else voxel_down(base, 0.005)
        return Attached(h.held, shape, float(base[:, 2].min()), base, att.up_site)

    def _observe_held_surface(self, att, live_pts, R, p, opening):
        h = self.h
        live = (live_pts - p) @ R
        disproved = self._disproved_held_surface(att, R, p)
        old_span = float(np.linalg.norm(np.ptp(att.model_site, axis=0)))
        ref_span = max(old_span, float(getattr(self, "_held_span_ref", 0.0)))
        live_span = np.linalg.norm(np.ptp(live, axis=0))
        swing = (disproved.sum() >= 60 and disproved.mean() >= .50 and
                 len(live) >= 64 and live_span >= .65 * old_span)
        if swing:
            # A connected surface that grew beyond the rigid span can include a touching fixture.
            if live_span > 1.20 * ref_span or any(
                obj.signed_clearance(live_pts).min() < .020
                for oid, obj in h.objects.items() if oid != h.held and len(obj.points)
            ):
                return att
        else:
            lo, hi = att.pts_site.min(0) - .025, att.pts_site.max(0) + .025
            outside = live_pts[np.any((live < lo) | (live > hi), axis=1)]
            if len(outside):
                h.scene.clear_disproved_near(self.frames, outside, .020 + h.checker.near.SAMPLING)
                clearance = Checker.point_clearance(h.checker, outside, exclude=(h.held,), unknown=False)
                if not np.all(clearance >= .020):
                    return att
        h.checker.attached = self._update_held_surface(att, live, R, p, opening, disproved=disproved)
        if swing:
            h._clear_held_ghost(R, p, live_pts)
        return h.checker.attached

    def observe(self, *frames):
        if self.frames and self.frames[0].step == frames[0].step:
            return
        self.frames = frames
        h = self.h
        held_points = None
        att = h.checker.attached
        if h.held is not None and att is not None:
            q = frames[0].q
            opening = self.rb.measured_opening(q)
            if opening <= .002 and not getattr(self, "_thin_attached", False):
                if self.gap_floor is not None and self._off_stop(opening):
                    self._grip_handover(opening)
                else:
                    self._detach()
            if h.held is not None:
                rotations, sites = h.rm.site_pose(q[None])
                R, p = rotations[0], sites[0]
                live = self._pad_component(R, p, opening, max_radius=HELD_MAX_RADIUS)
                if len(live) >= 8:
                    held_points = live
                    if np.min(_support(h, live)) > .012:
                        att = self._observe_held_surface(att, live, R, p, opening)
                if h.held in h.objects:
                    h.objects[h.held].set_points(p + att.pts_site @ R.T)
                _set_held_masks(frames, R, p, att.pts_site)
        for frame in frames:
            h.scene.integrate(frame, extra_mask=frame.meta.get("held_mask"),
                              held_box=frame.meta.get("held_box"), held_points=held_points)
        h._remember_free()
        h.carve_robot()
        h._recall_free()
        h.scene.finalize()
        h._rec("on_map", "v3_rgbd")

    def _refresh(self):
        if not self.frames or self.frames[0].step != self.rb.steps:
            self.h.reobserve()

    def _attach(self, name, *, frames=None):
        if self.gripper_command != "close" or self.h.held is not None:
            return True
        thin = getattr(self, "_thin_attached", False) or self._thin_hold()
        if not thin and (len(self.gaps) < 5 or min(self.gaps) <= 0.002 or np.ptp(self.gaps) > self.gap_tolerance_m):
            return self.gap_floor is None and self.rb.finger_opening() <= 0.002
        h, (R, p) = self.h, self.rb.eef_pose()
        name = self.grasp_name or name
        opening = self.rb.finger_opening()
        sweep = getattr(getattr(h, "rm", None), "gripper_sweep", None)
        advance = 0. if sweep is None else sweep(2 * h.gripper_geom["pad_inner_open"], opening).axial_delta_m
        z_pad = float(np.mean(h.gripper_geom["pad_z"])) + advance
        refs = np.array([p, p + z_pad * R[:, 2], p - 0.5 * opening * R[:, 0], p + 0.5 * opening * R[:, 0]])
        views = {} if frames is None else {"frames": frames}
        pts_sam = self._object_points(name, refs, holding=True, **views)
        pts_pad = self._pad_component(R, p, opening, max_radius=HELD_MAX_RADIUS, **views)
        merged = False
        pts, source = (pts_sam, "SAM") if len(pts_sam) else (pts_pad, "RGBD_pad_component")
        target_oid = h.id_map.get(name)
        exclude = () if target_oid is None else (target_oid,)
        other_models_clear = len(pts_pad) > 0 and all(
            obj.signed_clearance(pts_pad).min() >= 0.020
            for oid, obj in h.objects.items() if oid not in exclude and len(obj.points)
        )
        if len(pts_sam) and len(pts_pad) and cKDTree(pts_sam).query(pts_pad)[0].min() <= 0.015:
            # Collision checks can see the target at both its current and pre-lift poses.
            combined = np.concatenate((pts_sam, pts_pad))
            checker = copy(h.checker)
            checker.free_near = [(combined, .012, True)]
            if self.close_pose is not None:
                R_close, p_close = self.close_pose
                origin_combined = p_close + ((combined - p) @ R) @ R_close.T
                checker.free_near.append((origin_combined, .015, True))
            if other_models_clear and np.all(Checker.point_clearance(checker, pts_pad, exclude=exclude,
                                                                     unknown=False) >= 0.020):
                pts, source = voxel_down(combined, 0.004), "SAM+RGBD_pad_component"
                merged = True
        if len(pts) < 3:
            return self._thin_unmodelled(name, len(pts_sam), len(pts_pad)) if thin else False
        name = name or "held object"
        local = (pts - p) @ R
        c_pad = np.array([0.0, 0.0, np.mean(h.gripper_geom["pad_z"])])
        radius = np.linalg.norm(local - c_pad, axis=1)
        keep = radius <= HELD_MAX_RADIUS
        if keep.sum() < 3:
            return self._thin_unmodelled(name, len(pts_sam), len(pts_pad)) if thin else False
        pts, local = pts[keep], local[keep]
        model_span = float(np.linalg.norm(np.ptp(local, axis=0)))
        span_ref = model_span
        if len(pts_pad) >= 16 and other_models_clear and (
            not len(pts_sam) or cKDTree(pts).query(pts_pad)[0].min() <= 0.015
        ):
            # Before lift, nearby unlabelled returns can veto fusion even when the
            # connected pad surface already measures the full span of the payload.
            pad_local = (pts_pad - p) @ R
            pad_local_kept = pad_local[np.linalg.norm(pad_local - c_pad, axis=1) <= HELD_MAX_RADIUS]
            if len(pad_local_kept) >= 16:
                span_ref = max(model_span, float(np.linalg.norm(np.ptp(pad_local_kept, axis=0))))
        self._held_span_ref = span_ref
        self._held_radius = float(np.clip(radius[keep].max() + 0.03, 0.08, HELD_MAX_RADIUS))
        hull = hull_surface_samples(local)
        pts_cat = np.concatenate([local, hull]) if len(hull) else local
        shape = voxel_down(pts_cat, 0.005)
        oid = max(h.objects, default=0) + 1
        obj = ObjectModel(oid, name, name, "payload", float(pts[:, 2].min()), held=True)
        obj.set_points(pts)
        att = Attached(oid, shape, float(local[:, 2].min()), local, R[2].copy())
        self._bind_payload(obj, att, opening)
        self._retire_grasp(obj, R, p, pts)
        _set_held_masks(self.frames if frames is None else frames, R, p, shape)
        h.scene.finalize()
        h.log("v3_attached", object=name, source=source, points=len(pts), gap_mm=round(1e3 * opening, 2),
              sam_points=len(pts_sam), pad_points=len(pts_pad), merged=merged,
              model_extent_m=np.ptp(local, axis=0).round(4).tolist(), held_radius_m=round(self._held_radius, 4))
        if thin:
            self._thin_attached, self._thin_low = True, 0
            self._set_payload_flag(True)
        return True

    def _thin_run_read(self, gap):
        run = getattr(self, "_thin_run", None)
        if run is None:
            run = self._thin_run = ThinHoldWindow(self.thin_lift_m)
        active = self.gripper_command == "close" and self._off_stop(gap)
        height = self.rb.eef_pose()[1][2] if active else 0.
        run.observe(getattr(self.rb, "steps", None), height, active)
        return run

    def _thin_hold(self):
        opening = self.rb.finger_opening()
        if opening > .002:
            return False
        run = self._thin_run_read(opening)
        self.h.log("thin_check", gap_mm=round(1e3 * opening, 4), rise_mm=round(1e3 * run.rise, 1),
                   readings=run.readings, certified=run.certified)
        return run.certified

    def _thin_unmodelled(self, name, sam_points, pad_points):
        self.h.log("thin_unmodelled", object=name, sam_points=int(sam_points), pad_points=int(pad_points))
        return False

    def _set_payload_flag(self, attached):
        setter = getattr(self.rb, "set_payload_attached", None)
        if setter is not None:
            setter(bool(attached))

    def _detach(self):
        if self._clear_payload():
            self._held_radius, self._held_span_ref = HELD_MAX_RADIUS, 0.

    def _thin_release_read(self, gap, **log_extra):
        at_stop = self._at_stop(gap)
        self._thin_low = getattr(self, "_thin_low", 0) + 1 if at_stop else 0
        lost = self._thin_low >= self.empty_stop_readings
        if lost:
            self.h.log("thin_release", gap_mm=round(1e3 * gap, 4), readings=self._thin_low, **log_extra)
        return lost

    def _grip_handover(self, gap):
        self._thin_attached, self._thin_low = True, 0
        self._set_payload_flag(True)
        self.h.log("grip_handover", gap_mm=round(1e3 * gap, 4), previous_gap_floor_mm=round(1e3 * self.gap_floor, 2),
                   attached=self.h.held is not None)
        self.gap_floor = min(self.gap_floor, gap)

    def _thin_check(self):
        if self.gripper_command != "close":
            return None
        opening = self.rb.finger_opening()
        if opening > .002:
            return None
        run = getattr(self, "_thin_run", None)
        attached = bool(getattr(self, "_thin_attached", False))
        certified = attached or (run is not None and run.certified)
        return {"fingers_off_closed_stop": bool(self._off_stop(opening)), "certified_hold": certified}
