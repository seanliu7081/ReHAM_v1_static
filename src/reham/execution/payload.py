"""Measured jaw geometry, thin holds and actuator-confirmed gripper intent."""
from dataclasses import dataclass

import numpy as np


def measured_gap(q, pad_offset_m, *, conservative=False):
    """Translate effective jaw coordinates into the observed inner pad spacing in metres."""
    left, right = float(q[7]) + pad_offset_m, -float(q[8]) + pad_offset_m
    if conservative:
        return float(max(0., 2 * min(left, right)))
    return float(left + right)


@dataclass(frozen=True)
class GripperSweep:
    """Interval in grip-site coordinates, with outward axial travel relative to entry."""
    gap_from_m: float
    gap_to_m: float
    axial_delta_m: float
    max_advance_m: float
    tip_z_bounds_m: tuple[float, float]
    half_gap_bounds_m: tuple[float, float]

    @classmethod
    def from_curve(cls, start, end, gaps, tips):
        gaps, tips = np.asarray(gaps, float), np.asarray(tips, float)
        if not (np.isfinite([start, end]).all() and np.isfinite(gaps).all() and np.isfinite(tips).all()):
            raise ValueError("non-finite encoder sweep")
        order = np.argsort(gaps)
        a, b = np.interp([start, end], gaps[order], tips[order])
        low, high = sorted((float(start), float(end)))
        inside = tips[(gaps > low) & (gaps < high)]
        lo = float(min(a, b, inside.min(initial=np.inf)))
        hi = float(max(a, b, inside.max(initial=-np.inf)))
        return cls(float(start), float(end), float(b-a), float(hi-a), (lo, hi), (low/2, high/2))


class ThinHoldWindow:
    """Off-stop readings must remain consecutive throughout a measured lift."""
    def __init__(self, lift_m):
        self.lift_m = float(lift_m)
        self.clear()

    def clear(self):
        self.step, self.z_low, self.rise, self.readings = None, np.inf, 0., 0

    def observe(self, step, z, off_stop):
        if not off_stop:
            self.clear()
            return False
        if step is None or self.step is None or not 0 <= step - self.step <= 1:
            self.clear()
        if step is None or self.step != step:
            self.readings += 1
        self.step = step
        self.z_low = min(self.z_low, float(z))
        self.rise = max(self.rise, float(z) - self.z_low)
        return self.certified

    @property
    def certified(self):
        return self.readings > 0 and self.rise >= self.lift_m


class PayloadOwner:
    def gripper_sweep(self, gap_from, gap_to):
        return self.h.rm.gripper_sweep(gap_from, gap_to)

    def _gap_event(self, gap):
        self.gaps.append(gap)
        if self.h.held is None:
            self._thin_run_read(gap)
        if self.gap_floor is None:
            return None
        if getattr(self, "_thin_attached", False):
            lost = self._thin_release_read(gap)
        else:
            lost = gap <= .002
            if lost and self._off_stop(gap):
                self._grip_handover(gap)
                return None
        if lost:
            self._detach()
            return "grip_lost"
        if gap >= self.gap_floor + .006:
            # A contradictory reading alone does not prove separation.
            return "gap_rise"
        self.gap_floor = min(self.gap_floor, gap)
        return None

    def _bind_payload(self, obj, attachment, opening):
        h = self.h
        h.held, h.held_width = obj.oid, opening
        h.objects[obj.oid], h.id_map[obj.name] = obj, obj.oid
        h.checker.attached = attachment
        self.gap_floor = min(opening, self.gap_floor) if getattr(self, "gap_floor", None) is not None else opening

    def _clear_payload(self):
        h = self.h
        if h.held is not None:
            world = self._payload_world()
            if world is not None:
                h._forget_free(world)
            obj = h.objects.pop(h.held, None)
            if obj is not None:
                h.id_map.pop(obj.name, None)
                h.log("v3_detached", object=obj.name)
        h.held = h.held_width = h.checker.attached = self.gap_floor = None
        if getattr(self, "_thin_run", None) is not None:
            self._thin_run.clear()
        self._thin_attached, self._thin_low = False, 0
        setter = getattr(self.rb, "set_payload_attached", None)
        if setter is not None:
            setter(False)
        return True

    def _accept_gripper(self, intended, name, entry_pose):
        """Called only for the first acknowledged command, before its geometry postcheck."""
        self.gripper_command = intended
        self.gaps.clear()
        if intended == "open":
            self._f0_failed_gap = self._unresolved_slide = None
            self._detach()
            self.grasp_name = self.close_pose = self.close_step = None
        elif self.gap_floor is None:
            self.grasp_name, self.close_pose, self.close_step = name, entry_pose, self.rb.steps
        if hasattr(self.h, "log"):
            self.h.log("gripper_ack", gripper=intended, held=self.h.held is not None)
