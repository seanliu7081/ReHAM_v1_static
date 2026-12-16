"""Compile ranked world goals into joint postures, approach windows and a checked handoff."""
from contextlib import contextmanager
from dataclasses import replace
from time import perf_counter

import numpy as np

from reham.geometry import rot_err
from reham.world.scene import ObjectModel, OCC, UNKNOWN
from traceplan.contract import EndCandidate

from .handoff import Handoff
from .targets import APPROACH_RANGE_M, measured_entry, relay_accepts, resolve_target
from .trace import JOINT_SLACK, unique_goals


PIN_KEYS = ("pin", "pinned_joint", "pinned_limit", "pinned_margin_rad", "pin_escape", "joint",
            "pinned_start", "start_margin_rad", "pin_reason")


@contextmanager
def contact_target(h, name, points):
    """Scope the terminal finger exemption to just the observed target material."""
    if not len(points):
        yield None
        return
    scene = h.scene
    oid = 2
    while oid in h.objects:
        oid += 1
    obj = ObjectModel(oid, name, name, "target", float(points[:, 2].min()), voxel_labels=True)
    obj.set_points(points)
    labels, shadow = scene.label.copy(), scene.shadow.copy()
    previous = h.id_map.get(name)
    h.objects[oid], h.id_map[name] = obj, oid
    try:
        scene.propagate_label(obj, radius_vox=1)
        solid = (scene.state == OCC) | scene.inferred
        within = np.zeros(scene.shape, bool)
        within[solid] = obj.inside(scene.centers[solid.ravel()], tol=.01)
        # Never clobber an independent observed obstacle's label.
        within &= (labels == 0) | (labels == obj.oid)
        scene.label[within] = obj.oid
        below = np.zeros(scene.shape[:2], bool)
        for k in reversed(range(scene.shape[2])):
            unknown = scene.state[:, :, k] == UNKNOWN
            below = within[:, :, k] | (below & unknown)
            scene.shadow[:, :, k][below & unknown] = obj.oid
        scene.label[scene.inferred & (scene.shadow == obj.oid)] = obj.oid
        scene.label[labels != 0] = labels[labels != 0]
        scene.shadow[shadow != 0] = shadow[shadow != 0]
        scene._touch()
        yield name
    finally:
        h.objects.pop(oid, None)
        if previous is None:
            h.id_map.pop(name, None)
        else:
            h.id_map[name] = previous
        # Observations during a timed flight can add *new* labels. Roll
        # back only the temporary object and its shadow in the same map.
        for field, prior in ((scene.label, labels), (scene.shadow, shadow)):
            mask = field == oid
            field[mask] = prior[mask]
        scene._touch()


def postures(model, R, p, start, finger, deadline=None):
    """Prefer the native nearest safe solution and its most separated alternative."""
    limits = model.limits[:7]
    best = None
    margin = None
    options = {} if deadline is None else {"deadline": deadline}
    for n in (12, 32):
        solutions = model.solve_ik(R, p, start, n_random=n, finger=finger, **options)
        if not len(solutions):
            continue
        slack = np.minimum(solutions - limits[:, 0], limits[:, 1] - solutions).min(1)
        if margin is None or slack.max() > margin:
            margin, best = float(slack.max()), solutions[int(np.argmax(slack))]
        safe = solutions[slack >= JOINT_SLACK]
        if len(safe):
            seeds = [safe[0]]
            if len(safe) > 1:
                seeds.append(safe[np.argmax(np.linalg.norm(safe - safe[0], axis=1))])
            return seeds, margin, True
    return ([] if best is None else [best]), margin, False


def flip_fallback(held, command, safe):
    """Only an empty open hand without a safe upright posture may flip its wrist."""
    return held is None and command == "open" and not safe


def compile_ends(motion, goals, q, finger, entity):
    """Offer nominal then sliding endpoints per seed, with all upright candidates before flips."""
    h = motion.h
    upright, fallback, flips = [], [], []
    deadline = perf_counter() + h.tm.remaining_ms() / 1000. if hasattr(h.tm, "remaining_ms") else None
    for index, R, p in unique_goals(goals):
        original = None
        for flipped in (False, True):
            if flipped:
                R = R @ np.diag([-1., -1., 1.])
            if deadline is not None and perf_counter() >= deadline:
                raise motion.transit_failure("certificate_deadline", require_reobserve=True)
            seeds, margin, safe = postures(h.rm, R, p, q[:7], finger, deadline)
            if flipped:
                flips.append(dict(candidate=index, original_ik_margin_rad=original, R=R,
                                  flipped_ik_margin_rad=margin, flipped_safe_ik=safe, flipped_ik=bool(seeds)))
            for seed in seeds or [None]:
                for slide in (0., APPROACH_RANGE_M):
                    end = EndCandidate(R, p, q=seed, approach=R[:, 2], standoff=slide, entity=entity)
                    end.v3_index = index
                    (fallback if flipped else upright).append(end)
            if flipped or not flip_fallback(h.held, motion.gripper_command, safe):
                break
            original = margin
    for offer in flips:
        offer["upright_ends_before"] = len(upright)
    return upright + fallback, flips


class TransitPolicy:
    """Shared world-goal planner. Robot-specific evidence and errors are inputs."""

    def _transit_grip(self, robot):
        gap = robot.finger_opening()
        if reason := self._gap_event(gap):
            raise self.transit_failure(reason, measured_gap_mm=1000. * gap)
        return False

    def _stabilize_grip(self):
        if self.gripper_command != "close" or self.h.held is not None or self.rb.finger_opening() <= .002:
            return None
        R, p = self.rb.eef_pose()
        for _ in range(4):
            if len(self.gaps) == 5 and min(self.gaps) > .002 and np.ptp(self.gaps) <= self.gap_tolerance_m:
                return None
            result = self._contact({"skill": "wait", "max_steps": 5}, R, p, self.grasp_name)
            if not result[0]:
                return result
        if not self.gaps or (min(self.gaps) > .002 and np.ptp(self.gaps) > self.gap_tolerance_m):
            return False, "gripper_unsettled", {"range_mm": 1000.*np.ptp(self.gaps) if self.gaps else None}

    def _transit(self, goals, name, *, next_segment=None):
        self._obstacle_stop = None
        if refusal := self._stabilize_grip():
            return refusal
        self._refresh()
        h = self.h
        if not self._attach(name):
            return False, "payload_not_visible", {}
        points = self._object_points(name, np.asarray([g[2] for g in goals])) if name and h.held is None else ()
        q = self.rb.q()
        finger = float(np.clip((q[7] - q[8]) / 2, -.005, .04))
        offers = []
        try:
            with contact_target(h, name, points) as entity:
                if not h.tm.begin_search():
                    return False, "certificate_deadline", {"require_reobserve": True}
                ends, offers = compile_ends(self, goals, q, finger, entity)
                result = h.tm.move(ends, "v3_transit", grip=self.rb.grip_cmd, finger=finger,
                                   entity=entity, approach=ends[0].approach, goal_near=bool(name),
                                   keep_ends=len(ends))
                rejected = getattr(h.tm, "end_rejections", {})
                self._log_flips(offers, "arrived" if result is not None else "no_path")
                if result is None:
                    return False, "no_path", dict(detail=h.last_move, end_rejections=rejected)
                ok, why, detail = self._arrival(next_segment)
                if rejected:
                    detail["end_rejections"] = rejected
                return ok, why, detail
        except self.transit_failure as exc:
            self._log_flips(offers, exc.reason)
            return False, exc.reason, self._failure_details(exc.info)
        except getattr(self, "interrupts", ()):
            try:
                self._log_flips(offers, "episode_end")
            except Exception:
                pass  # A reporting failure cannot replace a host interruption.
            raise

    @staticmethod
    def _failure_details(info):
        """Expose the same measured pin evidence to the agent for any interrupted transit."""
        details = info.get("detail") if isinstance(info, dict) else None
        if isinstance(details, dict):
            return {**info, **{k: details[k] for k in PIN_KEYS if k in details}}
        return info

    def _arrival(self, successor):
        tm = self.h.tm
        _, resp, end = tm.last_executed
        R, p = self.rb.eef_pose()
        s = float(resp.standoff or 0.)
        result = dict(candidate=end.v3_index, arrival_state="at_standoff" if s > 0 else "at_target",
                      target_xyz_m=end.p.tolist(), requested_pose_wxyz=self.bridge.pose_wxyz(end.R, end.p),
                      realized_pose_wxyz=self.bridge.pose_wxyz(R, p),
                      position_error_m=float(np.linalg.norm(p-end.p)),
                      orientation_error_rad=float(np.linalg.norm(rot_err(R,end.R))),
                      standoff_m=s, nominal_pose_m=end.p.tolist(),
                      standoff_rotation=end.R.tolist(), standoff_target_m=(end.p - s * end.approach).tolist())
        self._standoff_relay = Handoff.after_transit(end, s)
        entry = result["next_entry"] = measured_entry(self, successor, R, p)
        if successor is not None and self._standoff_relay is not None:
            self._standoff_relay = replace(self._standoff_relay, eligible=tuple(entry["eligible_candidate_indices"]))
        return True, "arrived", result

    def candidate_pose(self, candidate, R0, p0):
        R, p, limits, accepted = resolve_target(self, candidate, R0, p0)
        relay = getattr(self, "_standoff_relay", None)
        allowed = accepted or relay_accepts(self, relay, candidate, R0, p0, R, p, limits)
        return (R, p) if allowed else None

    def _log_flips(self, flips, transit_result):
        """v9 F5 logging (events.jsonl only): each flipped-wrist offer of one transit with the best IK joint margin of
        the requested and of the flipped orientation, and whether TRACE certified a flipped end of that candidate
        (h.tm.last_end, set just before its execution, so certified == executed), and whether it arrived."""
        h = self.h
        end = getattr(getattr(h, "tm", None), "last_end", None)
        while flips:
            offer = flips.pop(0)
            R_flip = offer.pop("R")
            chosen = bool(end is not None and getattr(end, "v3_index", None) == offer["candidate"]
                          and np.allclose(np.asarray(end.R, float), R_flip))
            if hasattr(h, "log"):
                h.log("v9_f5_flip_fallback", **offer, certified=chosen, executed=chosen,
                      arrived=chosen and transit_result == "arrived", transit_result=transit_result)

    def _carry_relay(self, relay, segment):
        """v9 F3 (Rev 6.3): after a segment that does not move the hand (set_gripper, wait), the relay goes on to the
        next segment when the measured hand is still within v8's arrival tolerance (2 mm, 0.04 rad) of the certified
        standoff pose; otherwise (e.g. an F0 retreat moved it) it is dropped. Logged as v9_f3_relay_carry."""
        R1, p1 = self.rb.eef_pose()
        kept, position_error, rotation_error = relay.stays(R1, p1)
        kept = kept and relay.valid_for(self)
        if kept:
            self._standoff_relay = relay.carried_on()
        if hasattr(self.h, "log"):
            self.h.log("v9_f3_relay_carry", kept=bool(kept), carried_segments=relay.carried + int(kept),
                       position_error_m=round(position_error, 5),
                       rotation_error_rad=None if rotation_error is None else round(rotation_error, 4),
                       skills=[f'{c["profile"]}:{c["skill"]}' for c in segment["candidates"]])
