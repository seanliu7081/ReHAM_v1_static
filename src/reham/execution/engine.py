"""The episode's only segment queue. Robot controllers own local feedback laws."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from .steps import hardware_fault
from .control import execute_group, retry_entry, retry_valid
from .ownership import BatchGrasps
from .batch import TransitObstacleMap


@dataclass
class GraspHistory:
    """Keep semantic attribution separate from measured attachment and release."""
    last_grasp: str | None = None
    last_release: str | None = None
    last_open: dict | None = None
    release_settled: bool = True

    def update(self, segment, action, result):
        if action["skill"] != "set_gripper":
            return
        if action["gripper"] == "open":
            self.last_open = {"ok": bool(result["ok"]), "reason": result["reason"]}
            self.release_settled = bool(result["ok"] and result.get("actions", 0) > 0)
            if result["ok"] and result.get("actions", 0) > 0:
                self.last_release, self.last_grasp = self.last_grasp, None
        elif action["gripper"] == "close":
            if result["ok"] and result.get("actions", 0) > 0:
                self.last_open = None
                self.release_settled = True
                self.last_grasp = segment["object"]


def suspend(actions):
    """A checkpoint returns intent for review. Issued moves are never in this slice."""
    return [dict(id=a.id, object=a.object, checkpoint=a.checkpoint, checkpoint_object=a.checkpoint_object,
                 candidates=[c.pending() for c in a.candidates]) for a in actions]


_STOP_SKIP = frozenset({"ok", "reason", "actions", "candidate", "target_xyz_m", "request", "entry_xyz_m"})


def stop_details(result):
    """P1 segment_history "stop" (spec B2): the interrupted result's scalar detail fields (numbers rounded to 4 decimals,
    lists of <= 3 numbers kept), without ok/reason/actions/candidate; nested dicts, longer lists and None are left out
    (the latest segment's full result stays in feedback.evidence)."""
    def scalar(v):
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        if isinstance(v, (int, np.integer)):
            return int(v)
        if isinstance(v, (float, np.floating)):
            return round(v, 4)
        if isinstance(v, str):
            return v
        return None

    out = {}
    for key, value in result.items():
        if key in _STOP_SKIP or key.startswith("_"):
            continue
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            if len(value) <= 3 and all(isinstance(x, (int, float, np.integer, np.floating))
                                       and not isinstance(x, (bool, np.bool_)) for x in value):
                out[key] = [round(x, 4) for x in value]
            continue
        item = scalar(value)
        if item is not None:
            out[key] = item
    return out


def candidate_groups(segment):
    """Only adjacent, eligible world transits may share an IK and TRACE search."""
    choices = segment["candidates"]
    allowed = segment.get("_eligible_indices", range(len(choices)))
    group = []
    for i, c in enumerate(choices):
        shared = c["profile"] == "transit" and not c.get("anchor_id")
        if group and (not shared or i not in allowed):
            yield group
            group = []
        if i in allowed:
            if shared:
                group.append(i)
            else:
                yield [i]
    if group:
        yield group


def rejection(index, result):
    """Compact evidence for one rejected wire alternative, never a whole trajectory."""
    keys = ("reason", "anchor_id", "body", "group", "joint", "pinned_joint", "self_stop", "self_pair",
            "clearance_m", "need_m", "self_clearance_m", "self_predicted_clearance_m", "look_at",
            "reason_detail", "retry_invalidated", "require_reobserve", "evidence", "distance_m", "span_m",
            "rotation_rad", "max_rotation_rad", "source_frame_id")
    record = {k: result[k] for k in keys if k in result}
    detail = result.get("detail")
    if isinstance(detail, dict):
        record.update({k: detail[k] for k in keys if k in detail and k not in record})
        if detail.get("why"):
            record["why"] = detail["why"]
    return dict(record, candidate=index)


def execute_segment(motion, segment, *, next_segment=None):
    """The sole alternative loop. Advance only after a refusal at the same physical entry."""
    rb = motion.rb
    rb.step_segment_id = segment.get("id", getattr(rb, "step_segment_id", None))
    entry, start = retry_entry(motion), rb.steps
    saved_stop = getattr(motion, "_obstacle_stop", None)
    first_stop = result = None
    rejected = []
    choices = segment["candidates"]
    for indices in candidate_groups(segment):
        first = indices[0]
        candidate = choices[first]
        rb.step_candidate_index = first
        active = dict(segment, candidates=[choices[i] for i in indices], _candidate_indices=indices)
        relay = getattr(motion, "_standoff_relay", None)
        if missing := candidate.get("_anchor_unavailable_reason"):
            result = dict(ok=False, reason="anchor_measurement_unavailable", anchor_id=candidate["anchor_id"],
                          reason_detail=missing, candidate=first)
        else:
            result = execute_group(motion, active, next_segment=next_segment)
            if result.get("candidate") is not None:
                result["candidate"] = indices[result["candidate"]]
            if ident := candidate.get("anchor_id"):
                result["anchor_bindings"] = [dict(candidate=first, anchor_id=ident,
                                                 offset_xyz_m=candidate["offset_xyz_m"],
                                                 resolved_xyz_m=active["candidates"][0]["xyz_m"])]
            if annotate := getattr(motion, "segment_evidence", None):
                annotate(result)
        result["actions"] = rb.steps - start
        rejected.extend(result.pop("rejections", ()))
        if fault := hardware_fault(rb):
            result.update(ok=False, reason=fault)
            break
        if result["ok"] or result["actions"]:
            break
        if first_stop is None:
            first_stop = getattr(motion, "_obstacle_stop", None)
        # No measured progress. Restore candidate intent, never sensor observations.
        motion._obstacle_stop = saved_stop
        motion._standoff_relay = relay
        retry = retry_valid(motion, entry, result["reason"], result)
        seen = {r["candidate"] for r in rejected}
        rejected.extend(rejection(i, result) for i in indices if i not in seen)
        if not retry:
            break
    if result is None:
        return dict(ok=False, reason="no_eligible_candidate", actions=0, require_reobserve=True)
    if not result["ok"] and not result["actions"]:
        if first_stop is not None:
            motion._obstacle_stop = first_stop
        if "anchor_id" in result:
            result["require_reobserve"] = True
    if rejected:
        result["rejections"] = rejected
    return result


class ExecutionEngine:
    def __init__(self, session, finish):
        self.session = session
        self.finish = finish
        self.ownership = BatchGrasps()
        self.obstacles = TransitObstacleMap()
        self.grasp = GraspHistory()
        self.pending = []

    def execute(self, batch, queue, measurements, history):
        """Return (terminal status, feedback). Each candidate retains its wire index."""
        session = self.session
        h, motion, world = session.h, session.motion, session.world
        anchors = session.protocol.active_anchors
        rb = h.rb
        self.obstacles.update(batch.obstacle_map, batch.frame_id)
        motion.set_obstacles(self.obstacles.snapshot())
        self.pending = []
        eligible = None
        segments = world.bind(batch, measurements)
        for index, segment in enumerate(segments):
            if reason := session.budget.stop():
                return reason, None
            successor = segments[index + 1] if index + 1 < len(segments) else None
            selected = segment if eligible is None else dict(segment, _eligible_indices=eligible)
            rb.step_queue, rb.step_segment_id, rb.step_candidate_index = queue, segment["id"], None
            rb.step_phase = segment["candidates"][0]["profile"]
            meta = dict(queue=queue, index=index, segment=segment)
            h.log("v3_segment_start", **meta)
            start = rb.steps
            try:
                result = execute_segment(motion, selected, next_segment=successor)
                action = segment["candidates"][result.get("candidate", 0)]
                if (result["ok"] and action["skill"] == "set_gripper" and action["gripper"] == "close"
                        and motion._at_stop(rb.finger_opening())):
                    result.update(ok=False, reason="empty_grasp")
                if not result["ok"] and not hardware_fault(rb):
                    motion._standoff_relay = None
                    # A trajectory may already have stopped under its own certified guard.
                    # A contact refusal or slip needs the same measured in-place hold.
                    detail = result.get("detail") or {}
                    if "brake_state" not in detail:
                        result["brake"] = h.ex._stop(h.cm)
                        result["actions"] = rb.steps - start
            except getattr(motion, "interrupts", ()):
                receipt = getattr(getattr(rb, "step_ledger", None), "pending", None)
                stopped = dict(ok=False, reason="episode_end", actions=rb.steps - start,
                               pending_step=getattr(receipt, "step", None), candidate=rb.step_candidate_index)
                h.log("v3_segment_end", **meta, result=stopped)
                raise
            if fault := hardware_fault(rb):
                result.update(ok=False, reason=fault, actions=rb.steps - start)
                h.log("v3_segment_end", **meta, result=result)
                return fault, None
            pose = session.protocol.measured_pose()
            opening = rb.finger_opening()
            self.ownership.observe(result, segment, anchors, opening, np.asarray(pose[:3]),
                                   held=motion.gripper_command == "close" and motion.holds_object())
            target = result.get("target_xyz_m")
            extra = dict(target_xyz_m=None if target is None else [round(float(x), 3) + 0. for x in target])
            if result.get("rejections"):
                extra["rejections"] = result["rejections"]
            if not result["ok"] and (stop := stop_details(result)):
                extra["stop"] = stop
            gap = round(1000.0 * opening, 2)
            h.log("v3_segment_end", **meta, result=result, gap_mm=gap,
                  gripper_command=motion.gripper_command, robot_pose_wxyz=pose, held=h.held is not None)
            self.grasp.update(segment, action, result)
            self.finish.committed(action, result, rb)
            evidence = dict(result, measured_pose_wxyz=pose, measured_gap_mm=gap)
            entry = dict(step=rb.steps, queue=queue, segment_id=segment["id"], object=segment["object"],
                         skill=action["skill"], profile=action["profile"],
                         status="succeeded" if result["ok"] else "interrupted",
                         reason=result["reason"], actions=result["actions"], measured_gap_mm=gap, **extra)
            history.append(entry)
            h.ledger.append(entry)
            checkpoint = segment["checkpoint"]
            successor = result.get("next_entry") or {}
            eligible = (successor.get("eligible_candidate_indices")
                        if successor.get("status") == "executable" else None)
            if not result["ok"] or checkpoint != "none" or successor.get("status") == "infeasible":
                reason = (result["reason"] if not result["ok"] else
                          "visual_checkpoint" if checkpoint != "none" else "next_entry_infeasible")
                if reason == "visual_checkpoint":
                    obj = self.grasp.last_release if checkpoint == "released" else self.grasp.last_grasp
                    evidence.update(state=checkpoint, object=segment["checkpoint_object"] or obj,
                                    semantic_verdict="awaiting_Astra_RGB_review")
                self.pending = suspend(batch.actions[index + 1:])
                break
        else:
            reason = "batch_complete"
        removed = self.ownership.handoff(anchors)
        if removed:
            evidence["stale_grasp_anchors"] = removed
        feedback = dict(kind="execution_feedback", reason=reason, segment_id=segment["id"], evidence=evidence,
                        remaining_segment_ids=[s["id"] for s in self.pending])
        h.log("v3_handoff", queue=queue, feedback=feedback)
        return None, feedback
