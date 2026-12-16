"""Resolve a world-frame target at segment entry, including the robot's hand calibration."""

import numpy as np

from reham.geometry import rot_err


def envelope(profile, preferred=False):
    if profile == "transit":
        return 1., 3.15
    return (.075, .45) if preferred else (.080, .5)


def relay_accepts(motion, relay, candidate, R0, p0, R, p, limits, index=None):
    """A measured standoff can extend only the axial reach of an absolute contact."""
    return bool(relay is not None and candidate["profile"] == "contact" and candidate["skill"] == "move_to_pose"
                and relay.valid_for(motion, index) and np.linalg.norm(rot_err(R, R0)) <= limits[1] + 1e-9
                and relay.accepts(p, p0))


def resolve_target(motion, candidate, R0, p0):
    quat = candidate.get("quaternion_wxyz")
    R = R0 if quat is None else motion.bridge.site_rotation(quat)
    xyz = candidate.get("xyz_m")
    p = p0 if xyz is None else np.asarray(xyz, float)
    if candidate["skill"] in ("move_relative", "approach"):
        p = p0 + p
    limits = envelope(candidate["profile"])
    valid = (not (candidate.get("anchor_id") and candidate.get("xyz_m") is None)
             and np.linalg.norm(p - p0) <= limits[0] + 1e-9 and np.linalg.norm(rot_err(R, R0)) <= limits[1] + 1e-9)
    return R, p, limits, valid


APPROACH_RANGE_M = (0., .030)


def measured_entry(motion, segment, R, p, *, checkpoint=False):
    """Re-evaluate every successor with its original protocol index at a measured hand pose."""
    entry = dict(status="pending_observation" if checkpoint else "not_applicable",
                 eligible_candidate_indices=[], candidates=[], handoff_gate=None)
    if checkpoint or segment is None:
        return entry
    indices = segment.get("_candidate_indices", range(len(segment["candidates"])))
    for i, candidate in zip(indices, segment["candidates"]):
        missing = candidate.get("_anchor_unavailable_reason")
        unresolved = bool(missing) or (candidate.get("anchor_id") is not None and candidate.get("xyz_m") is None)
        ok = not unresolved and motion.candidate_pose(candidate, R, p) is not None
        reason = "anchor_measurement_unavailable" if unresolved else "target_exceeds_profile_envelope"
        entry["candidates"].append(dict(index=i, envelope_ok=ok, preview_status="not_applicable",
                                        reason=None if ok else (missing or reason)))
        if ok:
            entry["eligible_candidate_indices"].append(i)
    entry["status"] = "executable" if entry["eligible_candidate_indices"] else "infeasible"
    return entry
