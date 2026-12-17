"""Evidence and budgets for one tentative finish and at most one semantic review."""
from __future__ import annotations

from dataclasses import dataclass
import math
from reham.execution.review import REVIEW
from reham.execution.steps import acknowledged_steps


def checklist(params=REVIEW):
    return (
        "Recount distinct items matching the requested category and attributes. Check the requested number "
        "or all matching items as instructed. Include earlier sightings and flag any unverified placements.",
        f"Use the latest views. An empty open hand below {params.retract_low_m:.2f} m above the table or within "
        f"{params.retract_near_m:.2f} m of a surface may have risen up to {params.retract_m:.2f} m for visibility.",
        "Check stable seating, release and gripper clearance. For placement on a surface, verify direct support. "
        "Look for objects caught on a rim, leaning on a wall, overhanging an edge or resting on an unrelated item.",
        f"Only for a lifted end state, check that the object's lowest point is at least {params.lift_clear_m:.2f} m "
        "above its former support. Reported heights are relative to the table. A hidden underside can be lower.",
    )


def review_evidence(motion, last_open):
    evidence = {}
    if motion.gripper_command == "close":
        evidence["held_heights_above_table_m"] = motion.held_heights()
        if motion.holds_object():
            evidence["held_object_lowest_z_above_table_m"] = motion.held_object_lowest()
    if last_open is not None and not last_open["ok"]:
        evidence["last_release"] = dict(reason=last_open["reason"], note="The opening did not settle.")
    return evidence


@dataclass
class Finish:
    """Controller C's single settled RGB review, reset after a corrective action."""
    reviewed: bool = False
    unresolved_reason: str | None = None

    def committed(self, action, result, rb):
        if action["skill"] != "wait" and acknowledged_steps(rb, rb.steps - result.get("actions", 0)):
            self.reviewed = False
            self.unresolved_reason = None

    def _end(self, h, reason, **detail):
        self.unresolved_reason = reason
        h.finished = False
        h.log("finish_unconfirmed", reason=reason, **detail)
        return "finish_unconfirmed", None

    def decide(self, session, frames, grasp):
        h, motion, budget = session.h, session.motion, session.budget
        rb = h.rb
        if self.reviewed:
            h.finished = True
            return "finished", None
        if reason := budget.stop(request=True, review=True):
            return self._end(h, reason)
        rb.step_phase = "review_hold"
        remaining = budget.steps_left
        retract = motion.clear_view_retract(math.inf if remaining is None else remaining, grasp.release_settled)
        if reason := budget.stop():
            return self._end(h, reason)
        dt = session.world.dt_s
        ticks = math.ceil(session.policy.review_settle_s / dt - 1.e-9)
        if budget.steps_left is not None:
            ticks = min(ticks, budget.steps_left)
        held, lost = motion.settle_hold(ticks)
        if reason := budget.stop():
            return self._end(h, reason, held_steps=held)
        feedback = dict(kind="execution_feedback", reason="finish_settle_review", held_steps=held,
                        held_s=round(held * dt, 4), checklist=list(checklist()))
        if held < ticks:
            refusal = getattr(rb, "hold_refusal", None)
            feedback["settle_interrupted"] = getattr(refusal, "reason", "hold_interrupted")
        if retract:
            feedback["clear_view_retract"] = retract
        if lost:
            feedback["thin_grip_lost_during_hold"] = lost
        self.reviewed = True
        return None, feedback
