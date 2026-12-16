"""Auditable decision budgets. The host and the transport can both impose hard caps."""
from __future__ import annotations

from dataclasses import dataclass
from time import monotonic

from reham.execution.steps import action_steps_left, hardware_fault


def remaining_wall_s(h, *, clock=None):
    """Shortest live host limit, independent of the solver and physical clocks."""
    limits = []
    if getattr(h, "max_wall_s", None):
        limits.append(h.max_wall_s - h.elapsed())
    if getattr(h, "deadline", None) is not None:
        limits.append(h.deadline - (clock or monotonic)())
    return max(0., min(limits)) if limits else None


@dataclass
class EpisodeBudget:
    h: object
    dt_s: float
    expected_wait_s: float = 0.

    @property
    def calls(self):
        return len(self.h.astra.calls)

    @property
    def calls_left(self):
        limits = [v for v in (getattr(self.h.astra, "max_calls", None), getattr(self.h, "cap_calls", None)) if v]
        return max(0, min(limits) - self.calls) if limits else None

    @property
    def wall_left_s(self):
        return remaining_wall_s(self.h)

    @property
    def steps_left(self):
        return action_steps_left(self.h.rb, reserve=getattr(self.h, "terminal_observation_steps", 0))

    def stop(self, *, request=False, review=False):
        if reason := hardware_fault(self.h.rb):
            return reason
        wall = self.wall_left_s
        if wall is not None and wall <= (self.expected_wait_s if review else 0.):
            return "timeout"
        steps = self.steps_left
        if steps is not None and steps <= 0:
            return "step_budget"
        if request and self.calls_left == 0:
            cap = getattr(self.h, "cap_calls", None)
            return "cap_model_calls" if cap and self.calls >= cap else "call_budget"
        return None

    def snapshot(self):
        return dict(calls_used=self.calls, calls_remaining=self.calls_left, wall_remaining_s=self.wall_left_s,
                    steps_remaining=self.steps_left,
                    reserved_terminal_steps=getattr(self.h, "terminal_observation_steps", 0))
