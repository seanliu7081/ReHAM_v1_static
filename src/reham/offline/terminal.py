"""Reconcile MuJoCo host holds with the policy endpoint and measured postchecks."""
from __future__ import annotations

from typing import NamedTuple


class TerminalWindow(NamedTuple):
    executed: int
    passed: int
    stopped: bool
    failed_post: str | None


def terminal_window(summary, events, *, expected=10, allow_stop=False, previous=False):
    """A precheck failure costs zero ticks. A failed postcheck costs one but cannot count."""
    total = summary["sim_steps"]
    passed = summary["settle_steps"]
    key = "end" if previous else "policy_end"
    endpoints = [r for r in events if r["event"] == key]
    if len(endpoints) != 1:
        raise ValueError(f"expected one {key} before host settling")
    endpoint = endpoints[0]
    active = endpoint["step"]
    ticks = total - active
    if (not 0 <= active <= total or not 0 <= passed <= ticks <= expected
            or ticks - passed > 1 or summary["policy_finished"] != (endpoint["status"] == "finished")):
        raise ValueError("inconsistent policy endpoint or terminal counts")
    if not previous and (summary["policy_active_steps"] != active or summary["terminal_observation_steps"] != ticks
                         or endpoint["finished"] != summary["policy_finished"]):
        raise ValueError("inconsistent reported terminal window")
    stops = [i for i, r in enumerate(events) if r["event"] == "terminal_settle_stop"]
    status = summary["status"]
    uninterrupted = not stops and status == endpoint["status"]
    if uninterrupted and passed == ticks == expected:
        return TerminalWindow(ticks, passed, False, None)
    # LIBERO keeps its first independent goal hit even when later holding is refused.
    if not allow_stop:
        raise ValueError("missing, inconsistent or unexpected terminal refusal")
    if (len(stops) != 1 or passed == expected or not status
            or status in ("finished", "ok", "interrupted", "unguarded", "pending")):
        raise ValueError("missing, inconsistent or unexpected terminal refusal")
    stop = events[stops[0]]
    if (stops[0] <= events.index(endpoint) or stop["step"] != total
            or stop["passed"] != passed or stop["reason"] != status):
        raise ValueError("terminal refusal does not reconcile with host or policy")
    return TerminalWindow(ticks, passed, True, status if ticks != passed else None)
