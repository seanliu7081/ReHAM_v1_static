"""Local review refusals do not bar checked terminal observations."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from reham.benchmarks.mujoco.episodes import settle
from reham.execution.steps import TickResult
from reham.offline.terminal import terminal_window
from reham.robots.panda.sim_iface import SimRobot


def _harness():
    rb = SimRobot.__new__(SimRobot)
    rb.steps = 1038
    rb.q = lambda: np.zeros(9)
    rb.joint_vel = lambda: np.zeros(9)
    rb.step_gate = SimpleNamespace(hold_one=Mock())
    events = []
    h = SimpleNamespace(rb=rb, close_execution=Mock(),
                        log=lambda event, **data: events.append(dict(step=rb.steps, event=event, **data)))
    return h, events


def _settle(h, policy_status):
    active = h.rb.steps
    h.log("policy_end", status=policy_status, finished=False)
    reason, passed = settle(h, policy_status)
    h.close_execution.assert_called_once_with()
    return dict(policy_active_steps=active, sim_steps=h.rb.steps, terminal_observation_steps=h.rb.steps-active,
                settle_steps=passed, status=reason, policy_finished=False, success=False)


def test_review_refusal_does_not_veto_new_checked_holds():
    h, events = _harness()
    rb = h.rb

    def review(phase):
        if phase == "review_hold":
            return TickResult(False, False, "obstacle_clearance", {"group": "finger"})
        rb.steps += 1
        return TickResult(True, True, "ok", {})

    rb.step_gate.hold_one.side_effect = review
    assert rb.step_hold(1) == 0 and rb.steps == 1038
    summary = _settle(h, "finish_unconfirmed")
    assert rb.step_gate.hold_one.call_count == 11
    assert terminal_window(summary, events) == (10, 10, False, None)


def test_unresolved_command_bars_terminal_holds():
    h, events = _harness()
    h.rb.step_ledger = SimpleNamespace(pending=object())
    summary = _settle(h, "unreconciled_command")
    h.rb.step_gate.hold_one.assert_not_called()
    assert events[-1]["reason"] == "unreconciled_command"
    assert terminal_window(summary, events, allow_stop=True) == (0, 0, True, None)


@pytest.mark.parametrize("executed", [False, True])
def test_new_settle_refusal_preserves_real_precheck_or_postcheck(executed):
    h, events = _harness()

    def refuse(phase):
        assert phase == "terminal_settle"
        h.rb.steps += int(executed)
        return TickResult(executed, False, "obstacle_clearance", {"group": "finger"})

    h.rb.step_gate.hold_one.side_effect = refuse
    summary = _settle(h, "finish_unconfirmed")
    h.rb.step_gate.hold_one.assert_called_once_with("terminal_settle")
    assert events[-1]["detail"] == {"group": "finger"}
    assert terminal_window(summary, events, allow_stop=True) == (
        int(executed), 0, True, "obstacle_clearance" if executed else None)
