"""Evidence, review budget and physical time are independent."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from reham.agent.budget import EpisodeBudget
from reham.agent.finish import Finish
from reham.agent.policy import DEFAULT_POLICY
from reham.execution.engine import GraspHistory


def setup_session(client=None, evaluator=None, *, dt=.05):
    rb = NS(steps=5, max_steps=400, eef_pose=lambda: (np.eye(3), np.array([0., 0., 1.])))
    h = NS(rb=rb, finished=False, elapsed=lambda: 1., max_wall_s=None, log=Mock(), cap_calls=evaluator,
           astra=NS(calls=[{}], max_calls=client))
    def settle(ticks):
        rb.steps += ticks
        return ticks, None
    motion = NS(gripper_command="open", clear_view_retract=Mock(return_value=None),
                settle_hold=Mock(side_effect=settle))
    return NS(h=h, motion=motion, budget=EpisodeBudget(h, dt), policy=DEFAULT_POLICY, world=NS(dt_s=dt))


@pytest.mark.parametrize("client,evaluator,left", [
    (1, None, 0), (2, 1, 0), (3, 2, 1), (2, 3, 1), (3, None, 2), (None, 3, 2),
    (None, None, None), (0, None, None),
])
@pytest.mark.parametrize("dt", [.05, 1 / 15])
def test_finish_review_honors_both_caps_and_requires_confirmation(client, evaluator, left, dt):
    session = setup_session(client, evaluator, dt=dt)
    finish = Finish()
    assert session.budget.calls_left == left
    status, feedback = finish.decide(session, None, GraspHistory())
    if left == 0:
        assert status == "finish_unconfirmed" and not finish.reviewed
        assert finish.unresolved_reason == ("cap_model_calls" if evaluator == 1 else "call_budget")
        session.motion.settle_hold.assert_not_called()
    else:
        assert finish.reviewed and status is None and feedback["reason"] == "finish_settle_review"
        assert feedback["held_s"] == 2 and len(feedback["checklist"]) == 4
        session.h.astra.calls.append({})
        assert finish.decide(session, None, GraspHistory()) == ("finished", None)
        session.motion.settle_hold.assert_called_once_with(round(2. / dt))


def test_interrupted_settle_returns_evidence_for_review():
    session = setup_session()
    session.motion.settle_hold.side_effect = lambda n: (2, None)
    session.h.rb.hold_refusal = NS(reason="obstacle_clearance")
    status, feedback = Finish().decide(session, None, GraspHistory())
    assert status is None and feedback["settle_interrupted"] == "obstacle_clearance"
    assert feedback["held_steps"] == 2 and not session.h.finished
