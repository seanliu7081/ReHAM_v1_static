"""Run the policy queue with a deterministic Cartesian plant and scripted decisions."""
from types import SimpleNamespace

import numpy as np

from reham.agent.budget import EpisodeBudget
from reham.agent.loop import run_episode
from reham.agent.policy import DEFAULT_POLICY
from reham.execution.batch import ActionBatch
from reham.execution.ownership import StaticScene
from reham.perception.frames import Frame, FrameSet


def run_rig(h, motion, replies):
    rb, views = h.rb, ("external", "wrist")
    if not hasattr(motion, "bridge") or motion.bridge is None:
        motion.bridge = SimpleNamespace(active_anchors={},
            measured_pose=lambda: [*rb.eef_pose()[1], 1., 0., 0., 0.])
    # The rig provides only Cartesian motion. Visibility and settling are
    # synthetic here. End-to-end admission for settling is tested separately.
    world = StaticScene(h, SimpleNamespace(dt_s=.05, views={v:v for v in views}), motion.bridge.active_anchors)
    motion.clear_view_retract = lambda *args: None
    motion.settle_hold = lambda ticks: (ticks, None)
    h.astra = SimpleNamespace(calls=[])
    h.finished = False
    sequence = None if callable(replies) else iter(replies)

    def capture():
        frames = []
        K = np.array([[18., 0., 8.], [0., 18., 8.], [0., 0., 1.]])
        T = np.eye(4)
        T[2, 3] = -1.
        for name in views:
            frames.append(Frame(name, np.zeros((16, 16, 3), np.uint8), np.full((16, 16), 1.5),
                                K, T, np.zeros((16, 16), bool), rb.steps, rb.q(), dt_s=.05))
        return FrameSet(views, frames)

    def decide(frames, context, captured):
        answer = next(sequence) if sequence is not None else replies(frames, context)
        h.astra.calls.append(context)
        return answer, ActionBatch.parse(answer, frames.step), None

    session = SimpleNamespace(h=h, policy=DEFAULT_POLICY, motion=motion, world=world,
                              protocol=motion.bridge, budget=EpisodeBudget(h, .05),
                              capture=capture, observe=lambda _: None, decide=decide)
    return run_episode(session, capture())
