"""Shared lightweight constants and exceptions for the DROID backend."""
from __future__ import annotations


class StageFailure(Exception):
    def __init__(self, reason, **info):
        super().__init__(reason)
        self.reason = reason
        self.info = info


class EpisodeStopped(BaseException):
    """Unwind a policy waiting for acknowledgement of its final published action.

    Raised by eval_client.ReHAMInferenceClient when RoboLab ends the episode. Inside the harness it can only come out
    of a robot step (the publish of an action): the official loop stepped the environment with that action before it
    stopped, so the environment has taken one action more than rb.steps counts (rb.steps grows on acknowledgement)."""
