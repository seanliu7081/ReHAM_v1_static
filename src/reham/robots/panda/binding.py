"""Calibrated Panda cameras and absolute OSC command interface."""
from reham.agent.session import create_session
from .protocol import calibration
from .servo import PandaServo


def run_agent(h, head, wrist):
    return create_session(h, calibration(h), PandaServo).run((head, wrist))
