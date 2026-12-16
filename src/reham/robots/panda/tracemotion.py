"""Operational-space drive geometry, contact detector and measured contact evidence."""

from reham.execution.trace import TraceGeometry, TraceSession
from reham.execution.trace_arm import make_arm_check, make_ik_check
from reham.execution.trace_body import hand_spheres, payload_spheres
from .tactile import MeasuredRobotSweep
from .levels import LADDER, LIMITS, LIMITS_HOLDING, safety_terms


class TraceMotion(TraceSession):
    @staticmethod
    def robot_geometry():
        from .harness import StageFailure
        return TraceGeometry(LADDER, LIMITS, LIMITS_HOLDING, hand_spheres, payload_spheres,
                             make_arm_check, make_ik_check, safety_terms, StageFailure, measured_sweep=MeasuredRobotSweep)
