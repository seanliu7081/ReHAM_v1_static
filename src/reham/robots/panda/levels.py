"""Measured reach and rate-dependent tracking error of the panda drive."""
from functools import partial

from reham.execution import levels
from .motion import DT

REACH = 0.855
LADDER, LIMITS, LIMITS_HOLDING = levels.drive_limits(DT, tube0=0.004, tube_k=0.022, tube_w=0.003)
safety_terms = partial(levels.safety_terms, reach=REACH)
