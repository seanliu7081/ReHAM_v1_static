"""Measured reach and rate-dependent tracking error of the droid drive."""
from functools import partial

from reham.execution import levels
from .motion import DT

REACH = 0.94
LADDER, LIMITS, LIMITS_HOLDING = levels.drive_limits(DT, tube0=0.008, tube_k=0.025, tube_w=0.006)
safety_terms = partial(levels.safety_terms, reach=REACH)
