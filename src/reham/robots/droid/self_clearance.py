"""Calibrated joint-speed limits for retiming."""
from . import config


def trace_limits(limits):
    """Add the DROID joint-speed limits to the TRACE retiming request."""
    return {**limits, "qd_max": tuple(float(x) for x in config.P_SELF_CLEARANCE.qd_max)}
