"""Distance to the measured linkage stop in the driver's native radians."""
from __future__ import annotations

import numpy as np

from . import config


def deficit(opening, rm):
    """Finger-joint distance (rad) from its closed stop for a measured pad opening (0 at or below the empty gap)."""
    theta = np.interp(float(opening), rm.pad_gaps[::-1], rm.pad_thetas[::-1])
    return float(rm.theta_max - theta)


def off_stop(opening, rm, prm=None):
    """A thin-class reading (opening <= thin_gap_m) with the finger at least hold_deficit_rad off its stop."""
    prm = config.P_THIN_ATTACH if prm is None else prm
    return float(opening) <= prm.thin_gap_m and deficit(opening, rm) >= prm.hold_deficit_rad


def at_stop(opening, rm, prm=None):
    """The finger is back at its closed stop: nothing squeezed between the pads."""
    prm = config.P_THIN_ATTACH if prm is None else prm
    return deficit(opening, rm) < prm.release_deficit_rad
