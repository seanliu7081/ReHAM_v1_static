"""Measured axial travel of the Robotiq fingertips as a function of jaw separation."""
from functools import lru_cache

import numpy as np


class TipAdvance:
    """Fingertip advance along the approach axis against the pad gap, from the robot model.

    gaps, tip_x: per finger-joint sample from open to closed (DroidRobotModel.pad_gaps, .tip_max_x: forward-most pad
    vertex along base_link +X = grip-site +Z = approach). advance(gap) = tip_x(gap) - tip_x(open); swept(gap) = the largest
    advance reached while closing from open to gap (the advance peaks at 13.68 mm near 10 mm of gap)."""

    def __init__(self, gaps, tip_x):
        gaps, tip_x = np.asarray(gaps, dtype=float), np.asarray(tip_x, dtype=float)
        adv = tip_x - tip_x[0]
        order = np.argsort(gaps)
        self._g, self._adv, self._swept = gaps[order], adv[order], np.maximum.accumulate(adv)[order]
        self.open_gap, self.closed_gap = float(gaps.max()), float(gaps.min())
        self.max_advance = float(adv.max())

    def advance(self, gap) -> float:
        return float(np.interp(gap, self._g, self._adv))

    def gripper_sweep(self, gap_from, gap_to):
        from reham.execution.payload import GripperSweep
        return GripperSweep.from_curve(gap_from, gap_to, self._g, self._adv)

    def swept(self, gap) -> float:
        return float(np.interp(gap, self._g, self._swept))

    @classmethod
    def of(cls, rm=None) -> "TipAdvance":
        """From a DroidRobotModel (h.rm); the robot asset's own arrays when the model does not carry them."""
        if rm is not None and hasattr(rm, "pad_gaps") and hasattr(rm, "tip_max_x"):
            return cls(rm.pad_gaps, rm.tip_max_x)
        return _asset_tip()


@lru_cache(maxsize=1)
def _asset_tip() -> TipAdvance:
    from .droid_model import DEFAULT_ASSET

    with np.load(str(DEFAULT_ASSET), allow_pickle=False) as z:
        return TipAdvance(z["pad_gaps"], z["tip_max_x"])
