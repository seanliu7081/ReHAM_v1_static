"""One measured endpoint, its optional approach allowance and its validity domain."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from reham.geometry import rot_err
from .levels import GOAL_TOL


@dataclass(frozen=True)
class StandoffRelayParams:
    """Parameters for `standoff_relay` (bounded axial contact relay after a certified TRACE standoff)."""
    max_span_m: float = 0.08
    eps_relay_m: float = 0.005


RELAY = StandoffRelayParams()
ARRIVAL_TOL = (.002, .04)


@dataclass(frozen=True)
class Handoff:
    nominal_p: np.ndarray
    approach: np.ndarray
    standoff_m: float
    R: np.ndarray | None = None
    carried: int = 0
    eligible: tuple[int, ...] | None = None

    def valid_for(self, motion, index=None):
        return self.standoff_m > 0. and (index is None or self.eligible is None or index in self.eligible)

    @classmethod
    def after_transit(cls, end, standoff_m):
        if end is None or end.approach is None or not standoff_m or standoff_m <= 0.:
            return None
        axis = np.asarray(end.approach, float)
        length = np.linalg.norm(axis)
        return cls(np.array(end.p), axis/length, float(standoff_m), getattr(end, "R", None)) if length > 0 else None

    @property
    def standoff_p(self):
        return self.nominal_p - self.standoff_m*self.approach

    def stays(self, R, p, tol=ARRIVAL_TOL):
        """(kept, position error m, rotation error rad) of the measured hand pose (R, p) against the certified standoff
        pose, after a segment that did not move the hand: kept when both are within v8's arrival tolerance (as
        free_arrived: <= 2 mm and <= 0.04 rad). A relay without the end's orientation is not kept."""
        position_error = float(np.linalg.norm(np.asarray(p, dtype=float) - self.standoff_p))
        rotation_error = None if self.R is None else float(np.linalg.norm(rot_err(self.R, np.asarray(R, dtype=float))))
        kept = rotation_error is not None and position_error <= tol[0] and rotation_error <= tol[1]
        return kept, position_error, rotation_error

    def carried_on(self):
        """The same relay, passed through one more segment that did not move the hand."""
        # Successor indices belong to one segment. A later segment must
        # re-evaluate its own candidates against the same measured pose.
        return replace(self, carried=self.carried + 1, eligible=None)

    def offset(self, p0):
        """(axial, lateral) offset of the measured start p0 from the nominal end; axial is along +approach, so a
        standoff arrival has axial ~ -standoff_m."""
        d = np.asarray(p0, dtype=float) - self.nominal_p
        axial = float(d @ self.approach)
        return axial, float(np.linalg.norm(d - axial * self.approach))

    def accepts(self, p, p0, params=RELAY, lateral_tol=GOAL_TOL[0]) -> bool:
        """Translation part of the contact envelope for target p from the measured start p0 (the 0.5 rad rotation
        check stays the caller's, unchanged from v8). The 1e-9 slack on the distance bounds matches v8's envelope
        test."""
        p, p0 = np.asarray(p, dtype=float), np.asarray(p0, dtype=float)
        axial, lateral = self.offset(p0)
        return bool(
            np.linalg.norm(p - self.nominal_p) <= params.max_span_m + 1e-9
            and np.linalg.norm(p - p0) <= params.max_span_m + self.standoff_m + params.eps_relay_m + 1e-9
            and axial <= 0.0
            and lateral <= lateral_tol + 1e-9
        )

    def verdict(self, p, p0, params=RELAY, lateral_tol=GOAL_TOL[0]) -> dict:
        """The four checks of accepts() one by one, for the v9_f3_relay log (same comparisons; accepted ==
        accepts(p, p0))."""
        p, p0 = np.asarray(p, dtype=float), np.asarray(p0, dtype=float)
        axial, lateral = self.offset(p0)
        span_nominal, span_total = float(np.linalg.norm(p - self.nominal_p)), float(np.linalg.norm(p - p0))
        checks = {"span_nominal_ok": span_nominal <= params.max_span_m + 1e-9,
                  "span_total_ok": span_total <= params.max_span_m + self.standoff_m + params.eps_relay_m + 1e-9,
                  "axial_ok": axial <= 0.0, "lateral_ok": lateral <= lateral_tol + 1e-9}
        return {"span_nominal_m": round(span_nominal, 5), "span_total_m": round(span_total, 5),
                "axial_m": round(axial, 5), "lateral_m": round(lateral, 5),
                **{k: bool(v) for k, v in checks.items()}, "accepted": bool(all(checks.values()))}

    def describe(self, p0) -> dict:
        """Log fields (events.jsonl only)."""
        axial, lateral = self.offset(p0)
        return {"nominal_xyz_m": self.nominal_p.tolist(), "standoff_m": self.standoff_m,
                "start_axial_m": round(axial, 5), "start_lateral_m": round(lateral, 5)}
