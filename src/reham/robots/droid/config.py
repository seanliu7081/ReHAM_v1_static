"""DROID actuator, sensor and safety calibration in SI units."""
from __future__ import annotations

from dataclasses import dataclass
from reham.execution.close_gate import CloseGateParams
from reham.execution.contact_leash import ApproachParams
from reham.execution.limit_escape import LimitEscapeParams
from reham.execution.self_guard import SelfCollisionEscapeParams
from reham.execution.recovery import ReliefEnvelope


@dataclass(frozen=True)
class SelfClearanceParams:
    qd_max: tuple = (2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61)


@dataclass(frozen=True)
class ContactLeashParams(ApproachParams):
    kp: float = 400.0
    lam: float = .025
    physics_substeps: int = 8


@dataclass(frozen=True)
class ThinAttachParams:
    """Parameters for `thin_attach` (proprioceptive thin-object grasp certification and handover)."""
    thin_gap_m: float = 0.002
    hold_deficit_rad: float = 1.0e-5
    lift_m: float = 0.010
    release_deficit_rad: float = 1.0e-5
    release_readings: int = 5


@dataclass(frozen=True)
class LimitPinEscapeParams(ReliefEnvelope):
    """Parameters for `limit_pin_escape` (F9: PE-12, a pinned-start transit gets a short breakaway grace from
    StepGuard's joint rule; PE-13, a contact segment whose wrist joint is held at its limit by the load gets an inward
    command bias of 30, 60, 90 mrad, previewed against the scene and the arm itself, and a decaying hold after it
    frees). Analysis: analysis/reham_chassis_20261211/design (PLAN.md rev 2 step 3, F9_DESIGN.md 2.2-2.7, DECISIONS.md
    D7, D8, D11). The rationale of each value (measured on the v8 / Stage-2 logs) is in PLAN step 3's params table.

    Effort-limit premise (PLAN O6, physics M1 (e)): RoboLab's DROID config lists effort_limit 12 N*m on J5-J7 with
    kp 400 N*m/rad (30 mrad of offset), yet the logged steady sags of 45-75 mrad show that more torque is delivered
    in this sim. The 60 and 90 mrad levels rely on that; on hardware (Franka J5-J7 12 N*m) the levels must stay at or
    below 12 N*m / kp = 30 mrad."""
    grace_steps: int = 4                  # PE-12 checks of breakaway grace (plan reaches >= 60 mrad by k <= 3 in 18/24)
    grace_start_margin_rad: float = 0.010  # pinned-start set: start margin < 10 mrad (= GUARD joint_margin)
    pin_slack_rad: float = 0.0006         # floor = min(m0, 0) - 0.6 mrad (deepest -0.486 mrad + noise); O1 plan tol
    pinned_rad: float = 0.001             # "at the limit": v8's moving post-step stop and the DLS 1 mrad clip
    wrist_joints: tuple = (5, 6, 7)       # 1-based; compensation capped at 15 mrad only on J5-J7 (6 N*m)
    trigger_margin_rad: float = 0.010     # D7: sags included (8 of T1's 14 J5 stops in 477-553 are sags)
    load_demand_rad: float = 0.002        # evidence: applied target >= 2 mrad inward (a clip-hold applies 1.3 mrad)
    moved_rad: float = 1e-4               # "moved inward": gain > 0.1 mrad (= F5 release floor)
    noise_rad: float = 1e-4               # "does not decrease" tolerance
    intent_tol_rad: float = 0.005         # decline when the command drives j into its limit by > 5 mrad/step
    levels_rad: tuple = (0.030, 0.060, 0.090)  # the user's ladder, one step each (sim premise O6; hardware <= 0.030)
    hold_residual_gain: float = 1.0       # D47 k from F9_DESIGN 2.2's two-state criterion for that integrand: poles
                                          # 0.717 and 1 - 0.283 k; k = 1 is the double root, the smallest k at the
                                          # fastest non-oscillating decay (|lambda| 0.717; k = 0.1 gives 0.972)
    release_bias_rad: float = 0.001       # the hold ends below 1 mrad
    max_episodes: int = 2                 # per segment: bounds the re-pin saw-tooth
    nonmoving_waiver_steps: int = 30      # wait / set_gripper static waiver (gripper_to max_steps)


P_CLOSE_GATE = CloseGateParams()
P_SELF_CLEARANCE = SelfClearanceParams()
P_CONTACT_LEASH = ContactLeashParams()
P_THIN_ATTACH = ThinAttachParams()
P_LIMIT_ESCAPE = LimitEscapeParams()
P_SELF_COLLISION_ESCAPE = SelfCollisionEscapeParams()
P_LIMIT_PIN_ESCAPE = LimitPinEscapeParams()
