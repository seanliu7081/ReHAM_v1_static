"""Execute Astra's world-frame fragments with measured RGB-D, TRACE and compliant OSC."""
from reham.execution.recovery import ReliefProposal, ReliefEnvelope, check_relief
from reham.execution.limit_pin import margins
from reham.execution.self_guard import SelfCollisionEscapeParams
from reham.execution.servo import ContactDrive, ServoPolicy
from reham.execution.limit_escape import LimitEscapeParams
from reham.execution.contact_leash import ApproachParams

import numpy as np

from .step_gate import ProposedCommand, gate_for

from reham.geometry import rot_err
from .harness import StageFailure
from .levels import LADDER
from .arm_stroke import ArmStrokeCheck


class PandaServo(ServoPolicy):
    transit_failure = StageFailure
    trace_ladder = LADDER
    # MuJoCo provides signed mesh distances, without the sampling slack required by a point model.
    self_calibration = SelfCollisionEscapeParams(band_m=-.0005, zone_m=.0015, floor_m=0.,
                                                fine_slack_m=0., resid_joints=())
    # Same one-second hold horizon, sampled against the 20 Hz OSC and its signed self metric.
    pin_calibration = ReliefEnvelope(settle_steps=20, settle_samples=(7, 20),
                                     self_band_m=.0015, self_tol_m=.0001)
    # OSC has no direct joint offset. Its impedance maps a measured displacement to a force.
    limit_calibration = LimitEscapeParams(inward_bias_rad=0.)
    approach_calibration = ApproachParams(L_cap_m=.005, L_floor_m=.005, L_contact_cap_m=.009,
                                          tau_lead_s=2 / np.sqrt(150.), F_steady_N=18.)
    direction_damping = .03
    stall_history = 18
    gap_tolerance_m = .0006
    thin_lift_m = .012
    empty_stop_readings = 5
    control_period_s = 1. / 20.

    def __init__(self, harness, bridge):
        super().__init__(harness, bridge)
        self.self_guard = ArmStrokeCheck(harness)

    def _off_stop(self, gap):
        geom = getattr(self.h, "gripper_geom", None)
        if not geom or "pad_inner_open" not in geom or gap > .002:
            return False
        # Two prismatic slides span 40 mm per finger from calibrated open to closed.
        stop_gap = 2. * (geom["pad_inner_open"] - .04)
        return gap - stop_gap > self.gap_tolerance_m

    def _at_stop(self, gap):
        return gap <= .002 and not self._off_stop(gap)

    def _contact_predictor(self, q, posture):
        cm = self.h.cm
        cached = getattr(self, "_coupling_cache", None)
        A, J = cached[1] if (cached is not None and np.array_equal(cached[0], q)) else cm.coupling(q)
        qd = self.rb.joint_vel()[:7]
        # The mass-weighted inverse and its complementary projector match the OSC.
        MinvJT = np.linalg.solve(cm.rm.mass_matrix(q), J.T)
        inverse = MinvJT @ np.linalg.pinv(J @ MinvJT, hermitian=True)
        null = np.eye(7) - inverse @ J
        # Exact displacement of the critically damped posture loop over a held command.
        wdt = np.sqrt(cm.kp_null) * cm.dt
        decay = np.exp(-wdt)
        null_step = (1 - (1 + wdt) * decay) * (posture - q[:7]) + cm.dt * decay * qd

        def predict(displacement):
            error, _ = cm.predict(A, -displacement, J @ qd)
            return q[:7] + inverse @ (displacement + error) + null @ null_step
        predict.posture_gain = (1 - (1 + wdt) * decay) * null
        return predict

    def propose_limit_relief(self, state, intent, joint, level):
        """Scale only redundant OSC posture displacement. The task-space goal is fixed."""
        q = np.asarray(state, float)
        limits = self.h.rm.limits[:7]
        if joint not in range(7) or not 0. < level <= 1.:
            return ReliefProposal("unsupported_relief")
        if not np.array_equal(q[:7], self.rb.q()[:7]):
            return ReliefProposal("stale_state")
        if getattr(intent, "bias", None) is not None:
            return ReliefProposal("unsupported_joint_bias")
        R, p = self.rb.eef_pose()
        delta = np.r_[intent.p - p, rot_err(intent.R, R)]
        base = np.asarray(intent.posture)[:7]
        model = self._contact_predictor(q, base)
        zero = model(np.zeros(6))
        brake = (margins(q, limits) < .04) | (margins(zero, limits) < .015)
        if not brake[joint]:
            return ReliefProposal("outside_relief_band")
        if not hasattr(model, "posture_gain"):
            return ReliefProposal("unmeasured_posture_gain")
        desired = self._brake_posture(q[:7], limits, base, brake, model, zero,
                                      moving=getattr(intent, "moving", True))
        posture = base + level * (desired - base)
        cmd = ProposedCommand(intent.R, intent.p, posture, intent.grip)
        trial = self._contact_predictor(q, posture)(delta)
        return check_relief(q, limits, joint, cmd, model(delta), trial)

    def _sweep_endpoint(self, command):
        return .04 if command == "open" else 0.

    def _contact_guard(self):
        return getattr(self, "self_guard", None)

    def _contact_stiffness(self, q, J, direction):
        linear = J[:3]
        inverse_inertia = linear @ np.linalg.solve(self.h.rm.mass_matrix(q), linear.T)
        return self.h.cm.kp * np.linalg.norm(np.linalg.solve(inverse_inertia, direction))

    def _contact_drive(self):
        return ContactDrive(gate=gate_for(self.rb, self.h.cm), posture_level=1.,
                            approach=self.approach_calibration, stiffness=self._contact_stiffness)

    def _pin_settle(self, q_full, Rc, pc, posture, bias, P):
        """Recompute the OSC coupling and null-space gain at each predicted control tick."""
        if bias is not None:
            raise ValueError("OSC cannot accept direct joint offsets")
        q = np.asarray(q_full, float).copy()
        velocity = np.asarray(self.rb.joint_vel()[:7], float)
        held = []
        for tick in range(1, P.settle_steps + 1):
            rotations, positions = self.h.rm.site_pose(q[None])
            try:
                Q, V = self.h.cm.command_trace(q, velocity, rotations[0], positions[0], Rc, pc, posture)
            except np.linalg.LinAlgError:
                return []
            if not np.isfinite(Q).all() or not np.isfinite(V).all():
                return []
            q[:7], velocity = Q[-1], V[-1]
            if tick in P.settle_samples:
                held.append(q[:7].copy())
        return held

    settled_response = (6, 4, .072, .0005)

    def _slide_positions(self):
        # The native right slide is measured along the opposite axis.
        return np.asarray(self.rb.q()[7:9], float) * np.array([1., -1.])
