"""DROID trajectory execution at 15 Hz compensated joint targets."""
from __future__ import annotations

from reham.execution.trajectory import TimedExecutor
from reham.execution.steps import StepCommitGate
from .exceptions import StageFailure

import numpy as np


TAU_LEAD = 80.0 / 400.0      # DROID joint-PD kd/kp = 0.20 s
DT = 1.0 / 15.0


class PositionGate(StepCommitGate):
    """Position-only transport with an ideal, known joint response."""
    def joints(self, target, posture, grip):
        return np.asarray(target, float), np.asarray(posture, float)

    @staticmethod
    def _wire(cmd):
        return np.r_[cmd[0], cmd[1]]

    def _predict(self, cmd):
        return cmd[1]

    def _send(self, cmd, phase):
        self.robot.step_joints(cmd[0], posture=cmd[1])

    def mark_stopped(self):
        pass


class Executor(TimedExecutor):
    stage_failure = StageFailure
    loaded_settle_speed = .35  # rad/s instantaneous, subject to measured 0.2 s stability

    def _controller(self):
        from .droid_model import DroidControllerModel
        return DroidControllerModel(self.rm)

    def _gate(self, cm):
        if not hasattr(self.robot, "_step_action"):
            return PositionGate(self.robot)
        from .droid_sim import gate_for
        return gate_for(self.robot, cm)

    def _trajectory_preview(self, cm, cmd):
        if not hasattr(cmd, "action"):
            return None, None
        q = self.robot.q()
        return self._brake_trace(cm, q, self.robot.joint_vel()[:7], cmd)

    @staticmethod
    def _waypoint(gate, cm, grip, q0, q1, dt, qdd, R, p, v):
        target = cm.joint_feedforward(.5 * (q0 + q1), (q1 - q0) / dt, qdd)
        return gate.joints(target, q1, grip)

    @staticmethod
    def _goal(gate, R, p, q, grip):
        return gate.joints(q, q, grip)

    def _brake_trace(self, cm, q, v, cmd):
        """Integrate the same applied PD equilibrium as predict_joint_step at most 2 ms apart."""
        from scipy.linalg import expm
        n = int(np.ceil(cm.dt / self.robot.guard_resolution_s))
        inertia = np.asarray(cm.rm._eff_inertia, float)
        key = (n, cm.dt, cm.kp_q, cm.kd_q, tuple(inertia))
        if getattr(self, "_transition_key", None) != key:
            self._transition = np.stack([
                expm(np.array([[0., 1.], [-cm.kp_q / m, -cm.kd_q / m]]) * (cm.dt / n))
                for m in inertia])
            self._transition_key = key
        eq = cmd.action[:7].astype(float) - cmd.load / cm.kp_q
        states = np.empty((n + 1, 7, 2))
        states[0] = np.column_stack((q[:7] - eq, v))
        for i in range(n):
            states[i + 1] = np.einsum("ijk,ik->ij", self._transition, states[i])
        # No clipping: crossing a stop within the hold must reject this proposal.
        return states[:, :, 0] + eq, states[:, :, 1]
