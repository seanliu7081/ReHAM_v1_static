"""Admit one OSC command and reconcile its postcheck with the actuator's own step number."""
from dataclasses import dataclass
from reham.execution.steps import StepCommitGate as Admission, hardware_fault, hold_ticks

import numpy as np

from reham.geometry import rot_err, mat_to_rotvec


@dataclass(frozen=True)
class ProposedCommand:
    R: np.ndarray
    p: np.ndarray
    posture: np.ndarray
    grip: float


def gate_for(robot, cm=None):
    gate = getattr(robot, "step_gate", None)
    if gate is None:
        robot.step_gate = gate = StepCommitGate(robot)
    if cm is not None:
        gate.cm = cm
    return gate


def record_actual_step(rb, R, p, ticket):
    """Called only by SimRobot, after env.step advanced and before any observer runs."""
    cmd = ticket["cmd"] if ticket else None
    matched = cmd is not None and all(np.array_equal(sent, allowed) for sent, allowed in
        ((R, cmd.R), (p, cmd.p), (rb.posture, cmd.posture), (rb.grip_cmd, cmd.grip)))
    phase = ticket["phase"] if matched else None
    row = dict(step_id=rb.steps, queue=getattr(rb, "step_queue", None), phase=phase,
               segment_id=getattr(rb, "step_segment_id", None),
               candidate_index=getattr(rb, "step_candidate_index", None),
               cmd_R=np.asarray(R).tolist(), cmd_p=np.asarray(p).tolist(),
               cmd_posture=rb.posture.tolist(), cmd_grip=rb.grip_cmd, policy_name=phase,
               pre_status="ok" if matched else "unguarded",
               post_status="pending" if matched else "unguarded",
               q_pred=ticket["q_pred"].tolist() if matched else None)
    rb.step_audit.append(row)
    if ticket is not None:
        ticket["row"] = row
        if not matched:
            raise RuntimeError("actuator command differs from admitted OSC command")


class StepCommitGate(Admission):
    @staticmethod
    def pose(R, p, posture, grip, bias=None):
        if bias is not None:
            raise ValueError("OSC cannot apply a direct joint bias")
        return ProposedCommand(R, p, posture, grip)

    def _compile(self, cmd):
        grip = self.robot.grip_cmd if cmd.grip is None else cmd.grip
        return ProposedCommand(np.array(cmd.R, float), np.array(cmd.p, float),
                               np.array(cmd.posture, float)[:7], float(np.clip(grip, -1., 1.)))

    @staticmethod
    def _wire(cmd):
        return np.concatenate([cmd.p, mat_to_rotvec(cmd.R), [cmd.grip]])

    def _send(self, cmd, phase):
        self.robot.step(cmd.R, cmd.p, grip=cmd.grip, posture=cmd.posture)

    def restore_posture(self, posture):
        super().restore_posture(posture)
        self.robot.ctrl.update_initial_joints(posture)

    def _predict(self, cmd):
        rb = self.robot
        R, p = rb.eef_pose()
        q = rb.q()
        if self.motion is not None:
            predict = self.motion._contact_predictor(q, cmd.posture)
            return predict(np.r_[cmd.p - p, rot_err(cmd.R, R)])
        if self.cm is None:
            from .body import ControllerModel
            self.cm = ControllerModel(rb.model)
        Q, _ = self.cm.command_trace(q, rb.joint_vel()[:7], R, p, cmd.R, cmd.p, cmd.posture)
        return Q[-1]

    def mark_stopped(self):
        rb = self.robot
        R, p = rb.eef_pose()
        self._stopped_pose = (rb.steps, R.copy(), p.copy(), rb.q()[:7].copy())

    def hold_one(self, phase, *, pre=None, post=None):
        rb = self.robot
        R, p = rb.last_goal
        posture = rb.posture
        # The last actuator input may be a transient deceleration command. Seed
        # the first subsequent hold from the measured stop; after any actual
        # step, last_goal again describes the command that should be held.
        if self._stopped_pose is not None and self._stopped_pose[0] == rb.steps:
            _, R, p, posture = self._stopped_pose
        return self.commit_one(ProposedCommand(R, p, posture, rb.grip_cmd), phase, pre=pre, post=post)


def terminal_settle(h, status):
    """Return the number of evaluator ticks whose measured postcheck passed."""
    rb = h.rb
    rb.step_segment_id = rb.step_candidate_index = None
    passed = 0
    try:
        if fault := hardware_fault(rb):
            h.log("terminal_settle_stop", reason=fault, passed=0, detail={"attempted": False})
            return fault, passed
        gate = gate_for(rb, getattr(h, "cm", None))
        passed, tick = hold_ticks(gate, getattr(h, "terminal_observation_steps", 10))
        if tick is not None:
            h.log("terminal_settle_stop", reason=tick.reason, detail=tick.detail, passed=passed)
            return tick.reason, passed
        return status, passed
    finally:
        h.close_execution()
