"""Robot bodies and the controller model behind the TRACE contract (DESIGN §3.3).

TRACE knows no robot: the harness hands it collision spheres rigid in the grip-site frame (hand, link 7, payload)
and answers its arm check by rolling the controller's own redundancy resolution along the path, so the arm is
checked where the absolute-pose OSC will actually put it.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm
from reham.geometry import rot_err
from reham.execution.trace_arm import ARM

ROLLOUT = {"lam": 0.03, "null_gain": 0.3, "stride": 8, "key_iters": 2, "iters": 4, "limit_margin": 0.02}


class ControllerModel:
    """Model of the absolute-pose OSC (robosuite OSC_POSE, position and orientation uncoupled). Per substep it applies
    tau = J_p^T L_p f + J_o^T L_o m + null space + bias, f = kp e_p - kd v, m = kp e_o - kd w, kd = 2 damping sqrt(kp),
    so the grip site closes x'' = A (kp e - kd x') with A = Lambda^-1 blockdiag(L_p, L_o), Lambda = (J M^-1 J^T)^-1,
    and L_p, L_o the inverses of its diagonal blocks. A is not the identity: on the Panda (large rotor armature) its
    eigenvalues span about 0.2-1.8, a slow, lightly damped position/orientation mode that a per-axis lead command
    excites (1 cm off the path at the end of a 20 cm radial move, measured). `predict` is the exact one-step
    discretization with the command held (the contact detector's prediction; its error is the contact signal),
    `command` its inverse along a timed path (the executor's feedforward), `rollout` the redundancy resolution."""

    def __init__(self, rm, kp=150.0, damping=1.0, dt=0.05, cfg=ROLLOUT, kp_null=10.0):
        self.rm, self.kp, self.dt, self.cfg = rm, kp, dt, cfg
        self.lam = float(cfg["lam"])
        self.kd = 2.0 * damping * np.sqrt(kp)
        # robosuite's OSC null-space posture loop: tau_null = N^T M (kp_null (q_post - q) - 2 sqrt(kp_null) q')
        self.kp_null, self.kd_null = kp_null, 2.0 * np.sqrt(kp_null)
        lim = rm.limits[:7]
        self.lo, self.hi = lim[:, 0] + cfg["limit_margin"], lim[:, 1] - cfg["limit_margin"]
        from reham.execution.trace_rollout import prepare_rollout
        self._fused_rollout = prepare_rollout(self, ARM)

    def calibration_values(self):
        return dict(dt_s=self.dt, kp=self.kp, kd=self.kd, kp_null=self.kp_null, kd_null=self.kd_null,
                    limits=(self.lo, self.hi), damping=self.lam, rollout=self.cfg)

    def coupling(self, q):
        """A (6,6) and the grip-site Jacobian (6,7) at the robot configuration q (9,)."""
        J = self.rm.jacobian(np.asarray(q, float)[None])[0]
        Li = J @ np.linalg.solve(self.rm.mass_matrix(q), J.T)
        B = np.zeros((6, 6))
        B[:3, :3], B[3:, 3:] = np.linalg.inv(Li[:3, :3]), np.linalg.inv(Li[3:, 3:])
        return Li @ B, J

    def predict(self, A, e, v):
        """(e, v) one control step later under a held command: e = pose minus command (position, rotation vector) and
        v = (linear, angular) velocity, both (6,)."""
        F = np.block([[np.zeros((6, 6)), np.eye(6)], [-self.kp * A, -self.kd * A]])
        z = expm(F * self.dt) @ np.r_[e, v]
        return z[:6], z[6:]

    def command_trace(self, q, qd, R_now, p_now, R_cmd, p_cmd, posture):
        """Predict Q and Qdot at 2 ms intervals for this exact held OSC command.

        Freeze the grip-site Jacobian and joint inertia for one control period, including
        the mass-weighted null-space posture loop. No joint-limit clipping: crossings must
        remain visible to the caller.
        """
        A, J = self.coupling(q)
        inverse_mass_jt = np.linalg.solve(self.rm.mass_matrix(q), J.T)
        inverse = inverse_mass_jt @ np.linalg.pinv(J @ inverse_mass_jt, hermitian=True)
        task = inverse @ A
        null = np.eye(7) - inverse @ J
        displacement = np.r_[p_cmd - p_now, rot_err(R_cmd, R_now)]
        q0 = np.asarray(q)[:7]
        count = max(1, int(np.ceil(self.dt / .002)))
        dt = self.dt / count
        Q = np.empty((count + 1, 7))
        V = np.empty_like(Q)
        Q[0], V[0] = q0, np.asarray(qd)[:7]
        # Constant matrices of the local, coupled joint-space controller.
        stiffness = self.kp * (task @ J) + self.kp_null * null
        damping = self.kd * (task @ J) + self.kd_null * null
        drive = self.kp * (task @ displacement) + self.kp_null * (null @ (posture - q0))
        for i in range(count):
            acceleration = drive - stiffness @ (Q[i] - q0) - damping @ V[i]
            V[i + 1] = V[i] + dt * acceleration
            Q[i + 1] = Q[i] + .5 * dt * (V[i] + V[i + 1])
        return Q, V

    def posture(self, q, qd, qdd):
        """Posture command whose null-space loop tracks q(t): q + (q'' + kd_null q') / kp_null, the loop's inverse.
        Commanding q itself leaves the elbow ~kd_null/kp_null = 0.63 s behind the rolled-out arm the certificate checked."""
        return q + (qdd + self.kd_null * qd) / self.kp_null

    def command(self, A, J, v, qdd):
        """Pose offset (6,) of the command held over one step of a path, from the path's velocity v (6,) and joint
        acceleration qdd (7,) at the step's middle: (A^-1 J qdd + kd v) / kp, the closed loop's inverse (J qdd is the
        site acceleration the joint torques must produce; the per-axis lead x(t + kd/kp) is its decoupled first-order
        part)."""
        return (np.linalg.solve(A, J @ qdd) + self.kd * v) / self.kp

    def _dls(self, Q, R, P, Qref, lo, hi):
        """One damped least-squares step per row toward (R, P), with null-space attraction to Qref."""
        rm, c = self.rm, self.cfg
        qf = rm.full_q(Q)
        Rb, Pb = rm.fk(qf)
        Rs, ps = rm.site_pose(qf, Rb, Pb)
        ep, er = P - ps, rot_err(R, Rs)
        # bounded steps, as CP-5's IK: a far target must not throw the linearization away
        ep = ep * np.minimum(1.0, 0.08 / np.maximum(np.linalg.norm(ep, axis=1, keepdims=True), 1e-9))
        er = er * np.minimum(1.0, 0.4 / np.maximum(np.linalg.norm(er, axis=1, keepdims=True), 1e-9))
        J = rm.jacobian(qf, Rb, Pb)
        Jp = np.swapaxes(J, 1, 2) @ np.linalg.inv(J @ np.swapaxes(J, 1, 2) + c["lam"] ** 2 * np.eye(6))
        dq = (Jp @ np.concatenate([ep, er], 1)[..., None])[..., 0]
        dq += ((np.eye(7) - Jp @ J) @ (c["null_gain"] * (Qref - Q))[..., None])[..., 0]
        return np.clip(Q + dq, lo, hi)

    def rollout(self, q0, R, p, q_ref, *, reference=False):
        """Joint configurations the controller reaches along the pose path: DLS warm-started from the previous
        configuration (sequentially on every stride-th sample, which keeps the branch), interpolated between them
        and refined together. Returns (q (N,7), err_p (N,), err_r (N,))."""
        c, N = self.cfg, len(p)
        keys = np.unique(np.r_[np.arange(0, N, c["stride"]), N - 1])
        q0_7 = np.asarray(q0, float)[:7]
        lim = self.rm.limits[:7]
        lo = np.minimum(self.lo, np.maximum(lim[:, 0] + 0.001, q0_7 - 1e-4))
        hi = np.maximum(self.hi, np.minimum(lim[:, 1] - 0.001, q0_7 + 1e-4))
        if not reference and getattr(self, "_fused_rollout", None) is not None:
            fused = self._fused_rollout(q0_7, R, p, q_ref, keys, lo, hi)
            if fused is not None:
                return fused
        q = np.clip(q0_7, lo, hi)[None]
        Qk = []
        for k in keys:
            for _ in range(c["key_iters"]):
                q = self._dls(q, R[k:k + 1], p[k:k + 1], q_ref[k:k + 1], lo, hi)
            Qk.append(q[0])
        Qk = np.array(Qk)
        Q = np.stack([np.interp(np.arange(N), keys, Qk[:, j]) for j in range(7)], 1)
        for _ in range(c["iters"]):
            Q = self._dls(Q, R, p, q_ref, lo, hi)
        Rs, ps = self.rm.site_pose(self.rm.full_q(Q))
        return Q, np.linalg.norm(p - ps, axis=1), np.linalg.norm(rot_err(R, Rs), axis=1)
