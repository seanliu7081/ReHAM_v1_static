"""Joint-PD stiffness and torque observer for correcting the measured wrist load."""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from . import config
# The v8 force observer (droid_sim.DroidSimRobot._update_torque_observers). Mirrored to predict its free-motion
# reading; tests/test_v9_f2.py checks the mirror against the real method.
OBS_EMA_NEW = 0.25  # droid_sim.py:278, weight of the new sample
OBS_RATE_HZ = 15.0  # droid_sim.py:276, qdd_est = (qd1 - qd0) * 15
OBS_QDD_CLIP = 20.0  # droid_sim.py:276, rad/s^2
OBS_LAM = 0.20  # droid_sim.py:295, damping of the wrench least squares


def observer_raw(tau_applied, qd0, qd1, m):
    """droid_sim's per-step observer sample: applied torque minus diagonal inertia times the finite-difference
    acceleration over the control step."""
    qdd = np.clip((np.asarray(qd1, float) - qd0) * OBS_RATE_HZ, -OBS_QDD_CLIP, OBS_QDD_CLIP)
    return np.asarray(tau_applied, float) - np.asarray(m, float) * qdd


def observer_force(J, tau_ema):
    """droid_sim's wrench map: world-frame force (3,) of a joint-torque EMA at the grip-site Jacobian J."""
    J = np.asarray(J, float)
    return np.linalg.solve(J @ J.T + OBS_LAM ** 2 * np.eye(6), J @ tau_ema)[:3]


def k_force(J, u, kp=None, lam=None) -> float:
    """K(q, u) = kp |(J_t J_t^T + lam^2 I3)^-1 u| in N/m: rotation-free stiffness, [C6]_tt^-1 applied to u."""
    P = config.P_CONTACT_LEASH
    kp = P.kp if kp is None else kp
    lam = P.lam if lam is None else lam
    J_t = np.asarray(J, float)[:3]
    C3 = (J_t @ J_t.T + lam ** 2 * np.eye(3)) / kp
    return float(np.linalg.norm(np.linalg.solve(C3, np.asarray(u, float))))


def k_force_6d(J, u, kp=None, lam=None) -> float:
    """Rev 6's 6D-lock K_F(q, u) = |[C6^-1]_tt u| in N/m (diagnostics and M0 comparisons only)."""
    P = config.P_CONTACT_LEASH
    kp = P.kp if kp is None else kp
    lam = P.lam if lam is None else lam
    J = np.asarray(J, float)
    C6 = (J @ J.T + lam ** 2 * np.eye(6)) / kp
    return float(np.linalg.norm(np.linalg.solve(C6, np.r_[np.asarray(u, float), 0.0, 0.0, 0.0])[:3]))


class ObserverBias:
    """The force observer's reading in free motion, predicted by the joint-PD controller model (f_corr: v8's force band
    under F2, and a diagnostic).

    Isaac Lab reports the PD torque computed at the start of the last physics substep (t_s = (n-1)/n * dt for n
    substeps), while the observer subtracts M * qdd averaged over the whole control step. In free motion the two
    differ by a deterministic, pose- and speed-dependent term (about 20-50 N per m/s of hand speed, opposite to the
    motion). Per joint, from the measured start state and the applied target, relative to the equilibrium
    q_act - tau_load / kp as in DroidControllerModel.predict_joint_step:
        b = -kp e(t_s) - kd v(t_s) - m * clip((v(dt) - v0) * 15, +-20)
    The constant load torque is left out: it is already in the segment-entry reading the residual subtracts.
    Effort limits are not modelled (linear, like predict_joint_step).
    """

    def __init__(self, cm, substeps=None):
        n = config.P_CONTACT_LEASH.physics_substeps if substeps is None else int(substeps)
        self.kp, self.kd, self.dt = float(cm.kp_q), float(cm.kd_q), float(cm.dt)
        self.m = np.asarray(cm.rm._eff_inertia, float)[:7]
        t_s = self.dt * (n - 1) / n
        phi_s = np.array([expm(np.array([[0.0, 1.0], [-self.kp / m, -self.kd / m]]) * t_s) for m in self.m])
        phi_1 = np.array([expm(np.array([[0.0, 1.0], [-self.kp / m, -self.kd / m]]) * self.dt) for m in self.m])
        self._phi_s, self._phi_1 = phi_s, phi_1
        self.ema = np.zeros(7)

    def raw(self, q0, qd0, q_act, tau_load=None) -> np.ndarray:
        """Predicted free-motion observer torque (7,) for one step, without the static load term."""
        q_eq = np.asarray(q_act, float)[:7]
        if tau_load is not None:
            q_eq = q_eq - np.asarray(tau_load, float)[:7] / self.kp
        e0 = np.asarray(q0, float)[:7] - q_eq
        v0 = np.asarray(qd0, float)[:7]
        ps, p1 = self._phi_s, self._phi_1
        e_s = ps[:, 0, 0] * e0 + ps[:, 0, 1] * v0
        v_s = ps[:, 1, 0] * e0 + ps[:, 1, 1] * v0
        v_1 = p1[:, 1, 0] * e0 + p1[:, 1, 1] * v0
        return observer_raw(-self.kp * e_s - self.kd * v_s, v0, v_1, self.m)

    def push(self, q0, qd0, q_act, tau_load=None) -> None:
        self.ema = OBS_EMA_NEW * self.raw(q0, qd0, q_act, tau_load) + (1.0 - OBS_EMA_NEW) * self.ema

    def force(self, J) -> np.ndarray:
        """World-frame force (3,) the observer reports for the accumulated free-motion term at Jacobian J."""
        return observer_force(J, self.ema)



def contact_stiffness(q, J, u):
    return k_force(J, u)
