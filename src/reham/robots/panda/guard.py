"""Native free-space response and calibrated residual thresholds."""
import numpy as np

from reham.execution.contact_detector import TransitContactDetector
from reham.geometry import rot_err


# Distances in metres, force in newtons, Jacobian difference interval in seconds.
DETECT = {"f_thr": 6.0, "e_min": 0.0005, "strong": 2.0, "hits": 2, "k_sigma": 4.0, "n_free": 4, "win": 8,
          "min_step": 1e-4, "h": 1e-3, "e_push": 1e-4}


class ContactDetector(TransitContactDetector):
    calibration = DETECT

    def _state(self, q, qd, R):
        cm, h = self.cm, self.cfg["h"]
        A, J = cm.coupling(q)
        # Directional Jacobian change along the measured velocity.
        Jh = cm.rm.jacobian((q + h * np.r_[qd, 0., 0.])[None])[0]
        return A, R, J @ qd, (Jh - J) @ qd / h

    def _predict(self, robot, q, p, state, hold):
        A, R, velocity, drift = state
        R_cmd, p_cmd = robot.last_goal
        shift = np.linalg.solve(A, drift) / self.cm.kp
        error, _ = self.cm.predict(A, np.r_[p - p_cmd, -rot_err(R_cmd, R)] - shift, velocity)
        return p_cmd + shift[:3] + error[:3]
