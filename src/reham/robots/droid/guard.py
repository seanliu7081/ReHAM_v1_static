"""Native free-space response and calibrated residual thresholds."""
import numpy as np

from reham.execution.contact_detector import TransitContactDetector


# Distances in metres, force in newtons.
DETECT = {"f_thr": 8.0, "e_min": 0.0022, "strong": 2.2, "hits": 3, "k_sigma": 4.5, "n_free": 4, "win": 8,
          "min_step": 3e-4, "e_push": 8e-4}


class ContactDetector(TransitContactDetector):
    calibration = DETECT

    @staticmethod
    def _state(q, qd, R):
        return qd.copy()

    def _predict(self, robot, q, p, velocity, hold):
        # Use the compensated, saturated actuator target and the physical load
        # on this tick. A pinned-start joint may stay at its measured stop.
        q_pred, _ = self.cm.predict_joint_step(q, velocity, np.asarray(robot.last_q_applied, float)[:7],
                                                robot.last_tau_load)
        if hold is not None:
            q_pred = np.where(hold, q, q_pred)
        _, position = self.cm.rm.site_pose(self.cm.rm.full_q(q_pred[None, :]))
        return position[0]
