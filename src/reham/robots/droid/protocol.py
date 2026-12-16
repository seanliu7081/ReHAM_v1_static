"""Hand and sensor calibration for the articulated parallel gripper."""
import numpy as np

from reham.agent.protocol import Calibration


# Fixed hand->site rotation matching Panda V3 convention:
# hand +Z = approach axis (+Z_site), hand +Y = jaw opening axis (+X_site), hand +X = -pad_width (-Y_site)
HAND_TO_SITE = np.array(
    [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=float,
)


def calibration(h):
    gripper = {
        "flange_to_open_grip_site_m": [0.0, 0.0, 0.1301],
        "approach_axis_hand": [0.0, 0.0, 1.0],
        "jaw_axis_hand": [0.0, 1.0, 0.0],
        "pad_full_size_m": [0.022, 0.006, 0.038],
        "nominal_open_inner_gap_m": 0.0847,
        "nominal_empty_closed_inner_gap_m": 0.00155,
        "open_tip_ahead_of_grip_site_m": 0.0190,
        "closed_pad_midpoint_shift_along_approach_m": 0.0135,
        "max_tip_ahead_of_grip_site_during_closing_m": 0.0327,
    }
    return Calibration(HAND_TO_SITE.copy(), gripper,
                       {v: v for v in ("external_left", "external_right", "wrist")},
                       getattr(h.rb, "dt_s", 1. / 15.))
