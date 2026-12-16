"""Panda hand and camera calibration. The model-facing contract lives in reham.agent."""
from reham.agent.protocol import Calibration


def calibration(h):
    model = h.rb.model
    q = h.rb.q()[None]
    rotations, positions = model.fk(q)
    site, _ = model.site_pose(q, rotations, positions)
    hand = rotations[0, model.body_names.index("robot0_right_hand")]
    gripper = dict(hand_to_grip_site_m=[0., 0., .097], approach_axis_hand=[0., 0., 1.],
                   jaw_axis_hand=[0., 1., 0.], pad_full_size_m=[.016, .008, .016],
                   symmetric_pad_midpoint_from_grip_site_hand_m=[0., 0., -.0036],
                   nominal_open_inner_gap_m=.079, nominal_empty_closed_inner_gap_m=0.)
    return Calibration(hand.T @ site[0], gripper, {"external": "agentview", "wrist": "robot0_eye_in_hand"},
                       getattr(h.rb, "dt_s", .05))
