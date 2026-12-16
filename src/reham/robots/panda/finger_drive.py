"""Drive limits read only from the gripper's motor model and encoders."""
from copy import copy
import numpy as np


def actuator_bounds(robot, grip, dt):
    """Bracket the encoder pose, native PD command path and residual slide motion."""
    gripper = robot.robot.gripper
    calibration = getattr(robot, '_dyna_slide_calibration', None)
    if calibration is None:
        m = robot.m
        actuators = [m.actuator(name).id for name in gripper.actuators]
        joints = m.actuator_trnid[actuators, 0]
        ctrl = m.actuator_ctrlrange[actuators]
        calibration = (ctrl.mean(axis=1), .5*np.diff(ctrl, axis=1).ravel(),
                       m.jnt_range[joints], m.actuator_gainprm[actuators,0],
                       m.actuator_forcerange[actuators], m.dof_damping[m.jnt_dofadr[joints]],
                       m.body_subtreemass[m.jnt_bodyid[joints]] * np.linalg.norm(m.opt.gravity),
                       float(m.opt.timestep))
        robot._dyna_slide_calibration = calibration
    bias, scale, limits, kp, force, damping, weight, substep = calibration
    q = robot.q()[7:9]
    v = robot.joint_vel()[7:9]
    # Use the same actuator converter as the real gripper on a private copy.
    # Its retained command may still point inward on the first open tick.
    preview = copy(gripper)
    preview.current_action = np.array(gripper.current_action, copy=True)
    controls = [bias+scale*preview.current_action]
    for _ in range(round(dt/substep)):
        controls.append(bias + scale*preview.format_action(np.array([grip])))
    controls = np.asarray(controls)
    control_bounds = np.stack((controls.min(axis=0), controls.max(axis=0)))
    coast = np.stack((np.minimum(v, 0), np.maximum(v, 0))) * dt
    force_low, force_high = force.T
    # A squeezed object may continue pushing both pads outward after an
    # opening command, even while the native PD setpoint is still inward.
    # Bracket a free slide and a slide counterloaded up to its starting drive.
    initial_drive = np.clip(kp * (controls[0] - q), force_low, force_high)
    reaction = np.stack((np.minimum(-initial_drive, 0), np.maximum(-initial_drive, 0)))
    drive = np.clip(kp * (control_bounds - q - coast[::-1]), force_low, force_high) + reaction
    target = control_bounds + reaction / kp
    travel = np.abs(drive) * dt / damping
    driven = np.clip(target - q, -travel, travel)
    # Weight projected along either calibrated prismatic axis bounds the open
    # jaw's free settling during arm motion. Joint limits are soft at reversal.
    settling = weight * dt / damping
    bound = np.clip(q + driven, limits[:, 0], limits[:, 1]) + coast
    return np.minimum(bound[0], q) - settling, np.maximum(bound[1], q) + settling
