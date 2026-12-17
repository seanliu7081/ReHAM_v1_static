"""Policy-side RoboLab DROID interface: the ONLY object the harness uses to touch the simulator.

Allowed run-time inputs (strictly real-robot-equivalent):
  * Calibrated upright RGB-D images from over_shoulder_left_camera ("external_left"),
    over_shoulder_right_camera ("external_right"), and wrist_cam ("wrist");
  * Robot-only silhouette mask computed from DroidRobotModel's own USD meshes at the
    measured joint state + depth consistency (never scene segmentation);
  * Measured arm/gripper joint positions, velocities, and applied joint torques.

Task predicates, object ground-truth poses, contact sensors, and subtask scores are NEVER
read here; the benchmark evaluation runner owns those strictly for scoring and logging.
"""
from __future__ import annotations

from collections import deque
from reham.perception.frames import Frame as CalibratedFrame
from dataclasses import dataclass
from reham.execution.finger import FingerHold
from reham.execution.steps import issue_step, StepLedger, StepCommitGate, hold_ticks
from .exceptions import StageFailure

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import torch

from .droid_model import JOINT_STIFFNESS, LOAD_TORQUE_LIMIT, DroidRobotModel, _sample_triangles, _voxel_downsample, dls_joint_target
from reham.geometry import quat_wxyz_to_mat

@dataclass
class Frame(CalibratedFrame):
    """DROID requires valid depth at the exact query pixel."""
    require_center_depth: bool = True
    dt_s: float = 1. / 15.


LEFT_CAMERA = "external_left"
RIGHT_CAMERA = "external_right"
WRIST_CAMERA = "wrist"
HEAD_CAMERA = LEFT_CAMERA
ALL_CAMERAS = (LEFT_CAMERA, RIGHT_CAMERA, WRIST_CAMERA)
CONTROL_HZ = 15.0

ROBOLAB_CAMERA_MAP = {
    LEFT_CAMERA: "over_shoulder_left_camera",
    RIGHT_CAMERA: "over_shoulder_right_camera",
    WRIST_CAMERA: "wrist_cam",
}


def _to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.asarray(x)


def _quat_isaaclab_to_wxyz(q, uses_xyzw: bool) -> np.ndarray:
    arr = _to_numpy(q).astype(float)
    if uses_xyzw:
        return np.concatenate([arr[..., 3:4], arr[..., :3]], axis=-1)
    return arr


def _opencv_pose_from_mount(offset):
    """Convert a public RoboLab env-root mount (authored WXYZ) to optical axes."""
    transform = np.eye(4)
    transform[:3, 3] = np.asarray(offset.pos)
    transform[:3, :3] = quat_wxyz_to_mat(offset.rot)
    if offset.convention == "opengl":
        transform[:3, :3] = transform[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    elif offset.convention != "ros":
        raise ValueError(f"Unsupported static camera convention: {offset.convention}")
    return transform


def external_camera_poses():
    """Fixed environment-local calibration from the authored DROID shoulder mounts."""
    from robolab.variations.camera import OverShoulderLeftCameraCfg, OverShoulderRightCameraCfg

    return {
        LEFT_CAMERA: _opencv_pose_from_mount(OverShoulderLeftCameraCfg().over_shoulder_left_camera.offset),
        RIGHT_CAMERA: _opencv_pose_from_mount(OverShoulderRightCameraCfg().over_shoulder_right_camera.offset),
    }


def _depth_classes(depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return masks for a finite return and a ray known to reach the far range."""
    finite = np.isfinite(depth)
    near = finite & (depth > 0.02) & (depth < 10.0)
    far = np.isposinf(depth) | (finite & (depth >= 10.0))
    return near, far


def _downsample_rgbd_2x(
    rgb: np.ndarray, depth: np.ndarray, K: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 2x box downsample (1280x720 -> 640x360):
    - Continuous near blocks use exact mean depth; all-far blocks preserve +inf.
    - No near return and at least one invalid sample leaves the ray unknown (NaN).
    - Jump-discontinuity 2x2 blocks store conservative d_min in depth (so ray-carving clears all free space
      in front of the foreground object without leaving UNKNOWN curtains) and set edge_mask=True so
      backproject() never emits flying boundary points.
    """
    H, W = depth.shape
    H2, W2 = H // 2, W // 2
    rgb_out = cv2.resize(rgb, (W2, H2), interpolation=cv2.INTER_AREA)
    d_blocks = depth[: 2 * H2, : 2 * W2].reshape(H2, 2, W2, 2).astype(np.float32)
    near, far = _depth_classes(d_blocks)
    block_axes = (1, 3)
    has_near = near.any(axis=block_axes)
    d_min = np.where(near, d_blocks, np.inf).min(axis=block_axes)
    d_max = np.where(near, d_blocks, -np.inf).max(axis=block_axes)
    smooth = near.all(axis=block_axes) & ((d_max - d_min) <= 0.025)
    near_sum = np.where(near, d_blocks, 0.0).sum(axis=block_axes)
    d_out = np.full((H2, W2), np.nan, dtype=np.float32)
    d_out[far.all(axis=block_axes)] = np.inf
    d_out[has_near] = d_min[has_near]
    d_out[smooth] = near_sum[smooth] / 4.0
    edge_mask = has_near & ~smooth
    K_out = K.copy().astype(float)
    K_out[0, :] *= 0.5
    K_out[1, :] *= 0.5
    return np.ascontiguousarray(rgb_out), d_out, K_out, edge_mask


@dataclass(frozen=True)
class JointCommand:
    """One compiled, compensated action. No robot state changes before admission."""
    target: np.ndarray
    posture: np.ndarray
    grip: float
    load: np.ndarray
    action: np.ndarray
    goal: tuple | None = None
    latched: bool = False


class JointGate(StepCommitGate):
    def joints(self, target, posture=None, grip=None, goal=None):
        rb = self.robot
        target = np.array(target, float)[:7]
        posture = np.array(target if posture is None else posture, float)[:7]
        grip = float(rb.grip_cmd if grip is None else np.clip(grip, -1., 1.))
        load = rb.payload_torque if grip > 0 else np.zeros(7)
        nominal = np.clip(target, *rb.model.limits[:7].T)
        wire = np.r_[rb.actuator_target(nominal, load), float(grip > 0)].astype(np.float32)
        if goal is None and hasattr(rb.model, "site_pose"):
            R, p = rb.model.site_pose(rb.model.full_q(target[None], .04))
            goal = R[0], p[0]
        return JointCommand(nominal, posture, grip, load, wire, goal)

    def pose(self, R, p, posture, grip, bias=None):
        rb = self.robot
        posture = rb.posture if posture is None else posture
        goal = np.array(R, float), np.array(p, float)
        q = dls_joint_target(rb.model, rb.q()[:7], *goal, posture)
        if bias is not None:
            q = q + np.asarray(bias, float)[:7]
        return self.joints(q, posture, grip, goal)

    def hold_one(self, phase, **kw):
        rb = self.robot
        cmd = JointCommand(rb.last_q_cmd.copy(), rb.posture.copy(), rb.grip_cmd, rb.payload_torque,
                           rb.hold_action(), latched=True)
        return self.commit_one(cmd, phase, **kw)

    @staticmethod
    def _wire(cmd):
        return cmd.action

    def _preview(self, cmd, q_pred):
        rb = self.robot
        if self.cm is None:
            # A direct-position drive with no separate servo model.
            return cmd.action[:7]
        return self.cm.predict_joint_step(rb.q()[:7], rb.joint_vel()[:7],
                                          cmd.action[:7].astype(float), cmd.load)[0]

    def mark_stopped(self):
        self.robot._hold_q7 = None

    def _send(self, cmd, phase):
        rb = self.robot
        if not cmd.latched:
            rb.grip_cmd, rb.posture = cmd.grip, cmd.posture
            rb.last_q_cmd, rb.last_tau_load = cmd.target, cmd.load
            if cmd.goal is not None:
                rb.last_goal = cmd.goal
            if cmd.grip <= 0:
                rb._tau_load_ema.fill(0.)
                rb._load_sample = None
                rb._grip_gaps.clear()
            rb._hold_q7 = None
        self.observation = rb._step_action(cmd.action, phase)

    def drive(self, cmd, phase):
        result = self.commit_one(cmd, phase)
        if not result.ok:
            raise StageFailure(result.reason, **result.detail)
        return self.observation


def gate_for(robot, cm=None):
    gate = getattr(robot, "step_gate", None)
    if gate is None:
        robot.step_gate = gate = JointGate(robot)
        if cm is None and isinstance(robot.model, DroidRobotModel):
            from .droid_model import DroidControllerModel
            cm = DroidControllerModel(robot.model)
    if cm is not None:
        gate.cm = cm
    return gate


class DroidSimRobot:
    """Wraps a RoboLab DROID environment (num_envs=1) and exposes strictly policy-legal I/O."""

    dt_s = 1. / CONTROL_HZ

    def __init__(self, env, downsample_2x: bool = True, on_step=None, *, fixed_base_from_config=False):
        from robolab.core.utils.isaaclab_compat import ISAACLAB_USES_XYZW

        self.env = env
        raw_max = getattr(env, "max_episode_length", None)
        self.max_steps = int(raw_max) if raw_max is not None else None
        self.control_hz = CONTROL_HZ
        self._uses_xyzw = bool(ISAACLAB_USES_XYZW)
        self.robot = env.scene["robot"]
        self.device = env.device
        self.downsample_2x = bool(downsample_2x)
        self.on_step = on_step
        self.steps = 0
        self.step_ledger = StepLedger()
        self.grip_cmd = -1.0
        # Real DROID hardware has no dedicated 6-axis wrist F/T sensor; TRACE's Executor uses kinematic joint-PD
        # residual contact detection when sensorless=True, avoiding false mid-air stops from shoulder motor inertia.
        self.sensorless = True

        self.model = DroidRobotModel()
        self._external_poses = external_camera_poses()
        if fixed_base_from_config:
            # The runtime config contains the env-local mount in Isaac Lab's quaternion convention.
            mount = self.robot.cfg.init_state
            root_p = np.asarray(mount.pos, dtype=float)
            root_q = _quat_isaaclab_to_wxyz(mount.rot, self._uses_xyzw)
        else:
            env_origin = _to_numpy(env.scene.env_origins)[0].astype(float)
            root_p = _to_numpy(self.robot.data.root_pos_w)[0].astype(float) - env_origin
            root_q = _quat_isaaclab_to_wxyz(self.robot.data.root_quat_w, self._uses_xyzw)[0]
        self.model.root_p = root_p
        self.model.root_R = quat_wxyz_to_mat(root_q)
        soft_lim = _to_numpy(self.robot.data.soft_joint_pos_limits)[0, :7].astype(float)
        self.model.limits[:7] = soft_lim

        jnames = list(self.robot.joint_names)
        self._arm_jidx = [jnames.index(f"panda_joint{i}") for i in range(1, 8)]
        hard = getattr(self.robot.data, "joint_pos_limits", None)
        self.hard_limits = _to_numpy(hard)[0, self._arm_jidx].astype(float) if hard is not None else soft_lim
        self._finger_jidx = jnames.index("finger_joint")

        # Precompute dense robot-only surface samples for fast depth-guided silhouette masking & cloud self-filtering
        rng = np.random.default_rng(11)
        self._mask_local: list[np.ndarray] = []
        for bi, name in enumerate(self.model.body_names):
            meshes = self.model.body_meshes[bi]
            if not meshes:
                self._mask_local.append(np.zeros((0, 3), dtype=float))
                continue
            sp = 0.0016 if self.model._group(name) >= 1 else 0.0025
            pts = np.concatenate([_sample_triangles(v, f, sp, rng) for v, f in meshes], axis=0)
            self._mask_local.append(_voxel_downsample(pts, sp))

        self._init_controller()

    def calibration_values(self):
        """The native articulation can override nominal geometry-asset limits."""
        data = self.robot.data
        names = ("joint_pos_limits", "soft_joint_pos_limits", "joint_vel_limits",
                 "joint_effort_limits", "joint_stiffness", "joint_damping", "joint_armature")
        drive = {key: _to_numpy(value)[0] for key in names
                 if (value := getattr(data, key, None)) is not None}
        return dict(joints=list(self.robot.joint_names), arm=self._arm_jidx, finger=self._finger_jidx,
                    drive=drive, sensorless=self.sensorless, downsample_2x=self.downsample_2x,
                    mask_samples=self._mask_local, external_poses=self._external_poses)

    def _init_controller(self):
        self.posture = self.q()[:7].copy()
        self.last_q_cmd = self.posture.copy()
        self.last_q_applied = self.posture.copy()
        self._hold_q7: np.ndarray | None = None
        self.last_tau_load = np.zeros(7)
        self.last_goal = self.eef_pose()
        self._tau_ext_ema = np.zeros(7, dtype=float)
        self._tau_load_ema = np.zeros(7, dtype=float)
        self._load_sample = None
        self._grip_gaps = deque(maxlen=5)
        self._wrench_cached = np.zeros(6, dtype=float)
        self._payload_attached = False  # v9 F4: set by the harness for a certified thin-wall attach

    # ----------------------------------------------------------- proprioception
    def finger_joint_rad(self) -> float:
        jp = _to_numpy(self.robot.data.joint_pos)[0]
        return float(np.clip(jp[self._finger_jidx], 0.0, self.model.theta_max))

    def q(self) -> np.ndarray:
        jp = _to_numpy(self.robot.data.joint_pos)[0]
        q7 = jp[self._arm_jidx].astype(float)
        th = float(np.clip(jp[self._finger_jidx], 0.0, self.model.theta_max))
        f_eff = float(self.model.f_eff_from_theta(th))
        return np.concatenate([q7, [f_eff, -f_eff]])

    def joint_vel(self) -> np.ndarray:
        jv = _to_numpy(self.robot.data.joint_vel)[0]
        qd7 = jv[self._arm_jidx].astype(float)
        thd = float(jv[self._finger_jidx])
        # Approximate rate of f_eff (~ -0.053 m/rad * thd)
        fd = -0.053 * thd
        return np.concatenate([qd7, [fd, -fd]])

    def eef_pose(self) -> tuple[np.ndarray, np.ndarray]:
        R, p = self.model.site_pose(self.q()[None])
        return R[0], p[0]

    guard_resolution_s = .002

    def finger_bounds(self, grip, dt_s):
        """Bound either direction of residual motor travel, including delayed reversal.

        The open/close command is binary. Without an enforced speed bound the
        entire calibrated linkage interval remains admissible for one tick.
        """
        model = self.model
        limits = getattr(self.robot.data, "joint_vel_limits", None)
        if limits is None:
            travel = model.theta_max
        else:
            speed = float(_to_numpy(limits)[0, self._finger_jidx])
            travel = speed*dt_s if np.isfinite(speed) and speed > 0 else model.theta_max
        theta = self.finger_joint_rad()
        f_min, f_max = model.f_eff_from_theta(np.array([theta + travel, theta - travel]))
        return np.array([f_min, -f_max]), np.array([f_max, -f_min])

    def open_knuckles(self):
        """Read each outer joint from the articulation, independent of mirrored q()."""
        names = list(getattr(self.robot, "joint_names", ()))
        other = "right_outer_knuckle_joint"
        if other not in names:
            return None
        indices = [self._finger_jidx, names.index(other)]
        values = []
        for name in ("joint_pos", "joint_vel"):
            sensor = getattr(self.robot.data, name, None)
            if sensor is None:
                return None
            a = _to_numpy(sensor)
            if a.ndim != 2 or len(a) != 1 or a.shape[1] <= max(indices):
                return None
            values.append(a[0, indices].astype(float))
        if not np.isfinite(values).all():
            return None
        angle, rate = np.abs(values)
        slides = self.model.f_eff_from_theta(angle) * [1., -1.]
        return slides, angle, rate

    def open_hold(self, grip, q, *, forecast=False):
        """Forecast a continuously open, empty simulated drive."""
        if grip is not None and grip <= 0 and self.grip_cmd <= 0:
            return self._finger_hold(q, closing=False, forecast=forecast)

    def carry_hold(self, grip, q):
        """Only a sustained close on an attached load can limit reopening."""
        if grip is not None and grip > 0 and self.grip_cmd > 0:
            return self._finger_hold(q, closing=True)

    def _finger_hold(self, q, *, closing, forecast=False):
        """Require three consecutive stable acknowledgements before actual use."""
        if (self._payload_attached or getattr(self, "open_hold_missed", False)
                or getattr(self, "carry_hold_missed", False)
                or getattr(self, "last_step_refusal", {}).get("step") == self.steps):
            return None
        full = self.model.f_eff_from_theta(0.)
        target = np.asarray(q[7:9]) if closing else np.array([full, -full])
        tol = .0004  # per jaw, half the existing .8 mm response tolerance
        if not forecast:
            ledger = getattr(self, "step_ledger", None)
            if ledger is None or ledger.pending is not None or len(ledger.receipts) < 3:
                return None
            history = ledger.receipts[-3:]
            previous = history[0]
            for step, row in enumerate(history, self.steps - 2):
                # The settled tail of an explicit opening can lead into
                # transit. Never borrow samples from before a new stroke.
                if (row.phase == "gripper" and
                        (closing or previous.phase != "gripper" or row.segment != previous.segment
                         or row.queue != previous.queue)):
                    return None
                if (row.step != step or row.episode != getattr(self, "episode_id", None)
                        or not row.confirmed or row.post_status != "ok"
                        or row.phase not in ("gripper", "trajectory", "settle", "contact", "brake", "hold",
                                            "safe_wait", "review_hold")
                        or len(row.command) != 8 or row.command[-1] != float(closing)
                        or row.measured is None or len(row.measured) != 9
                        or not np.all(np.abs(row.measured[7:9] - target) <= tol)):
                    return None
                previous = row
            if not np.array_equal(q[7:9], history[-1].measured[7:9]):
                return None
        data = self.robot.data
        fields = ("joint_vel_limits", "joint_stiffness", "joint_effort_limits")
        reading = self.open_knuckles()
        if reading is None or any(getattr(data, name, None) is None for name in fields):
            return None
        slides, angle, rate = reading
        speed, stiffness, effort = (float(_to_numpy(getattr(data, name))[0, self._finger_jidx])
                                    for name in fields)
        if (not np.isfinite([speed, stiffness, effort, self.dt_s]).all()
                or min(speed, stiffness, effort, self.dt_s) <= 0. or rate.max() > speed
                or not np.all(np.abs(slides - target) <= tol)):
            return None
        # Allow the measured residual rate for a full tick plus one nominal
        # servo saturation span. A weak drive, unsettled jaw or obstruction
        # uses finger_bounds. The extra padding covers small follower deflections.
        if closing:
            # A slipping payload can still let the fingers close all the
            # way. Only bound reverse travel against the latched drive.
            theta = np.min(angle - rate * self.dt_s) - effort / stiffness
            outer = self.model.f_eff_from_theta(theta) + tol
            if outer >= full or self.measured_opening(q, conservative=True) <= .002:
                return None
            return FingerHold(self.model.closed_finger, outer)
        travel = .001
        hold = FingerHold(full - travel, full)
        theta = np.max(angle + rate * self.dt_s) + effort / stiffness
        excursion = full - self.model.f_eff_from_theta(theta)
        if (not hold.contains(q[7:9]) or not np.all(np.abs(q[7:9] - target) <= tol)
                or excursion + tol > travel):
            return None
        return hold

    def measured_opening(self, q, *, conservative=False):
        """The Robotiq angle was mapped through the measured pad curve when q was captured."""
        from reham.execution.payload import measured_gap
        return measured_gap(q, self.model._pad_offset, conservative=conservative)

    def finger_opening(self) -> float:
        """Measured inner fingertip pad gap (m) from Robotiq 2F-85 encoder (~0.0847 open, ~0.00155 empty-closed)."""
        return float(self.model.opening_from_theta(self.finger_joint_rad()))

    def _update_torque_observers(self, qd0_7: np.ndarray):
        """Update inertial-compensated external torque EMA and bounded static payload droop observer once per step."""
        tau_all = _to_numpy(self.robot.data.applied_torque)[0]
        tau_app = tau_all[self._arm_jidx].astype(float)
        qd1_7 = self.joint_vel()[:7]
        qdd_est = np.clip((qd1_7 - qd0_7) * 15.0, -20.0, 20.0)
        tau_ext_raw = tau_app - self.model._eff_inertia * qdd_est
        self._tau_ext_ema = 0.25 * tau_ext_raw + 0.75 * self._tau_ext_ema

        self._load_sample = None
        gap = self.finger_opening()
        # v9 F4: a certified thin-wall attach is sampled at gaps <= 4 mm too; an empty hand is still zeroed.
        thin = getattr(self, "_payload_attached", False)
        if self.grip_cmd > 0 and (0.004 < gap or thin) and gap < self.model.pad_gaps[0] - 0.002:
            self._grip_gaps.append(gap)
            if (len(self._grip_gaps) == self._grip_gaps.maxlen and np.ptp(self._grip_gaps) <= 0.0008
                    and max(abs(qd0_7).max(), abs(qd1_7).max()) < 0.25 and abs(qdd_est).max() < 1.5):
                # Committed only after this step passes the transit guards. Contact/stop commands
                # discard this sample, even if the arm has stalled against a support.
                self._load_sample = np.clip(tau_ext_raw, -LOAD_TORQUE_LIMIT, LOAD_TORQUE_LIMIT)
        else:
            self._grip_gaps.clear()
            self._tau_load_ema.fill(0.0)

        q_cur = self.q()
        J = self.model.jacobian(q_cur[None])[0]
        lam = 0.20
        self._wrench_cached = np.linalg.solve(J @ J.T + (lam ** 2) * np.eye(6), J @ self._tau_ext_ema)

    def wrench(self) -> tuple[np.ndarray, np.ndarray]:
        """Return filtered world-frame external wrench (arm-on-hand force, torque) from joint torque observer."""
        return self._wrench_cached[:3].copy(), self._wrench_cached[3:].copy()

    def set_payload_attached(self, attached: bool):
        """v9 F4 (plan §2.4 item 2): the harness certified a thin-wall attach, so static load may be sampled at
        gaps <= 4 mm on clear transits. Read only when the F4 switch is on."""
        self._payload_attached = bool(attached)

    def accept_free_motion_step(self):
        """Update the estimate once, after a certified, unobstructed transit step."""
        if self._load_sample is not None:
            self._tau_load_ema += 0.12 * (self._load_sample - self._tau_load_ema)
            self._load_sample = None

    @property
    def payload_torque(self) -> np.ndarray:
        return self._tau_load_ema.copy()

    def actuator_target(self, q_nom: np.ndarray, tau_load: np.ndarray) -> np.ndarray:
        lo, hi = self.model.limits[:7].T
        # Contact and settle predictions use the *same* float32 target as the
        # actuator wire, including the final rounding at saturation.
        return np.clip(np.clip(q_nom, lo, hi) + tau_load / JOINT_STIFFNESS, lo, hi).astype(np.float32)

    def hold_action(self) -> np.ndarray:
        """Latch the last actuator target, preserving its static load compensation."""
        if self._hold_q7 is None:
            measured = self.q()[:7]
            # Limit the initial correction if motion was interrupted well before its target.
            offset = np.clip(self.last_q_applied[:7] - measured, -0.035, 0.035)
            lo, hi = self.model.limits[:7].T
            self._hold_q7 = np.clip(measured + offset, lo, hi)
        return np.r_[self._hold_q7, float(self.grip_cmd > 0)].astype(np.float32)

    def step_hold(self, steps: int = 1) -> int:
        """Advance the latched drive during physical settling, within the episode budget."""
        available = steps if self.max_steps is None else min(steps, max(0, self.max_steps - self.steps))
        passed, refusal = hold_ticks(gate_for(self), available, phase="review_hold")
        self.hold_refusal = refusal
        return passed

    def _send_joint_action(self, q_cmd7: np.ndarray):
        gate = gate_for(self)
        return gate.drive(gate.joints(q_cmd7, self.posture, goal=self.last_goal), "contact")

    def _step_action(self, act_np: np.ndarray, phase):
        qd0_7 = self.joint_vel()[:7]
        act_t = torch.from_numpy(act_np[None, :]).to(device=self.device, dtype=torch.float32)
        def publish():
            self.last_q_applied = act_np[:7].astype(float)
            return self.env.step(act_t)

        obs, reward, terminated, truncated, info = issue_step(self, act_np, publish, phase=phase)
        self._update_torque_observers(qd0_7)
        if self.on_step is not None:
            self.on_step(self, obs, reward, terminated, truncated, info)
        return obs

    def step_pre(self, phase, cmd, predicted):
        # A camera failure between commands must also interrupt an already
        # planned segment. Preserve the guarded, immutable host hold.
        if phase != "terminal_settle":
            self._require_rgbd()

    def step_post(self, phase, cmd):
        # Stop on the failed observation after the gate has acknowledged the
        # command, even if it was the last move in a queue or budget.
        if phase != "terminal_settle":
            self._require_rgbd()

    def step_joints(self, q_cmd7: np.ndarray, grip: float | None = None, posture: np.ndarray | None = None):
        gate = gate_for(self)
        return gate.drive(gate.joints(q_cmd7, posture, grip), "trajectory")

    def step(self, R_goal, p_goal, grip=None, posture=None, q_bias=None):
        gate = gate_for(self)
        return gate.drive(gate.pose(R_goal, p_goal, posture, grip, q_bias), getattr(self, "step_phase", "contact"))

    def hold(self, n: int = 1, grip: float | None = None):
        q_hold = self.q()[:7].copy()
        for _ in range(n):
            self.step_joints(q_hold, grip=grip)

    # ------------------------------------------------------------------ cameras
    def _require_rgbd(self):
        check = getattr(getattr(self, "env", None), "require_rgbd", None)
        if check is not None:
            check()

    def robot_surface_world(self, q: np.ndarray | None = None) -> np.ndarray:
        """Dense world-frame surface points of all robot bodies (including base links) at joint state q."""
        q_use = self.q() if q is None else np.asarray(q, dtype=float)
        R_b, P_b = self.model.fk(q_use[None])
        pts_list = [P_b[0, bi] + loc @ R_b[0, bi].T for bi, loc in enumerate(self._mask_local) if len(loc)]
        return np.concatenate(pts_list, axis=0)

    def _render_robot_mask(
        self, q: np.ndarray, depth: np.ndarray, K: np.ndarray, T_wc: np.ndarray, edge_mask: np.ndarray | None = None
    ) -> np.ndarray:
        """Depth-consistent robot-only silhouette mask from DroidRobotModel meshes + camera depth."""
        H, W = depth.shape
        pts_w = self.robot_surface_world(q)

        R_c, t_c = T_wc[:3, :3], T_wc[:3, 3]
        pc = (pts_w - t_c) @ R_c
        z = pc[:, 2]
        valid_z = z > 0.025
        if not valid_z.any():
            return np.zeros((H, W), dtype=bool)
        pc = pc[valid_z]
        z = z[valid_z]
        u = np.floor(K[0, 0] * pc[:, 0] / z + K[0, 2]).astype(int)
        v = np.floor(K[1, 1] * pc[:, 1] / z + K[1, 2]).astype(int)
        inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if not inb.any():
            return np.zeros((H, W), dtype=bool)
        u, v, z = u[inb], v[inb], z[inb]

        d_obs = depth[v, u]
        # Keep only robot points that are not occluded behind a closer foreground object
        front = np.isnan(d_obs) | (np.isfinite(d_obs) & (z <= d_obs + 0.025))
        u, v, z = u[front], v[front], z[front]
        if len(z) == 0:
            return np.zeros((H, W), dtype=bool)

        zbuf = np.full((H, W), np.inf, dtype=np.float32)
        np.minimum.at(zbuf, (v, u), z.astype(np.float32))

        # Depth-guided silhouette fill (size=11 covers grazing links cleanly while respecting depth edges)
        z_far = ndimage.minimum_filter(zbuf, size=11)
        with np.errstate(invalid="ignore"):
            mask = np.isfinite(z_far) & np.isfinite(depth) & (np.abs(depth - z_far) <= 0.026)
            if (z < 0.25).any():
                z_near = ndimage.minimum_filter(np.where(zbuf < 0.28, zbuf, np.inf), size=15)
                mask |= np.isfinite(z_near) & np.isfinite(depth) & (np.abs(depth - z_near) <= 0.022)
        mask[v, u] = True
        # Only ambiguous boundary pixels can inherit the robot silhouette.
        border = np.isnan(depth)
        if edge_mask is not None:
            border |= edge_mask & np.isfinite(depth)
        mask |= border & ndimage.binary_dilation(mask, iterations=2)

        # At grazing incidence, the nearest 2D z-buffer sample can belong to
        # another face. Check only nearby measured pixels against this pose's mesh.
        candidates = ndimage.binary_dilation(mask, iterations=6) & ~mask
        candidates &= np.isfinite(depth) & (depth > 0.02) & (depth < 2.5)
        if edge_mask is not None:
            candidates &= ~edge_mask
        rows, cols = np.nonzero(candidates)
        if len(rows):
            z_cam = depth[rows, cols]
            x_cam = (cols + 0.5 - K[0, 2]) * z_cam / K[0, 0]
            y_cam = (rows + 0.5 - K[1, 2]) * z_cam / K[1, 1]
            world = np.column_stack((x_cam, y_cam, z_cam)) @ R_c.T + t_c
            # cKDTree uses a strict upper bound; include 12 mm itself.
            distances, _ = cKDTree(pts_w).query(world, k=1, distance_upper_bound=np.nextafter(.012, np.inf))
            on_mesh = np.isfinite(distances)
            mask[rows[on_mesh], cols[on_mesh]] = True
        return mask

    def capture(self, camera: str = LEFT_CAMERA) -> Frame:
        self._require_rgbd()
        sensor_name = ROBOLAB_CAMERA_MAP[camera]
        cam = self.env.scene[sensor_name]
        rgb = _to_numpy(cam.data.output["rgb"])[0]
        if rgb.shape[-1] == 4:
            rgb = rgb[..., :3]
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        depth = _to_numpy(cam.data.output["distance_to_image_plane"])[0].squeeze().astype(np.float32)
        K = _to_numpy(cam.data.intrinsic_matrices)[0].astype(float)

        edge_mask = None
        native = None
        native_shape = rgb.shape[:2]
        if depth.shape != native_shape:
            raise ValueError(f"{camera} RGB {native_shape} and depth {depth.shape} disagree")
        if self.downsample_2x:
            if native_shape != (720, 1280):
                raise ValueError(f"{camera} requires native 1280x720 RGB-D, got {native_shape[::-1]}")
            # v9 P1 (spec A1): keep the native depth and K for point ranging. _downsample_rgbd_2x does not
            # modify its inputs, so the native depth array is kept as captured.
            native = (depth, K.copy())
            rgb, depth, K, edge_mask = _downsample_rgbd_2x(rgb, depth, K)
        else:
            near, far = _depth_classes(depth)
            depth[far] = np.inf
            depth[~(near | far)] = np.nan
            d_hi = ndimage.maximum_filter(np.where(near, depth, -np.inf), size=3)
            d_lo = ndimage.minimum_filter(np.where(near, depth, np.inf), size=3)
            edge_mask = near & ((d_hi - d_lo) > 0.035)

        q_now = self.q()
        T_wc = np.eye(4, dtype=float)
        if camera == WRIST_CAMERA:
            # Real-robot equivalent: fixed hand-eye calibration evaluated at measured robot encoders
            R_wc, p_wc = self.model.wrist_camera_pose(q_now[None], convention="opencv")
            T_wc[:3, :3] = R_wc[0]
            T_wc[:3, 3] = p_wc[0]
        else:
            T_wc = self._external_poses[camera].copy()

        robot_mask = self._render_robot_mask(q_now, depth, K, T_wc, edge_mask=edge_mask)
        meta = {"edge_mask": edge_mask, "native_shape": native_shape, "downsample_2x": self.downsample_2x}
        if native is not None:
            # Native robot mask: the frame's own mask on the 2x2 native blocks of each processed pixel (exact box
            # downsample, no crop), the mask every other consumer of this frame uses. Same T_wc as the frame.
            meta["native"] = {"depth": native[0], "K": native[1],
                              "robot_mask": np.repeat(np.repeat(robot_mask, 2, axis=0), 2, axis=1)}
        return Frame(camera, rgb, depth, K, T_wc, robot_mask, self.steps, q_now, meta=meta,
                     t_phys_s=self.steps * self.dt_s, dt_s=self.dt_s)

    def capture_all(self) -> tuple[Frame, Frame, Frame]:
        return (
            self.capture(LEFT_CAMERA),
            self.capture(RIGHT_CAMERA),
            self.capture(WRIST_CAMERA),
        )
