"""Policy-side robot interface: the ONLY object the harness uses to touch the simulator.

Allowed run-time inputs (real-robot equivalents):
  * head (agentview) and wrist (eye-in-hand) RGB-D images with calibration
    (intrinsics from the camera model, extrinsics = fixed head calibration /
    hand-eye calibration through forward kinematics);
  * a robot mask rendered from the robot's own model at its measured joint
    state (only robot/gripper/mount geoms are identified, never scene objects);
  * joint encoders, gripper finger encoders, wrist force/torque sensor.
Commands: absolute end-effector pose (OSC_POSE with control_delta=False),
the OSC null-space posture reference, and the binary gripper command.
Object poses, contacts, task predicates and the collision monitor are never
read here; the runner owns those for scoring only.
"""
from __future__ import annotations

from dataclasses import dataclass
from reham.perception.frames import Frame as CalibratedFrame
from reham.execution.steps import issue_step, StepLedger, hold_ticks

import mujoco
import numpy as np

from reham.geometry import mat_to_rotvec
from .robot_model import RobotModel

HEAD_CAMERA = "agentview"
WRIST_CAMERA = "robot0_eye_in_hand"


@dataclass
class Frame(CalibratedFrame):
    dt_s: float = 1. / 20.


class SimRobot:
    """Wraps a loaded Libero10-Collision env; exposes only policy-legal I/O."""

    dt_s = 1. / 20.

    def __init__(self, env, image_size=512, on_step=None, sync_camera=False):
        self.env = env
        self.sim = env.sim
        self.m = env.sim.model._model
        self.d = env.sim.data._data
        self.robot = env.robots[0]
        self.ctrl = self.robot.controller
        self.ctrl.use_delta = False          # absolute EEF pose channel (user-approved D1)
        self.model = RobotModel(self.m, self.d)
        self.size = int(image_size)
        self.sync_camera = sync_camera
        self.on_step = on_step
        self.steps = 0
        self.step_ledger = StepLedger()
        self.grip_cmd = -1.0
        self.sensorless = False
        body_names = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(self.m.nbody)]
        robot_bodies = {b for b, n in enumerate(body_names)
                        if n.startswith(("robot0_", "gripper0_", "mount0_"))}
        self._robot_geom = np.array([int(self.m.geom_bodyid[g]) in robot_bodies for g in range(self.m.ngeom)])
        # rendered sites of the robot (e.g. the gripper's site markers) are robot pixels too
        self._robot_site = np.array([int(self.m.site_bodyid[s]) in robot_bodies for s in range(self.m.nsite)], bool)
        self._cam_id = {n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, n)
                        for n in (HEAD_CAMERA, WRIST_CAMERA)}
        ext = self.m.stat.extent
        self._near = self.m.vis.map.znear * ext
        self._far = self.m.vis.map.zfar * ext
        self.posture = self.q()[:7]
        self.last_goal = self.eef_pose()

    def calibration_values(self):
        fields = ("kp", "kd", "use_delta", "uncoupling", "control_ori", "control_freq",
                  "input_min", "input_max", "output_min", "output_max", "actuator_min",
                  "actuator_max", "position_limits", "orientation_limits", "impedance_mode")
        gains = {name: getattr(self.ctrl, name) for name in fields if hasattr(self.ctrl, name)}
        return dict(controller=gains, sensorless=self.sensorless, depth_range=(self._near, self._far),
                    sync_camera=self.sync_camera, image_size=self.size)

    # ----------------------------------------------------------- proprioception
    def q(self):
        return self.d.qpos[self.model.qpos_adr].copy()

    def joint_vel(self):
        adr = [self.m.jnt_dofadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)]
               for n in self.model.joint_names]
        return self.d.qvel[adr].copy()

    def eef_pose(self):
        R, p = self.model.site_pose(self.q()[None])
        return R[0], p[0]

    @property
    def guard_resolution_s(self):
        return float(self.m.opt.timestep)

    def finger_bounds(self, grip, dt_s):
        """Native actuator command and residual travel in the two slide coordinates."""
        from .finger_drive import actuator_bounds
        return actuator_bounds(self, grip, dt_s)

    def measured_opening(self, q, *, conservative=False):
        from reham.execution.payload import measured_gap
        if not hasattr(self, "_pad_off"):
            geom = self.model.gripper_geometry(q[:7])
            self._pad_off = float(geom["pad_inner_open"] - .04)
        return measured_gap(q, self._pad_off, conservative=conservative)

    def finger_opening(self):
        return self.measured_opening(self.q())

    def wrench(self):
        """Wrist F/T (sensor frame) -> world-frame force and torque."""
        if self.sensorless:
            raise RuntimeError("Wrist F/T is disabled for this sensorless robot")
        f = np.array(self.robot.ee_force, dtype=float)
        t = np.array(self.robot.ee_torque, dtype=float)
        sid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "gripper0_ft_frame")
        R = self.d.site_xmat[sid].reshape(3, 3) if sid >= 0 else np.eye(3)
        return R @ f, R @ t

    # ------------------------------------------------------------------ command
    @property
    def step_audit(self):
        if not hasattr(self, "_step_audit"):
            self._step_audit = []
        return self._step_audit

    def audit_summary(self):
        receipts = self.step_audit
        accepted = {r["step_id"] for r in receipts if 0 < r["step_id"] <= self.steps
                    and r["policy_name"] is not None and r["pre_status"] == "ok"}
        return {"actual_steps": self.steps, "receipts": len(receipts),
                "unguarded_steps": self.steps - len(accepted),
                "pending_postchecks": sum(r["post_status"] == "pending" for r in receipts)}

    def step(self, R_goal, p_goal, grip=None, posture=None):
        from .step_gate import record_actual_step
        ticket = getattr(self, "_step_ticket", None)
        if ticket is not None and (posture is None or not np.array_equal(posture, ticket["posture"])):
            raise RuntimeError("OSC posture differs from admitted command")
        self._step_ticket = None
        grip = self.grip_cmd if grip is None else float(np.clip(grip, -1, 1))
        action = np.concatenate([np.asarray(p_goal, float), mat_to_rotvec(R_goal), [grip]])

        def publish():
            self.grip_cmd = grip
            if posture is not None:
                self.posture = np.asarray(posture, float)[:7]
                self.ctrl.update_initial_joints(self.posture)
            self.last_goal = (np.asarray(R_goal, float), np.asarray(p_goal, float))
            return self.env.step(action)

        obs, _, _, _ = issue_step(self, action, publish, phase=ticket["phase"] if ticket else None)
        record_actual_step(self, R_goal, p_goal, ticket)
        if self.on_step is not None:
            self.on_step(self, obs)
        return obs

    def step_hold(self, steps=1):
        from .step_gate import gate_for
        gate = gate_for(self)
        passed, refusal = hold_ticks(gate, steps, phase="review_hold")
        self.hold_refusal = refusal
        return passed

    def hold(self, n=1, grip=None):
        from .step_gate import ProposedCommand, gate_for
        gate = gate_for(self)
        for _ in range(n):
            if grip is None:
                result = gate.hold_one("safe_wait")
            else:
                result = gate.commit_one(ProposedCommand(*self.last_goal, self.posture, grip), "safe_wait")
            if not result.ok:
                raise RuntimeError(result.reason)

    # ------------------------------------------------------------------ cameras
    def capture(self, camera=HEAD_CAMERA):
        """Sample color, depth and the robot mask on one calibrated pixel ray.

        Multisample averaging can invent a surface between two visible objects.
        Keep the simulator's original context for host rendering and videos.
        """
        ctx = self.sim._render_context_offscreen
        ctx.gl_ctx.make_current()
        if not hasattr(self, "_metric_context"):
            samples = self.m.vis.quality.offsamples
            try:
                self.m.vis.quality.offsamples = 0
                self._metric_context = mujoco.MjrContext(self.m, mujoco.mjtFontScale.mjFONTSCALE_150)
            finally:
                self.m.vis.quality.offsamples = samples
        original = ctx.con
        try:
            ctx.con = self._metric_context
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, ctx.con)
            frame = self._capture_rgbd(camera)
            frame.meta["metric_center"] = True
            return frame
        finally:
            ctx.con = original
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, original)

    def _capture_rgbd(self, camera):
        if self.sync_camera:
            # After mj_step the encoders already include the last integration substep.
            # Synchronize the renderer's rigid transforms with that state without advancing time.
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_camlight(self.m, self.d)
        size = self.size
        cid = self._cam_id[camera]
        rgb, depth = self.sim.render(width=size, height=size, camera_name=camera, depth=True)
        seg = self.sim.render(width=size, height=size, camera_name=camera, segmentation=True)
        rgb = np.ascontiguousarray(rgb[::-1])
        depth = depth[::-1].astype(np.float64)
        depth = (self._near / (1.0 - depth * (1.0 - self._near / self._far))).astype(np.float32)
        seg = seg[::-1]
        geom_ids = seg[..., 1]
        is_geom = seg[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM)
        robot_mask = np.zeros(geom_ids.shape, bool)
        valid = is_geom & (geom_ids >= 0)
        robot_mask[valid] = self._robot_geom[geom_ids[valid]]
        site = (seg[..., 0] == int(mujoco.mjtObj.mjOBJ_SITE)) & (geom_ids >= 0) & (geom_ids < len(self._robot_site))
        robot_mask[site] = self._robot_site[geom_ids[site]]
        fovy = float(self.m.cam_fovy[cid])
        f = 0.5 * size / np.tan(np.deg2rad(fovy) / 2)
        K = np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1.0]])
        T = np.eye(4)
        T[:3, :3] = self.d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = self.d.cam_xpos[cid]
        return Frame(camera, rgb, depth, K, T, robot_mask, self.steps, self.q(),
                     t_phys_s=self.steps * self.dt_s, dt_s=self.dt_s)
