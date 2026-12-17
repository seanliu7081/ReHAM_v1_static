"""ReHAM DROID execution harness: calibrated 3-view RGB-D, SAM 3.1 ranging, TRACE planning, and compliant contact."""
from __future__ import annotations

from reham.agent.policy import DEFAULT_POLICY
from reham.execution.observation import SceneHistory, Workspace
from reham.execution.recovery import ReliefProposal, check_relief
from reham.execution.servo import ContactDrive, ServoPolicy
import json
from pathlib import Path
import time

import cv2
import numpy as np

from . import contact_leash, thin_attach, config, self_escape as native_self
from reham.execution import limit_escape
from .close_gate import TipAdvance
from .droid_model import DroidControllerModel, DroidSelfCollisionCheck, dls_joint_target
from .droid_sim import CONTROL_HZ, LEFT_CAMERA, RIGHT_CAMERA, WRIST_CAMERA, gate_for
from .exceptions import EpisodeStopped, StageFailure
from reham.geometry import rotvec_to_mat
from .guard import ContactDetector
from .motion import Executor
from reham.execution.motion import Checker, Planner
from .levels import LADDER
from .tracemotion import TraceMotion
from reham.agent.protocol import AgentProtocol


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer, int)) and not isinstance(x, bool):
        return int(x)
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, Path):
        return str(x)
    return str(x)


class ReHAMHarness(SceneHistory):
    """Sensor, native actuator and episode resources."""
    workspace = Workspace((-.30, -.96, -.20), (1.05, .92, .78), .15, (-.05, .45), vacated_table_margin_m=.008)

    def __init__(
        self,
        robot,
        instruction: str,
        run_dir: str | Path,
        astra,
        segmenter,
        max_wall_s: float | None = None,
        log_images: bool = True,
        trace_device: str = "cuda:0",
        trace_budget_ms: float = DEFAULT_POLICY.trace_budget_ms,
    ):
        self.rb = robot
        self.rm = robot.model
        self.instruction = instruction
        self.run_dir = Path(run_dir)
        (self.run_dir / "frames").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "trace").mkdir(parents=True, exist_ok=True)
        self.astra = astra
        self.seg = segmenter
        self.max_wall_s = float(max_wall_s) if max_wall_s is not None and max_wall_s > 0 else None
        self.log_images = bool(log_images)
        self.t0 = time.time()
        self._events = open(self.run_dir / "events.jsonl", "w")

        self.objects = {}
        self.id_map = {}
        self.frames = []
        self.ledger = []
        self.program = None
        self.timing = {}
        self.ex = Executor(robot, self.rm, log=self.log)
        self.gripper_geom = self.rm.gripper_geometry(robot.q()[:7])
        self.log("gripper_geometry", **self.gripper_geom)

        self.held = None
        self.held_width = None
        self.finished = False
        self.recorder = None
        self.last_move = None

        self.cm = DroidControllerModel(self.rm)
        self.detector = ContactDetector(self.cm)
        self.cur_stage = None
        self.dropped_terms = []
        self.tm = TraceMotion(self, "trace", trace_device, trace_budget_ms, self.run_dir / "trace")

    def close(self):
        if getattr(self, "_events", None) is not None and not self._events.closed:
            self._events.close()

    def log(self, event: str, **kw):
        rec = {"t": round(time.time() - self.t0, 3), "step": self.rb.steps, "event": event}
        rec.update(kw)
        self._events.write(json.dumps(rec, default=_jsonable) + "\n")
        self._events.flush()

    def elapsed(self) -> float:
        return time.time() - self.t0

    def _rec(self, kind: str, *args):
        if self.recorder is None:
            return
        try:
            getattr(self.recorder, kind)(self, *args)
        except Exception as exc:
            self.log("recorder_error", kind=kind, error=repr(exc))

    def _tick(self, name: str, t_start: float):
        self.timing[name] = round(self.timing.get(name, 0.0) + (time.time() - t_start), 3)

    def save_img(self, name: str, rgb: np.ndarray):
        if self.log_images:
            cv2.imwrite(str(self.run_dir / "frames" / f"{self.rb.steps:05d}_{name}.png"), rgb[:, :, ::-1])

    # -------------------------------------------------------------- perception
    def capture_triplet(self):
        return (self.capture(LEFT_CAMERA), self.capture(RIGHT_CAMERA), self.capture(WRIST_CAMERA))

    def reobserve(self):
        left_fr, right_fr, wrist_fr = self.capture_triplet()
        if hasattr(self, "motion"):
            self.motion.observe(left_fr, right_fr, wrist_fr)


class ReHAMMotion(ServoPolicy):
    transit_failure = StageFailure
    trace_ladder = LADDER
    stall_history = 22
    gap_tolerance_m = .0008
    thin_lift_m = config.P_THIN_ATTACH.lift_m
    empty_stop_readings = config.P_THIN_ATTACH.release_readings
    pin_calibration = config.P_LIMIT_PIN_ESCAPE
    direction_damping = config.P_CONTACT_LEASH.lam
    self_calibration = config.P_SELF_COLLISION_ESCAPE
    compliant_grip_rest = (.06, .015, .10)  # joint rate (rad/s), translation (m), angle (rad)
    # The sensed load and the obstacle surface include sampling margins already.
    # Keep a positive gap for local moves, separate from table and transit floors.
    contact_payload_margin_m = .001
    contact_rest_m = .005
    control_period_s = 1. / CONTROL_HZ

    def __init__(self, harness: ReHAMHarness, bridge: AgentProtocol):
        super().__init__(harness, bridge)
        self.self_guard = DroidSelfCollisionCheck(harness.rm)
        # DECISIONS D34: the guard's one-time caches at construction, not in the first TRACE term or D26 search
        native_self.warm_guard(self.self_guard, config.P_SELF_COLLISION_ESCAPE.fine_spacing_m)
        if not callable(getattr(self.self_guard, "distance", None)):
            # v9 F9 (F9_DESIGN 2.5, Q15): F9 never runs without its self gate
            raise TypeError("limit_pin_escape needs DroidSelfCollisionCheck.distance")

    def _off_stop(self, gap):
        return thin_attach.off_stop(gap, self.h.rm)

    def _at_stop(self, gap):
        return thin_attach.at_stop(gap, self.h.rm)

    def _contact_predictor(self, q, posture, bias=None):
        cm = self.h.cm
        q7 = np.asarray(q, float)[:7]
        qd7 = self.rb.joint_vel()[:7]
        R0, p0 = self.rb.eef_pose()
        cached = getattr(self, "_coupling_cache", None)
        _, J = cached[1] if (cached is not None and np.array_equal(cached[0], q)) else cm.coupling(q)
        Jp = J.T @ np.linalg.inv(J @ J.T + (cm.lam ** 2) * np.eye(6))
        null = np.eye(7) - Jp @ J
        tau_load = np.zeros(7) if getattr(self, "_opening", False) else self.rb.payload_torque

        def target(displacement):
            disp = np.asarray(displacement, dtype=float)
            Rg = rotvec_to_mat(disp[3:]) @ R0
            pg = p0 + disp[:3]
            q_cmd = dls_joint_target(cm.rm, q7, Rg, pg, posture, lam=cm.lam, null_gain=cm.null_gain)
            if bias is not None:
                q_cmd = q_cmd + bias  # F5 escape bias, before the actuator clip as in DroidSimRobot.step(q_bias=)
            return q_cmd

        def applied(displacement):
            return self.rb.actuator_target(target(displacement), tau_load)

        def predict(displacement):
            q_next, _ = cm.predict_joint_step(q7, qd7, applied(displacement), tau_load)
            return q_next

        predict.posture_gain = np.diag(1.0 - cm._phi_ee) @ (cm.null_gain * null)
        return predict

    limit_calibration = config.P_LIMIT_ESCAPE

    def propose_limit_relief(self, state, intent, joint, level):
        """Preview the bounded wrist offset through DLS, compensation and actuator clipping."""
        limits = self.h.rm.limits[:7]
        params = config.P_LIMIT_PIN_ESCAPE
        if joint + 1 not in params.wrist_joints or not 0. < level <= params.levels_rad[-1]:
            return ReliefProposal("unsupported_relief")
        q = np.asarray(state, float)[:7]
        if not np.array_equal(q, self.rb.q()[:7]):
            return ReliefProposal("stale_state")
        bias0 = getattr(intent, "bias", None)
        bias = np.zeros(7) if bias0 is None else np.array(bias0, float)
        bias[joint] += limit_escape.inward_sign(q, limits)[joint] * level
        gate = gate_for(self.rb, self.h.cm)
        nominal = gate.pose(intent.R, intent.p, intent.posture, intent.grip, bias0)
        command = gate.pose(intent.R, intent.p, intent.posture, intent.grip, bias)
        return check_relief(q, limits, joint, command, gate._preview(nominal, None),
                            gate._preview(command, None), bias)

    def _sweep_endpoint(self, command):
        return native_self.finger_target(self.h.rm, command)

    def _contact_guard(self):
        return getattr(self, "self_guard", None) or native_self.guard_of(self.h)

    def _contact_drive(self):
        return ContactDrive(gate=gate_for(self.rb, self.h.cm), joint_kp=self.h.cm.kp_q,
                            tip_curve=TipAdvance.of, close=config.P_CLOSE_GATE,
                            approach=config.P_CONTACT_LEASH, observer=contact_leash.ObserverBias,
                            stiffness=contact_leash.contact_stiffness)

    def _pin_settle(self, q_full, Rc, pc, posture, bias, P):
        """F9 G2 (F9_DESIGN 2.5): the harness's own command loop held at the commanded pose, q <- predict_joint_step(q,
        qd, actuator_target(dls_joint_target(q, Rc, pc, posture) + bias, tau_load), tau_load) for settle_steps steps
        from the measured state (the controller model's lam / null_gain, the model's own load estimate), i.e. the
        "excess load vanishes" asymptote. Returns q at settle_samples."""
        cm, rb = self.h.cm, self.rb
        q = np.asarray(q_full, float)[:7].copy()
        qd = np.asarray(rb.joint_vel(), float)[:7].copy()
        tau = rb.payload_torque
        out = []
        for k in range(1, int(P.settle_steps) + 1):
            q_cmd = dls_joint_target(cm.rm, q, Rc, pc, posture, lam=cm.lam, null_gain=cm.null_gain)
            if bias is not None:
                q_cmd = q_cmd + bias
            q, qd = cm.predict_joint_step(q, qd, rb.actuator_target(q_cmd, tau), tau)
            if k in P.settle_samples:
                out.append(np.asarray(q, float).copy())
        return out

    interrupts = (EpisodeStopped,)

    def _episode_end_cut(self, index, candidate=None):
        """v9 logging: the episode ended (EpisodeStopped from a robot step) inside candidate `index` of this segment.
        Keeps the index for run_reham's closing v3_segment_end and logs F2's partial summary of a contact move. The
        environment executed the action in flight, so the step counts it. Never raises: the episode end propagates."""
        self._cut_candidate = index
        try:
            f2 = getattr(self, "_f2_segment", None)
            if candidate is not None and f2 is not None and hasattr(self.h, "log"):
                self.h.log("v9_f2_contact", step=self.rb.steps + 1, skill=candidate["skill"], candidate=index,
                           ok=False, reason="episode_end", **f2.summary())
        except Exception:  # noqa: BLE001 -- logging only
            pass


def run_reham(h: ReHAMHarness, left_fr=None, right_fr=None, wrist_fr=None) -> str:
    """Connect the sensor triplet to the shared session."""
    from .binding import run_agent

    return run_agent(h, left_fr, right_fr, wrist_fr)
