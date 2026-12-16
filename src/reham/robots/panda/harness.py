"""MuJoCo camera calibration, scene workspace and episode state."""
from __future__ import annotations

import json
from pathlib import Path
import time
import traceback

import cv2
import numpy as np

from .body import ControllerModel
from .guard import ContactDetector
from .motion import Executor
from reham.execution.motion import Checker, Planner
from reham.execution.observation import SceneHistory, Workspace
from .sim_iface import HEAD_CAMERA, WRIST_CAMERA
from .step_gate import gate_for
from .tracemotion import TraceMotion

class StageFailure(Exception):
    def __init__(self, reason, **info):
        super().__init__(reason)
        self.reason = reason
        self.info = info


class Harness(SceneHistory):
    workspace = Workspace((-.25, -.75, -.06), (1.15, .75, .74), .13, (-.10, .42), vacated_table_margin_m=.005)

    def __init__(self, robot, instruction, run_dir, astra, segmenter, max_wall_s=600.0,
                 log_images=True, trace_device="cuda:0", trace_budget_ms=2000.,
                 trace_dump_snapshots=False):
        self.trace_dump_snapshots = trace_dump_snapshots
        self.rb = robot
        self.rm = robot.model
        self.instruction = instruction
        self.run_dir = Path(run_dir)
        (self.run_dir / "frames").mkdir(parents=True, exist_ok=True)
        self.astra = astra
        self.seg = segmenter
        self.max_wall_s = max_wall_s
        self.log_images = log_images
        self.t0 = time.time()
        self._events = open(self.run_dir / "events.jsonl", "w")
        self.objects = {}
        self.id_map = {}
        self.frames = []
        self.ledger = []
        self.program = None
        self.repairs = 0
        self.timing = {}
        self.ex = Executor(robot, self.rm, log=self.log)
        self.gripper_geom = self.rm.gripper_geometry(robot.q()[:7])
        self.log("gripper_geometry", **self.gripper_geom)
        self.held = None
        self.held_width = None
        self.finished = False
        self.recorder = None           # evaluator-side recorder (videos); only ever called, never read
        self.cm = ControllerModel(self.rm)
        gate_for(robot, self.cm)
        self.detector = ContactDetector(self.cm)
        self.cur_stage = None          # the stage being executed: its terms go into every TRACE request
        self.dropped_terms = []        # language terms TRACE's program tests rejected (next REPAIR report)
        (self.run_dir / "trace").mkdir(exist_ok=True)
        self.tm = TraceMotion(self, "trace", trace_device, trace_budget_ms, self.run_dir / "trace")

    def log(self, event, **kw):
        rec = {"t": round(time.time() - self.t0, 3), "step": self.rb.steps, "event": event}
        rec.update(kw)
        self._events.write(json.dumps(rec, default=_jsonable) + "\n")
        self._events.flush()

    def elapsed(self):
        return time.time() - self.t0

    def _rec(self, kind, *args):
        """Hand read-only state to the evaluator-side recorder (no effect on the policy)."""
        if self.recorder is None:
            return
        try:
            getattr(self.recorder, kind)(self, *args)
        except Exception as e:
            self.log("recorder_error", kind=kind, error=repr(e))

    def _tick(self, name, t):
        self.timing[name] = round(self.timing.get(name, 0.0) + (time.time() - t), 3)

    def save_img(self, name, rgb):
        if self.log_images:
            cv2.imwrite(str(self.run_dir / "frames" / f"{self.rb.steps:05d}_{name}.png"), rgb[:, :, ::-1])

    def reobserve(self):
        self.motion.observe(self.capture(HEAD_CAMERA), self.capture(WRIST_CAMERA))

    def run(self):
        status = "unknown"
        try:
            status = self._run()
        except Exception as e:
            self.log("crash", error=repr(e), tb=traceback.format_exc())
            status = "crash"
        self.log("end", status=status, timing=self.timing, astra=self.astra.stats())
        return status

    def close_execution(self):
        for key in ("after_step", "step_pre", "step_post"):
            if hasattr(self.rb, key):
                setattr(self.rb, key, None)
        self._events.close()

    def _run(self):
        head = self.capture(HEAD_CAMERA)
        wrist = self.capture(WRIST_CAMERA)
        self.head0 = head
        self.q_home = self.rb.q()[:7].copy()
        self.save_img("head0", head.rgb)
        self.build_scene((head,))
        self.frames = [head, wrist]
        from .binding import run_agent
        return run_agent(self, head, wrist)


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return np.round(o, 4).tolist()
    if isinstance(o, (np.floating,)):
        return round(float(o), 5)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return repr(o)
