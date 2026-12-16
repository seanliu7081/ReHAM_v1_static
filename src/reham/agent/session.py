"""The policy factory used by every environment. Its inputs contain no task identifiers or scores."""
from __future__ import annotations

from pathlib import Path
from time import monotonic

from reham.execution.ownership import StaticScene
from reham.perception.frames import FrameSet
from .budget import EpisodeBudget
from .calibration import session_geometry
from .llm import AstraError
from .policy import DEFAULT_POLICY, fingerprint, source_digest
from .protocol import AgentProtocol


def create_session(harness, calibration, driver):
    harness.wrist_views = (calibration.views["wrist"],) if "wrist" in calibration.views else ()
    policy = harness.policy = getattr(harness, "policy", DEFAULT_POLICY)
    protocol = AgentProtocol(harness, calibration)
    motion = driver(harness, protocol)
    harness.rb.step_ledger.bind(harness.rb.step_gate)
    world = StaticScene(harness, calibration, protocol.active_anchors)
    return ReHAMSession(harness, protocol, motion, world, policy)


class ReHAMSession:
    def __init__(self, h, protocol, motion, world, policy):
        self.h, self.protocol, self.motion, self.world, self.policy = h, protocol, motion, world, policy
        self.views = world.views
        self.budget = EpisodeBudget(h, world.dt_s)
        h.rb.step_gate.budget = self.budget
        h.rb.terminal_observation_steps = getattr(h, "terminal_observation_steps", 0)
        self._transport = h.astra.call
        h.model_call = self._call
        if getattr(h.rb, "episode_id", None) is None:
            h.rb.episode_id = Path(h.run_dir).name

    def _call(self, *args, **kwargs):
        if reason := self.budget.stop(request=True):
            raise AstraError("request would exceed the episode budget", code=reason)
        start = monotonic()
        step = self.h.rb.steps
        try:
            return self._transport(*args, **kwargs)
        finally:
            elapsed = monotonic() - start
            self.budget.expected_wait_s = max(elapsed, .75 * self.budget.expected_wait_s)
            self.h.timing["model"] = self.h.timing.get("model", 0.) + elapsed
            self.h.log("model_return", start_step=step, t_phys_s=self.world.now, wall_s=elapsed,
                       budget=self.budget.snapshot())

    def capture(self):
        return FrameSet.from_sensors(self.views, [self.h.capture(name) for name in self.views], dt_s=self.world.dt_s)

    def _manifest(self, frames):
        import inspect
        h = self.h
        geometry = session_geometry(self, frames)
        # The same snapshot freezes shared code and options. Driver source, camera
        # mounts and the effective episode limits have independent fingerprints.
        driver_dir = Path(inspect.getfile(type(self.motion))).resolve().parent
        h.policy_manifest = dict(self.policy.manifest(), calibration_sha256=fingerprint(geometry),
                                 adapter_sha256=getattr(h, "adapter_sha256", None),
                                 driver_sha256=source_digest(driver_dir), session=type(self).__name__)
        h.log("session", **h.policy_manifest, dt_s=self.world.dt_s, step_owner=getattr(h, "step_owner", "policy"),
              budget=self.budget.snapshot(),
              client_call_cap=getattr(h.astra, "max_calls", None), evaluator_call_cap=getattr(h, "cap_calls", None),
              max_wall_s=h.max_wall_s, geometry=geometry)

    def observe(self, frames):
        for camera, frame in frames.items():
            self.h.save_img(camera, frame.rgb)
        self.motion.observe(*frames.values())

    def decide(self, frames, context, captured):
        """Measure on the exact RGB-D exposure sent to the agent."""
        context["budget"] = self.budget.snapshot()
        context["timing"].update(self.protocol.execution_timing(frames.step),
                                 calls_remaining=self.budget.calls_left)
        answer, batch = self.protocol.request(frames, context)
        measured = None
        if batch.measurements:
            measured = self.protocol.measure(frames, batch.measurements, captured)
        return answer, batch, measured

    def run(self, initial):
        from .loop import run_episode
        h = self.h
        frames = FrameSet.from_sensors(self.views, initial, dt_s=self.world.dt_s)
        self._manifest(frames)
        device = h.tm.svc_cfg["device"]
        if str(device).startswith("cuda"):
            from reham.execution.trace import warm_trace
            warm_trace(device, h.log, h.tm.svc_cfg, controller=h.cm)
        status = run_episode(self, frames)
        h.log("policy_end", status=status, finished=h.finished, t_phys_s=self.world.now,
              detector_assets=getattr(getattr(h, "seg", None), "assets", None),
              gate_timing_ms=h.rb.step_ledger.gate_timing_ms(),
              budget=self.budget.snapshot(), active_anchors=len(self.world.anchors))
        return status
