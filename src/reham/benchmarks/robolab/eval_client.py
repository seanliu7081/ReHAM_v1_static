"""In-process, lockstep ReHAM policy for the official single-environment RoboLab episode loop."""
from __future__ import annotations

import gc
import threading
import time
from pathlib import Path

import numpy as np
import torch
from robolab.core.task.instruction import primary_instruction
from robolab.eval.base_client import InferenceClient

from reham.robots.droid.exceptions import EpisodeStopped
from .camera import CameraGuard, CameraUnavailable


class PolicyEnvironment:
    """Robot/sensor handles and the action handoff. Scoring and stepping belong to RoboLab."""

    def __init__(self, env, publish, require_rgbd):
        self.scene = env.scene
        self.device = env.device
        self.step = publish
        self.require_rgbd = require_rgbd
        raw_max = getattr(env, "max_episode_length", None)
        self._max_episode_length = int(raw_max) if raw_max is not None else None

    @property
    def max_episode_length(self):
        return self._max_episode_length


def _synchronize(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def _env_steps(env):
    return int(env.episode_length_buf[0].item())


class ReHAMInferenceClient(InferenceClient):
    open_loop_horizon = 1

    def __init__(self, args):
        super().__init__()
        self.args = args
        self._cv = threading.Condition()
        self._thread = None
        self._env = self._cfg = self._cameras = None
        self.rb = self.harness = None

    def bind_environment(self, env, env_cfg, scene_dir):
        if env.num_envs != 1:
            raise ValueError("ReHAM requires --num-envs 1 per simulator process")
        self._env, self._cfg = env, env_cfg
        self.scene_dir = Path(scene_dir)

    def begin_episode(self, episode_idx):
        super().begin_episode(episode_idx)
        self._episode_idx = episode_idx
        self.run_dir = self.scene_dir / f"reham_ep{episode_idx}"
        self.start_time = time.monotonic()
        self._release_policy()
        self._issued = self._policy_actions = 0
        self._policy_turn = self._stopped = self._done = self._finishing = False
        self._policy_wall_s = None
        self._host_hold = self._gate_warning = None
        self._settle_positions = []
        self._action = self._error = self.exit_reason = None
        self._cameras = CameraGuard(self._env) if hasattr(self._env, "scene") else None
        self.calibration = self._audit_calibration()
        self._thread = threading.Thread(target=self._worker, name=f"reham-{episode_idx}")
        self._thread.start()

    def _audit_calibration(self):
        return {"live_residual_audit": "skipped", "external_cameras": "authored_static_mounts",
                "wrist_camera": "encoder_fk_and_hand_eye", "robot_base": "configured_fixed_mount"}

    def requested_context_fields(self, available_fields, *, episode_idx):
        return "default" if "default" in available_fields else available_fields[0]

    def add_context(self, context, *, episode_idx):
        self.field, self.instruction = primary_instruction(context)

    def _run_policy(self):
        from reham.robots.droid.droid_sim import DroidSimRobot
        from reham.agent.client import episode_client
        from reham.agent.policy import effective_policy, source_digest
        from reham.perception.segment import Sam3Segmenter
        from reham.robots.droid.reham import ReHAMHarness, run_reham

        device = str(self._env.device)
        if device.startswith("cuda"):
            # CUDA's current device is thread-local, including bare "cuda" allocations in SAM.
            torch.cuda.set_device(device)
        if self._cameras is None:
            raise RuntimeError("DROID policy requires a live RGB-D scene")
        policy_env = PolicyEnvironment(self._env, self._publish, self._cameras.require)
        self.rb = DroidSimRobot(policy_env, downsample_2x=True, fixed_base_from_config=True)
        self.rb.episode_id = self._episode_idx
        astra = episode_client(self.args, self.run_dir)
        policy = effective_policy(self.args)
        seg = Sam3Segmenter(device=device)
        self.harness = ReHAMHarness(self.rb, self.instruction, self.run_dir, astra, seg,
                                    max_wall_s=self.args.max_wall, trace_device=device,
                                    trace_budget_ms=policy.trace_budget_ms)
        self.harness.policy = policy
        self.harness.adapter_sha256 = source_digest(Path(__file__).resolve().parent)
        self.harness.step_owner = "host"
        self.harness.log("external_calibration_audit", calibration=self.calibration)
        for event in self._cameras.events:
            self.harness.log("camera_refresh", **event)
        return run_reham(self.harness)

    def _policy_phase(self):
        try:
            with self._cv:
                self._wait_for_turn()
            self.exit_reason = self._run_policy()
            if self.exit_reason == "model_error" and self.rb.steps == 0:
                error = getattr(self.harness, "model_error", None)
                if error is not None and error.infrastructure:
                    raise error
        except CameraUnavailable as exc:
            # The last command is already acknowledged. Only the original checked
            # terminal latch may be sent after a failed refresh, never another plan.
            self.exit_reason = "infrastructure_error"
            self.harness.finished = False
            self.harness.log("v3_infrastructure_error", error_type=type(exc).__name__, reason=str(exc))
            self.harness.log("policy_end", status=self.exit_reason, finished=False,
                             t_phys_s=self.rb.steps * self.rb.dt_s, detector_assets=self.harness.seg.assets,
                             gate_timing_ms=self.rb.step_ledger.gate_timing_ms(),
                             budget=self.rb.step_gate.budget.snapshot())
        except (MemoryError, OSError, torch.OutOfMemoryError) as exc:
            if self.rb is not None and self.rb.steps > 0 and self.harness is not None:
                self.exit_reason = "infrastructure_error"
                self.harness.log("v3_infrastructure_error", error_type=type(exc).__name__, reason=str(exc))
            else:
                raise

    def _terminal_phase(self):
        """Every subsequent host turn still asks us to choose a physical command."""
        self._finishing = True
        rb = self.rb
        rb.step_queue = rb.step_segment_id = rb.step_candidate_index = None
        rb.step_phase = "terminal_settle"
        self.harness.log("host_settle_begin", policy_status=self.exit_reason)
        while not self._stopped:
            # The official loop exclusively owns env.step and the stop condition.
            # The existing gate retains the load, checks the actual latched drive
            # and waits for the next host turn before running its postcheck.
            tick = rb.step_gate.hold_one(rb.step_phase)
            if not tick.ok:
                # End the gated stream here. Only the simulator host may keep
                # applying this one immutable DROID latch until official freeze.
                # No further policy turns or fabricated admission receipts.
                self._gate_warning = dict(step=rb.steps, reason=tick.reason, executed=tick.executed)
                self._host_hold = np.asarray(rb.hold_action(), dtype=np.float32).reshape(8).copy()
                if not np.isfinite(self._host_hold).all():
                    raise ValueError("non-finite RoboLab terminal hold")
                self.harness.log("host_hold_warning", **self._gate_warning, detail=tick.detail,
                                 command=self._host_hold.tolist())
                return

    def _worker(self):
        try:
            self._policy_phase()
            self._policy_wall_s = time.monotonic() - self.start_time
            self._terminal_phase()
        except EpisodeStopped:
            if not self._finishing:
                self.exit_reason = "environment_terminated"
        except BaseException as exc:
            self._error = exc
        finally:
            try:
                if self.harness is not None:
                    self.harness.close()
                if self.rb is not None:
                    _synchronize(self.rb.device)
            except BaseException as exc:
                if self._error is None:
                    self._error = exc
            finally:
                with self._cv:
                    self._done = True
                    self._cv.notify_all()

    def _wait_for_turn(self):
        self._cv.wait_for(lambda: self._policy_turn or self._stopped)
        if self._stopped:
            raise EpisodeStopped()

    def _publish(self, action):
        # Exactly one outstanding action. The official main loop alone calls env.step().
        if hasattr(action, "detach"):
            action = action.detach().cpu().numpy()
        action = np.asarray(action, dtype=np.float32).reshape(8).copy()
        if not np.isfinite(action).all():
            raise ValueError("policy produced a non-finite joint action")
        _synchronize(self._env.device)
        with self._cv:
            self._action = action
            self._policy_turn = False
            self._cv.notify_all()
            self._wait_for_turn()
        # DroidSimRobot obtains fresh proprioception directly after this acknowledgement.
        return None, None, None, None, None

    def infer(self, obs, instruction, *, env_id=0):
        if env_id != 0:
            raise ValueError("unexpected env_id for single-environment ReHAM policy")
        steps = _env_steps(self._env)
        if steps != self._issued:
            raise RuntimeError(f"RoboLab step counter mismatch: simulator={steps}, published={self._issued}")
        with self._cv:
            if not self._done:
                _synchronize(self._env.device)
                # Kit owns the render loop on this thread. The worker is parked
                # until the three camera buffers have been checked together.
                if not self._finishing and self._cameras is not None:
                    count = len(self._cameras.events)
                    ready = self._cameras.check(steps)
                    if self.harness is not None and len(self._cameras.events) > count:
                        self.harness.log("camera_refresh", **self._cameras.events[-1])
                    if not ready and not self._issued:
                        raise CameraUnavailable("no initial RoboLab workspace observation")
                self._policy_turn = True
                self._cv.notify_all()
                self._cv.wait_for(lambda: self._done or self._action is not None)
            if self._error is not None:
                raise self._error
            if self._done and self._finishing and self._host_hold is not None:
                action = self._host_hold.copy()
            elif self._done or self._action is None:
                raise RuntimeError("host requested an action after the step owner stopped")
            else:
                action, self._action = self._action, None
            if self._finishing:
                self._settle_positions.append(self.rb.eef_pose()[1].copy())
            else:
                self._policy_actions += 1
            self._issued += 1
        return {"action": action, "viz": None}

    def reset(self, *, env_id=None):
        # Official run_episode calls reset in its finally, after stepping/recording.
        if self._thread is not None:
            with self._cv:
                self._stopped = True
                self._cv.notify_all()
            self._thread.join()
            self._thread = None
            if self.rb is not None:
                self.rb.steps = _env_steps(self._env)
                if self._settle_positions:
                    self._settle_positions.append(self.rb.eef_pose()[1].copy())
                # The last published action can physically execute before the
                # evaluator terminates, without another turn to acknowledge it.
                ledger = getattr(self.rb, "step_ledger", None)
                if ledger is not None:
                    ledger.reconcile_terminal(self.rb.steps)
                    ledger.save(self.run_dir / "steps.jsonl")
        super().reset(env_id=env_id)

    def _release_policy(self):
        if self.harness is not None or self.rb is not None:
            # Harness, executor and TRACE hold references to one another. Collect
            # their model and sensor tensors before allocating another episode.
            self.harness = self.rb = None
            gc.collect()
            if str(self._env.device).startswith("cuda"):
                torch.cuda.empty_cache()

    def close(self):
        self.reset()
        self._release_policy()
        self._env = self._cfg = self._cameras = None

    def _settle_audit(self, steps):
        warning = self._gate_warning
        audit = dict(gate_warning=warning, host_only_steps=steps - warning["step"] if warning else 0,
                     host_only_command=self._host_hold.tolist() if warning else None,
                     peak_eef_displacement_m=None, final_eef_displacement_m=None)
        if self._settle_positions:
            positions = np.asarray(self._settle_positions)
            distances = np.linalg.norm(positions - positions[0], axis=1)
            if np.isfinite(distances).all():
                audit.update(peak_eef_displacement_m=float(distances.max()),
                             final_eef_displacement_m=float(distances[-1]))
        return audit

    def episode_metadata(self):
        if self._error is not None:
            raise self._error
        steps = _env_steps(self._env)
        if self._issued != steps or self.rb.steps != steps:
            raise RuntimeError(f"Unaligned final steps: published={self._issued}, robot={self.rb.steps}, env={steps}")
        if not self._env.all_terminated:
            raise RuntimeError("RoboLab exhausted the episode loop without freezing the environment")
        h = self.harness
        ledger = getattr(self.rb, "step_ledger", None)
        return {
            "reham_exit_reason": self.exit_reason,
            "policy_active_steps": self._policy_actions,
            "host_post_policy_steps": steps - self._policy_actions,
            "host_settle_audit": self._settle_audit(steps),
            "policy_finished": bool(getattr(h, "finished", False)),
            # The official writer reserves "policy" for the client name.
            "reham_policy": getattr(h, "policy_manifest", None),
            "policy_steps": ledger.summary(terminal=False) if ledger is not None else None,
            "host_hold_steps": ledger.summary(terminal=True) if ledger is not None else None,
            "host_checked_steps": ledger.checked_terminal_steps() if ledger is not None else 0,
            "wall_s_policy": self._policy_wall_s,
            "reham_steps": steps,
            "reham_model": getattr(h.astra, "model", self.args.model),
            "reham_effort": self.args.effort,
            "reham_instruction_type_requested": self.args.instruction_type[0],
            "reham_calibration": self.calibration,
            "camera_refreshes": self._cameras.events if self._cameras is not None else [],
            "astra": h.astra.stats(),
            "sam3": {"calls": h.seg.calls, "seconds": round(h.seg.seconds, 3),
                     "assets": getattr(h.seg, "assets", None)},
            "trace": h.tm.summary(),
            "wall_s": round(time.monotonic() - self.start_time, 3),
        }

    # The official ABC also supports remote chunk-based inference. This client
    # implements infer() directly using a local, single-action handoff.
    def _unsupported(self, *args, **kwargs):
        raise NotImplementedError("ReHAM uses in-process infer()")

    _extract_observation = _pack_request = _query_server = _unpack_response = _unsupported


def _host_outcome(messages, events, active):
    """Partition recorder evidence after the episode, outside the policy thread."""
    from robolab.core.task.status import EVENT_STATUS_CODES

    def progress(step):
        if step and messages[step - 1]:
            value = messages[step - 1][0].get("score")
            if value is not None and np.isfinite(value):
                return float(value)

    before, after = progress(active), progress(len(messages))
    return dict(progress_at_policy_end=before, progress_at_freeze=after,
                progress_change=after - before if before is not None and after is not None else None,
                events=None if events is None else [
                    e for e in events if active < e["step"] <= len(messages) and e["code"] in EVENT_STATUS_CODES])


def run_reham_episode(env, env_cfg, episode, client, **options):
    from robolab.constants import get_output_dir
    from robolab.eval.episode import run_episode

    if options.get("enable_gt_state"):
        raise ValueError("simulator ground-truth observations are disabled for ReHAM")
    from .eval_output import archive_unfinished_episode
    archive_unfinished_episode(get_output_dir(), episode, primary_instruction(env_cfg.instruction)[1])
    client.bind_environment(env, env_cfg, get_output_dir())
    try:
        results, messages, timing = run_episode(env, env_cfg, episode, client, **options)
    finally:
        # Also covers errors between prepare_episode and the official try/finally.
        if client._thread is not None:
            client.reset()
    from robolab.core.logging.results import get_all_env_events
    metadata = client.episode_metadata()
    recorded = get_all_env_events(env)
    metadata["host_settle_audit"].update(_host_outcome(
        messages, recorded[0] if recorded else None, metadata["policy_active_steps"]))
    results[0].setdefault("episode_metadata", {}).update(metadata)
    return results, messages, timing
