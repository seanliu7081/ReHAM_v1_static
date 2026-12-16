"""Run and score one MuJoCo episode with the shared ReHAM agent."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

from .episodes import episode_for, monitor_for, settle
from reham.agent.policy import effective_policy, policy_options, source_digest

ROOT = Path(__file__).resolve().parents[4]


class CapReached(BaseException):
    """The test limit (control time or model calls, evaluator-side): ends the episode as a failure wherever the
    policy is (stepping, planning or waiting for a model answer)."""


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    policy_options(parser)
    parser.set_defaults(trace_budget_ms=2000.)
    parser.add_argument("--task", required=True, help="t00..t09 or stock LIBERO BDDL stem")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--episode", type=int, choices=range(10), help="LIBERO10-Collision episode")
    source.add_argument("--suite", help="stock LIBERO suite")
    parser.add_argument("--suite-root", type=Path, help="stock directory with bddl_files and init_files")
    parser.add_argument("--init", type=int, default=0, help="starting state in the chosen suite")
    parser.add_argument("--instruction", help="override model instruction only, preserving the evaluator")
    parser.add_argument("--gpu", type=int, default=0, help="physical GPU in PCI order")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--video", action="store_true", help="save upright head and wrist RGB")
    parser.add_argument("--max-calls", type=int, default=50)
    parser.add_argument("--max-wall", type=float, default=600.)
    parser.add_argument("--cap-calls", type=int, help="evaluator call cap")
    parser.add_argument("--cap-control-s", type=float, help="evaluator time cap including inference")
    parser.add_argument("--trace-dump-snapshots", action="store_true")
    args = parser.parse_args(argv)
    if args.suite_root is not None and args.suite is None:
        parser.error("--suite-root only applies to stock LIBERO")
    if args.suite is None and args.task not in {f"t{i:02d}" for i in range(10)}:
        parser.error("--episode requires --task t00..t09")
    if args.init < 0 or args.gpu < 0:
        parser.error("GPU and initialization indices must be nonnegative")
    if any(v is not None and (v <= 0 or not math.isfinite(v))
           for v in (args.cap_calls, args.cap_control_s)):
        parser.error("execution budgets must be positive and finite")
    if args.max_calls < 0 or args.max_wall < 0 or not math.isfinite(args.max_wall):
        parser.error("expected nonnegative model call and wall limits (0 means unlimited)")
    return args


def configure_worker(gpu):
    """Select a single rendering and compute device before any CUDA or MuJoCo import."""
    from .devices import apply_episode_scope, scoped_egl_ordinal
    third_party = ROOT / "third_party"
    sys.path[:0] = [str(third_party / name) for name in ("Libero10-Collision", "sam3")
                    if (third_party / name).is_dir()]
    if (third_party / "LIBERO").is_dir():
        os.environ.setdefault("LIBERO_ROOT", str(third_party / "LIBERO"))
    os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("TRITON_CACHE_MANAGER", "traceplan.scoped_cache:EpisodeCacheManager")
    device = apply_episode_scope(gpu)[str(gpu)]
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")
    local_egl = scoped_egl_ordinal(gpu)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(local_egl)
    print(f"Physical GPU {gpu} ({device}), local CUDA 0, EGL {local_egl}", flush=True)


def build_identifier():
    files = [ROOT / "scripts" / "run_panda.py"]
    for package in ("reham", "traceplan"):
        files.extend(sorted((ROOT / "src" / package).rglob("*.py")))
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def warmup(out, trace_device):
    from reham.execution.trace import warm_kernels
    from traceplan.service import TraceService
    started = time.perf_counter()
    metadata = warm_kernels(trace_device)
    TraceService({"device": trace_device, "gpu_trace": True}).warmup()
    metadata["seconds"] = time.perf_counter() - started
    (out / "planning_warmup.json").write_text(json.dumps(metadata))


def main(argv=None):
    args = parse_args(argv)
    configure_worker(args.gpu)
    import cv2
    import numpy as np
    from reham.agent.client import episode_client
    from reham.perception.segment import Sam3Segmenter
    from reham.robots.panda.harness import Harness, _jsonable
    from reham.robots.panda.sim_iface import SimRobot

    from reham.runtime.config import selected
    preset = selected("panda")
    if preset and preset["defaults"].get("suite") != args.suite:
        raise ValueError("environment changed after launch")
    args.trace_device = "cuda:0"
    policy = effective_policy(args)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"{args.task}_ep{args.episode:03d}" if args.suite is None else f"{args.suite}_{args.task}_i{args.init:02d}"
    out = Path(args.out or ROOT / "runs" / f"{name}_{args.effort}_{stamp}")
    out.mkdir(parents=True, exist_ok=False)
    if preset:
        (out / "profile.json").write_text(json.dumps(preset, indent=2))
    (out / "args.json").write_text(json.dumps(vars(args), indent=1, default=str))
    seg = Sam3Segmenter(device="cuda:0")
    seg.load()
    warmup(out, args.trace_device)
    astra = episode_client(args, out)
    frames = []

    # A hard evaluator deadline can also end an in-flight request. The session
    # enforces the hard call cap at the transport boundary before any model call.
    import signal
    import threading
    cap = {"armed": False, "why": None, "t": None, "calls": None}
    main_ident = threading.main_thread().ident

    def cap_fire(why):
        if cap["armed"] and cap["why"] is None:
            cap["why"] = why
            signal.pthread_kill(main_ident, signal.SIGUSR1)

    def on_cap_signal(signum, frame):
        if cap["armed"]:
            cap["armed"] = False
            raise CapReached(cap["why"] or "control_time")

    signal.signal(signal.SIGUSR1, on_cap_signal)
    t_start = time.time()
    build = build_identifier()
    with episode_for(args, ROOT) as (env, obs, manifest):
        language = args.instruction or manifest["language"]
        if args.video:
            # A model-only episode (measure/blocked/time cap) still has a real reset frame.
            frames.append(np.concatenate([cv2.resize(obs[key][::-1], (320, 320)) for key in
                                          ("agentview_image", "robot0_eye_in_hand_image")], axis=1))
        monitor = monitor_for(env, args.suite)
        with monitor:
            first_libero_done_step = None
            settle_steps = 0

            def on_step(robot, ob):
                nonlocal first_libero_done_step
                monitor.sample_endpoint() if args.suite is None else monitor.sample(robot.steps)
                if args.video and robot.steps % 2 == 0:
                    a = ob["agentview_image"][::-1]
                    w = ob["robot0_eye_in_hand_image"][::-1]
                    frames.append(np.concatenate([cv2.resize(a, (320, 320)), cv2.resize(w, (320, 320))], 1))
                if first_libero_done_step is None and env.check_success():
                    first_libero_done_step = robot.steps
            robot = SimRobot(env, on_step=on_step, sync_camera=True)
            robot.episode_id = args.episode if args.episode is not None else args.init
            h = Harness(robot, language, out, astra, seg, max_wall_s=args.max_wall or None,
                        trace_device=args.trace_device, trace_budget_ms=args.trace_budget_ms,
                        trace_dump_snapshots=args.trace_dump_snapshots)
            h.policy = policy
            h.adapter_sha256 = source_digest(Path(__file__).resolve().parent)
            h.cap_calls = args.cap_calls
            h.terminal_observation_steps = preset["terminal_observation_steps"] if preset else 10
            h.ex.on_trajectory = getattr(monitor, "begin", None)
            timer = None
            try:
                # Keep the benchmark's original elapsed-time origin. Defer signal
                # delivery until a fully initialized episode can log the result.
                cap["armed"] = args.cap_control_s is not None
                if args.cap_control_s is not None:
                    remaining = args.cap_control_s - (time.time() - t_start)
                    if remaining <= 0:
                        cap["why"] = "control_time"
                        raise CapReached(cap["why"])
                    h.deadline = time.monotonic() + remaining
                    timer = threading.Timer(remaining, cap_fire, args=("control_time",))
                    timer.daemon = True
                    timer.start()
                status = h.run()
                if status == "cap_model_calls":
                    cap.update(why="model_calls", t=round(time.time() - t_start, 1), calls=len(astra.calls))
                status, settle_steps = settle(h, status)
                cap["armed"] = False
            except CapReached as e:
                status = f"cap_{e}"
                settle_steps = robot.step_ledger.checked_terminal_steps()
                cap.update(t=round(time.time() - t_start, 1), calls=len(astra.calls))
                if not h._events.closed:
                    h.log("end", status=status, timing=h.timing, astra=astra.stats(), cap=cap)
                    h.close_execution()
            finally:
                cap["armed"] = False
                if timer is not None:
                    timer.cancel()
            t_policy = time.time() - t_start
            final_goal = bool(env.check_success())
            success_step = first_libero_done_step
            success = success_step is not None
            col = (monitor.result(raw_goal_success=success, execution_time_s=t_policy, model_queries=len(astra.calls))
                   if args.suite is None else monitor.result(raw_goal_success=success))
    wall = time.time() - t_start
    receipts = robot.step_audit
    with (out / "step_audit.jsonl").open("w") as audit_file:
        for row in receipts:
            audit_file.write(json.dumps(row, default=_jsonable) + "\n")
    robot.step_ledger.save(out / "steps.jsonl")
    summary = {
        "step_audit": robot.audit_summary(),
        "task": args.task, "episode": args.episode, "language": language, "language_original": manifest["language"],
        **({} if args.suite is None else {"suite": args.suite, "init": args.init, "goal": manifest["goal"],
                                          "robot_contacts_over_1mm": col["robot_max_depth"],
                                          "new_object_contacts": col["object_max_depth"]}),
        "step_ledger": robot.step_ledger.summary(),
        "build": build, "motion": "trace", "service_tier": args.service_tier,
        "policy": getattr(h, "policy_manifest", None),
        "policy_active_steps": sum(r.phase != "terminal_settle" for r in robot.step_ledger.receipts if r.executed),
        "terminal_observation_steps": sum(r.phase == "terminal_settle" for r in robot.step_ledger.receipts if r.executed),
        "trace_dump_snapshots": args.trace_dump_snapshots,
        **({"replay_sha256": astra.replay_sha256} if args.replay_responses else {}),
        "status": status,
        "policy_finished": h.finished,
        "success": success, "success_step": success_step,
        "first_libero_done_step": first_libero_done_step, "settle_steps": settle_steps,
        "post_retreat_settled_goal": bool(h.finished and settle_steps == 10 and final_goal),
        "cap": {"control_s": args.cap_control_s, "calls": args.cap_calls,
                "reached": cap["why"] if status.startswith("cap_") else None,
                "at_s": cap["t"], "calls_at_stop": cap["calls"]},
        "scene_collision_free": col.get("scene_collision_free"),
        "added_obstacle_collision_free": col.get("added_obstacle_collision_free"),
        "collision_free_success": success and bool(col.get("scene_collision_free")),
        "colliding_pairs": [{"owners": r.get("owners"), "onsets": r.get("distinct_onset_events"),
                             "max_pen": r.get("max_penetration_m"),
                             "first": next((e for e in col.get("onset_events", [])
                                            if sorted(e.get("owners", [])) == sorted(r.get("owners", []))), None)}
                            for r in col.get("colliding_pairs", [])],
        "allowed_contacts_by_reason": col.get("allowed_contacts_by_reason"),
        "wall_s_policy": round(t_policy, 1), "wall_s_total": round(wall, 1),
        "sim_steps": robot.steps, "sim_time_s": robot.steps * robot.dt_s,
        "model": {"name": astra.model, "effort": args.effort, **astra.stats()}, "timing": h.timing,
        "segmenter": {"calls": seg.calls, "s": round(seg.seconds, 1), "assets": seg.assets},
        "program": h.program, "ledger": h.ledger, "repairs": h.repairs,
        "trace": h.tm.summary() if h.tm is not None else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=_jsonable))
    (out / ("collision.json" if args.suite is None else "contacts.json")).write_text(
        json.dumps(col, indent=1, default=_jsonable))
    if frames:
        # OpenCV can only write MPEG-4 Part 2 here, which browsers / VS Code cannot play: re-encode to H.264
        raw = out / "video_mpeg4.tmp.mp4"
        vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 20,
                             (frames[0].shape[1], frames[0].shape[0]))
        for f in frames:
            vw.write(f[:, :, ::-1])
        vw.release()
        import subprocess
        try:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-crf", "18",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / "video.mp4")],
                           check=True, timeout=300)
            raw.unlink()
        except Exception as e:                     # keep the playable-elsewhere original rather than nothing
            print("video re-encode failed:", repr(e))
            raw.rename(out / "video.mp4")
    print(json.dumps({k: summary[k] for k in ("task", "episode", "status", "success", "success_step",
                                              "scene_collision_free", "wall_s_policy", "sim_steps")}, default=str))
    print("model:", summary["model"])
    print("out:", out)
    if status.startswith("cap_"):
        sys.stdout.flush()
        os._exit(0)          # everything is written; do not wait for a model answer still in flight


if __name__ == "__main__":
    main()
