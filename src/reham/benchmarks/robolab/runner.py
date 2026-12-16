"""Evaluate the shared ReHAM policy with RoboLab's official single-environment runner."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
import traceback


def _add_policy_args(parser):
    from reham.agent.policy import policy_options
    policy_options(parser)
    parser.add_argument("--max-calls", type=int, default=0, help="Model call limit per episode (0 for unlimited)")
    parser.add_argument("--max-wall", type=float, default=0.0, help="Wall seconds per episode (0 for unlimited)")


def _offline_help():
    # Even importing the benchmark package can initialize simulator plugins.
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Regular runs also accept RoboLab evaluation and Isaac Lab AppLauncher options.")
    parser.add_argument("--task", nargs="+", help="Task IDs, e.g. JugsOnShelfTask")
    parser.add_argument("--num-runs", type=int, default=10, help="Episodes per task")
    parser.add_argument("--seed", type=int, default=0, help="Simulator seed")
    parser.add_argument("--num-envs", type=int, choices=(1,), default=1, help="One environment per process")
    parser.add_argument("--instruction-type", choices=("default", "vague", "specific"), default="default")
    parser.add_argument("--output-folder-name", help="Absolute run directory or name under RoboLab output")
    parser.add_argument("--video-mode", choices=("all", "viewport", "sensor", "none"), default="all")
    parser.add_argument("--init-pose-noise", type=float, nargs="+", metavar="X", help="Metres and optional yaw degrees")
    parser.add_argument("--headless", action="store_true", help="Run Isaac Lab without a viewer")
    parser.add_argument("--device", help="Isaac Lab device")
    _add_policy_args(parser)
    parser.print_help()


def main():
    if "-h" in sys.argv or "--help" in sys.argv:
        _offline_help()
        return
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(key, "4")

    import cv2  # noqa: F401 -- must be loaded before Isaac Lab
    from isaaclab.app import AppLauncher
    import robolab.constants as constants
    from robolab.eval.runner import add_common_eval_args, run_evaluation
    from .eval_output import ensure_instruction_protocol

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_common_eval_args(parser)
    _add_policy_args(parser)
    parser.set_defaults(num_runs=10, instruction_type=["default"])
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs != 1 or args.enable_gt_state:
        parser.error("ReHAM requires --num-envs 1 and policy-legal observations")
    if args.instruction_type not in (["default"], ["vague"], ["specific"]):
        parser.error("--instruction-type expects one of default, vague, specific")
    if args.max_calls < 0 or args.max_wall < 0 or not math.isfinite(args.max_wall):
        parser.error("--max-calls and --max-wall must be nonnegative and finite")
    if args.output_folder_name is None:
        suffix = "" if args.instruction_type == ["default"] else "_" + args.instruction_type[0]
        args.output_folder_name = f"{constants.get_timestamp()}_reham{suffix}"
    folder = Path(constants.DEFAULT_OUTPUT_DIR) / args.output_folder_name
    ensure_instruction_protocol(folder, args.instruction_type[0])
    args.enable_cameras = True
    args.multi_gpu = False
    app = AppLauncher(args).app
    try:
        from .env_builder import register_robolab_droid_envs
        from reham.runtime.config import selected
        selected("droid")
        from .eval_client import ReHAMInferenceClient, run_reham_episode

        constants.ENABLE_SUBTASK_PROGRESS_CHECKING = args.enable_subtask
        register_robolab_droid_envs(task_dirs=args.task_dirs, task=args.task)
        run_evaluation(args, policy="reham", client_factory=ReHAMInferenceClient,
                       episode_runner=run_reham_episode)
    except BaseException:
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    app.close()
