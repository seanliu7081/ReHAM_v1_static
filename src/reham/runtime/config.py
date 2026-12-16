"""Environment selection and native interpreter routing. There is a single policy factory."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from reham.agent.policy import policy_options

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs"
PROFILES = {p.stem: p for p in sorted(CONFIGS.glob("*.json"))}
RUNNERS = {"mujoco": ("run_panda.py", "panda", "policy"),
           "isaaclab": ("eval_robolab.py", "droid", "host")}
ENV_FIELDS = {"benchmark", "simulator", "robot", "control_hz", "step_owner", "terminal_observation_steps", "defaults"}
ENV_DEFAULTS = {"episode", "trace-budget-ms", "num-runs", "seed", "instruction-type", "headless",
                "max-calls", "max-wall", "cap-calls", "cap-control-s"}


def profile(name):
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r}")
    spec = json.loads(PROFILES[name].read_text())
    validate(spec)
    return spec


def validate(spec):
    """The benchmark name is a label. Check physical compatibility and transport constraints."""
    if set(spec) != ENV_FIELDS or not set(spec["defaults"]) <= ENV_DEFAULTS:
        raise ValueError("unexpected or missing environment settings")
    if spec["simulator"] not in RUNNERS:
        raise ValueError("unknown simulator")
    _, robot, owner = RUNNERS[spec["simulator"]]
    if spec["robot"] != robot or spec["step_owner"] != owner:
        raise ValueError("robot or step owner incompatible with the simulator")
    if not math.isfinite(spec["control_hz"]) or spec["control_hz"] <= 0:
        raise ValueError("expected positive control frequency")
    tail = spec["terminal_observation_steps"]
    if not isinstance(tail, int) or tail < 0:
        raise ValueError("invalid terminal observation window")
    if owner == "host" and tail:
        raise ValueError("this lockstep host pauses during inference and owns the terminal window")


def validate_worker(spec):
    from importlib import import_module
    dt = import_module(f"reham.robots.{spec['robot']}.motion").DT
    if abs(dt * spec["control_hz"] - 1.) > 1e-8:
        raise ValueError("mismatched control frequency")


def interpreter(robot):
    override = os.environ.get(f"REHAM_{robot.upper()}_PYTHON")
    if override:
        return Path(override).expanduser().absolute()
    local = ROOT / f".venv-{robot}" / "bin" / "python"
    return local


def command(name, args):
    spec = profile(name)
    robot = spec["robot"]
    runner, _, owner = RUNNERS[spec["simulator"]]
    flags = {arg.split("=", 1)[0] for arg in args if arg.startswith("--")}
    fixed = {"--placement", "--suite", "--suite-root", "--features", "--protocol", "--init",
             "--local-standoff-recert", "--sim-model-latency", "--realtime-factor"}
    if fixed & flags:
        raise ValueError(f"{', '.join(sorted(fixed & flags))} conflicts with profile {name}")
    if "--task" not in flags and not {"-h", "--help"}.intersection(args):
        raise ValueError("select at least one task with --task")
    # Reject invalid shared options even in a preview, before loading any simulator.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    policy_options(parser)
    try:
        parser.parse_known_args(args)
    except argparse.ArgumentError as exc:
        raise ValueError(str(exc)) from None
    cmd = [str(interpreter(robot)), str(ROOT / "scripts" / runner)]
    defaults = dict(spec["defaults"])
    if owner == "host":
        # Keep all new runs local even when the benchmark package lives elsewhere.
        from datetime import datetime, timezone
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        defaults["output-folder-name"] = str(ROOT / "runs" / f"{name}_{stamp}")
    for key, value in defaults.items():
        option = "--" + key
        if option not in flags and value is not False:
            cmd.append(option)
            if value is not True:
                cmd.append(str(value))
    return cmd + list(args)


def selected(robot):
    """Check the resolved preset in the worker, after simulator-specific device setup."""
    name = os.environ.get("REHAM_PROFILE")
    if name:
        spec = profile(name)
        if spec["robot"] != robot:
            raise ValueError("profile and worker do not match")
        validate_worker(spec)
        return spec
    return None
