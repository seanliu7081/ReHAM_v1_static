import argparse
import ast
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from reham.agent.policy import MAX_TRACE_BUDGET_MS, Policy, effective_policy
from reham.runtime.config import PROFILES, ROOT, command, profile, validate


@pytest.mark.parametrize("name,task", [("libero", "t00"), ("robolab", "JugsOnShelfTask")])
def test_single_entrypoint_and_worker(name, task, tmp_path):
    args = [sys.executable, str(ROOT / "run.py"), name, "--dry-run", "--task", task]
    launch = json.loads(subprocess.check_output(args, cwd=tmp_path))
    assert launch["profile"] == name
    assert launch["config"] == profile(name)
    argv = launch["argv"]
    assert argv.count("--task") == 1
    if name == "robolab":
        assert "--headless" in argv and "--placement" not in argv
        assert argv[argv.index("--num-runs") + 1] == "1"
        assert [argv[argv.index("--" + key) + 1] for key in ("max-calls", "max-wall", "trace-budget-ms")] == [
            "0", "0", "10000"]
    else:
        from reham.benchmarks.mujoco.runner import parse_args
        opts = parse_args(argv[2:])
        assert not hasattr(opts, "placement")
        assert (opts.max_calls, opts.max_wall, opts.trace_budget_ms) == (50, 600, 2000)
    assert "--realtime-factor" not in argv and "--sim-model-latency" not in argv


def test_configs_are_exclusive_and_overrides_are_explicit():
    assert set(PROFILES) == {"libero", "robolab"}
    for name in PROFILES:
        validate(dict(profile(name), benchmark="another-label"))
        for key in ("placement", "flags", "protocol", "use_f7", "wait_rate"):
            with pytest.raises(ValueError):
                validate({**profile(name), key: True})
        with pytest.raises(ValueError):
            command(name, ["--task", "t00", "--placement=other"])
    args = command("libero", ["--task=t01", "--episode", "7"])
    assert args.count("--episode") == 1 and "7" in args
    with pytest.raises(ValueError):
        validate(dict(profile("robolab"), params_sha256="unexpected"))


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "-inf", "10000.001", "13000"])
def test_invalid_trace_budget_refused_before_worker_and_in_direct_cli(value):
    from reham.benchmarks.mujoco.runner import parse_args
    from reham.benchmarks.robolab.runner import _add_policy_args
    option = "--trace-budget-ms=" + value
    with pytest.raises(ValueError, match="10000.*ms"):
        Policy(trace_budget_ms=float(value))
    for name in PROFILES:
        with pytest.raises(ValueError, match="10000.*ms"):
            command(name, ["--task", "example", option])
    with pytest.raises(SystemExit):
        parse_args(["--task", "t00", "--episode", "0", option])
    parser = argparse.ArgumentParser(allow_abbrev=False)
    _add_policy_args(parser)
    with pytest.raises(SystemExit):
        parser.parse_args([option])


@pytest.mark.parametrize("ms", [0.5, 2500, 10000])
def test_manifest_uses_effective_solver_budget_on_both_drives(ms):
    from reham.benchmarks.mujoco.runner import parse_args
    from reham.benchmarks.robolab.runner import _add_policy_args
    from reham.robots.panda.tracemotion import TraceMotion as PandaTrace
    from reham.robots.droid.tracemotion import TraceMotion as DroidTrace
    parser = argparse.ArgumentParser(allow_abbrev=False)
    _add_policy_args(parser)
    assert Policy().trace_budget_ms == MAX_TRACE_BUDGET_MS == 10000
    expected = Policy(trace_budget_ms=ms).manifest()
    for name in PROFILES:
        args = ["--trace-budget-ms", str(ms), "--max-calls", "0", "--max-wall", "0"]
        argv = command(name, ["--task", "t00", *args])[2:]
        if name == "robolab":
            opts, _ = parser.parse_known_args(argv)
            driver = DroidTrace
        else:
            opts = parse_args(argv)
            driver = PandaTrace
        assert opts.max_calls == opts.max_wall == 0
        manifest = effective_policy(opts).manifest()
        trace = driver(SimpleNamespace(), device="cpu", budget_ms=opts.trace_budget_ms)
        assert manifest == expected
        assert manifest["parameters"]["trace_budget_ms"] == trace.budget_ms == ms
    passthrough = ["--task", "example", "--trace-budget-ms-extra", "12345", "--service", "other"]
    assert command("robolab", passthrough)[-len(passthrough):] == passthrough


def test_both_controllers_use_shared_planning_and_motion():
    from reham.robots.panda import motion as a
    from reham.robots.droid import motion as b
    from reham.robots.panda.tracemotion import TraceMotion as p
    from reham.robots.droid.tracemotion import TraceMotion as d
    from reham.execution import motion
    from reham.robots.panda import harness
    from reham.robots.droid import reham
    from reham.robots.panda.servo import PandaServo
    from reham.robots.droid.reham import ReHAMMotion
    from reham.execution.trace import TraceSession
    from reham.execution.steps import StepCommitGate
    from reham.robots.panda.step_gate import StepCommitGate as OscGate
    from reham.robots.droid.droid_sim import JointGate
    assert harness.Checker is reham.Checker is motion.Checker
    assert harness.Planner is reham.Planner is motion.Planner
    assert p.robot_geometry().ladder["guard"] == d.robot_geometry().ladder["guard"]
    assert p.valid is d.valid and p.svc is d.svc
    for method in ("request", "plan", "_flow", "move", "execute", "drive_guard", "_execute_timed", "defect"):
        assert getattr(p, method) is getattr(d, method) is getattr(TraceSession, method)
    for method in ("observe", "_transit", "_contact", "_attach", "_detach", "_contact_clearances",
                   "_thin_check", "_contact_obstacle", "_failure_details", "segment_evidence"):
        assert getattr(PandaServo, method) is getattr(ReHAMMotion, method), method
        assert getattr(PandaServo, method).__module__.startswith("reham.execution.")
    for method in ("build_scene", "capture", "_lift_heights", "nearest_obstacle", "_remember_free",
                   "_finger", "carve_robot"):
        assert getattr(harness.Harness, method) is getattr(reham.ReHAMHarness, method)
    assert OscGate.commit_one is JointGate.commit_one is StepCommitGate.commit_one
    assert a.DT != b.DT


def test_core_has_no_legacy_or_simulator_imports():
    common = {"world", "execution", "perception", "agent"}
    for f in (ROOT / "src").rglob("*.py"):
        tree = ast.parse(f.read_text(), filename=str(f))
        relative = f.relative_to(ROOT / "src").parts
        shared = relative[0] == "traceplan" or (relative[0] == "reham" and relative[1] in common)
        for node in ast.walk(tree):
            if shared:
                forbidden = {"benchmark", "profile_name", "robot_name", "task_id", "placement",
                             "use_f7", "wait_rate", "enable_review", "reham_profile",
                             "panda", "droid", "libero", "robolab", "robolab120",
                             "libero10_collision", "v3_p22_gpu"}
                if isinstance(node, ast.Attribute):
                    assert node.attr.lower() not in forbidden, (f, node.lineno, node.attr)
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    # These two strings appear in the protocol's evaluator-data denylist.
                    if f.name == "protocol.py" and node.value in ("task_id", "benchmark"):
                        continue
                    assert node.value.lower() not in forbidden, (f, node.lineno, node.value)
            if relative[:2] == ("reham", "robots") and isinstance(node, ast.FunctionDef):
                assert node.name not in {"execute", "_transit", "_contact", "_attach", "_detach",
                                         "_lift_heights", "_retry", "build_scene", "drive_guard"}, (f, node.name)
            if isinstance(node, ast.Import):
                paths = [m.name for m in node.names]
            elif isinstance(node, ast.ImportFrom):
                paths = [node.module or ""]
            else:
                continue
            for path in paths:
                assert path.split(".")[0] not in ("atrace", "reham_robolab"), f
                if shared:
                    assert not path.startswith(("reham.robots", "reham.benchmarks", "reham.runtime.config",
                                                "isaaclab", "mujoco")), f
