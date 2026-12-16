"""Real Panda OSC and calibrated RGB-D smoke test under OSMesa software rendering.

Opt in with REHAM_MESA_SMOKE=1. The child process has no CUDA devices, never
loads SAM or a live client and does not invoke the benchmark evaluator.
"""
from ctypes.util import find_library
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]


def _run(profile, work):
    from reham.benchmarks.mujoco.devices import apply_software_scope
    apply_software_scope()
    from reham.benchmarks.mujoco.episodes import episode_for, settle
    from reham.benchmarks.mujoco.runner import parse_args
    from reham.robots.panda.harness import Harness
    from reham.agent.client import FrozenReplies
    from reham.robots.panda.sim_iface import SimRobot
    from reham.runtime.config import command, validate, profile as preset
    if profile == "stock":
        args = parse_args(["--task", "put_the_bowl_on_the_plate", "--suite", "libero_goal"])
    else:
        name, task = "libero", "t00"
        validate(preset(name))
        args = parse_args(command(name, ["--task", task])[2:])
    replies = work / "wire.json"
    replies.write_text(json.dumps([
        dict(s="exec", why="check sensors and OSC", meas=[], ops=["wait 1"], boxes=None),
        dict(s="done", why="end of smoke test", meas=[], ops=[], boxes=None),
        dict(s="done", why="confirm review", meas=[], ops=[], boxes=None),
    ]))
    client = FrozenReplies(replies, max_calls=3)
    with episode_for(args, ROOT) as (env, _, manifest):
        robot = SimRobot(env, sync_camera=True)
        out = work / "episode"
        h = Harness(robot, manifest["language"], out, client, None, trace_device="cpu",
                    log_images=False, max_wall_s=80)
        try:
            status = h.run()
            events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
            assert status == "finished", events[-4:]
            assert len(client.calls) == 3 and client.stats()["live_model_calls"] == 0
            assert len(h.ledger) == 1 and h.ledger[0]["reason"] == "wait_elapsed", h.ledger
            review, = [e["feedback"] for e in events if e["event"] == "v3_finish_settle_review"]
            assert review["held_steps"] == 40 and review["held_s"] == 2.
            retract = review.get("clear_view_retract")
            if retract:
                assert retract["result"] == "arrived" and 0 < retract["rise_m"] <= .112
            assert robot.steps == 1 + (retract["steps"] if retract else 0) + 40
            assert h.tm.svc_cfg["zone_acceptance"] is True
            expected = robot.steps + 10
            assert settle(h, status) == ("finished", 10)
            assert robot.steps == len(robot.step_audit) == expected
            assert robot.step_ledger.summary() == dict(issued=expected, executed=expected,
                                                        acknowledged=expected, unresolved=0)
            assert all(r.phase == "terminal_settle" for r in robot.step_ledger.receipts[-10:])
            assert robot.audit_summary()["unguarded_steps"] == 0
        finally:
            h.close_execution()


@pytest.mark.skipif(os.environ.get("REHAM_MESA_SMOKE") != "1", reason="opt-in software OSMesa integration test")
@pytest.mark.parametrize("profile", ["libero", "stock"])
def test_panda_mesa(profile, tmp_path):
    if not find_library("OSMesa"):
        pytest.skip("OSMesa unavailable")
    third = ROOT / "third_party"
    paths = os.pathsep.join(map(str, (ROOT / "src", third / "Libero10-Collision")))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", NUMBA_DISABLE_CUDA="1",
               LIBGL_ALWAYS_SOFTWARE="1", PYOPENGL_PLATFORM="osmesa", MUJOCO_GL="osmesa",
               PYTHONPATH=paths, LIBERO_ROOT=str(third / "LIBERO"), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
               XDG_CACHE_HOME=str(tmp_path / "cache"), HOME=str(tmp_path), TMPDIR=str(tmp_path),
               NUMBA_CACHE_DIR=str(tmp_path / "numba"))
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), profile, str(tmp_path)],
                   cwd=tmp_path, env=env, check=True, timeout=150)


if __name__ == "__main__":
    _run(sys.argv[1], Path(sys.argv[2]))
