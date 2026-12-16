"""Cross-profile contracts that must survive changes to the shared Panda controller."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from reham.benchmarks.mujoco.episodes import settle
from reham.benchmarks.mujoco.runner import parse_args
from reham.robots.panda.tracemotion import TraceMotion
from reham.agent.actions import compile_dsl
from reham.execution.steps import TickResult


def test_panda_trace_configuration():
    cfg = TraceMotion(SimpleNamespace(), device="cpu").svc_cfg
    assert cfg["zone_acceptance"] and cfg["contact_companions"] and cfg["clip_standoff"]
    assert "legacy_arm_tube_credit" not in cfg
    assert cfg["allow_flat_harness_terms"]


def test_static_budget_defaults():
    args = parse_args(["--task", "t00", "--episode", "0"])
    assert (args.max_calls, args.max_wall, args.trace_budget_ms) == (50, 600, 2000)


def test_inline_anchor_preserves_wire_index_and_successor_policy(monkeypatch):
    from reham.execution.ownership import StaticScene
    from reham.execution.engine import execute_segment
    from reham.execution.batch import ActionBatch

    wire = dict(s="exec", why="bind", boxes=None, meas=["a: external 23,35", "b: wrist 29,41"],
                ops=["T @a+0,0,.06 | T @b+0,0,.06", "C @b+0,0,0"])
    batch = ActionBatch.parse(compile_dsl(wire, frame_id=19, views={"external": (512, 512), "wrist": (512, 512)}), 19)
    motion = SimpleNamespace(rb=SimpleNamespace(steps=0), h=SimpleNamespace(held=None))
    world = StaticScene(motion, SimpleNamespace(dt_s=.05, views={}), {"b": {"xyz_m": [.2, .1, .8]}})
    first, second = world.bind(batch, [dict(id="a", status="failed", reason="no_depth")])
    drive = Mock(return_value=dict(candidate=0, actions=0, ok=False, reason="no_path"))
    monkeypatch.setattr("reham.execution.engine.execute_group", drive)
    result = execute_segment(motion, first, next_segment=second)
    assert result["candidate"] == 1
    assert result["rejections"][0]["reason_detail"] == "no_depth"
    sent = drive.call_args
    assert sent.args[1]["_candidate_indices"] == [1]
    np.testing.assert_allclose(sent.args[1]["candidates"][0]["xyz_m"], [.2, .1, .86])
    assert sent.kwargs["next_segment"] is second
    assert batch.segments[0]["candidates"][1]["xyz_m"] is None
    assert second["candidates"][0]["anchor_id"] == "b"


def test_terminal_settle_uses_checked_gate():
    gate = SimpleNamespace(hold_one=Mock(return_value=TickResult(True, True, "ok", {})))
    rb = SimpleNamespace(hold=Mock(), step_gate=gate)
    h = SimpleNamespace(rb=rb, placement="v3_p22_gpu", close_execution=Mock())
    assert settle(h, "finished") == ("finished", 10)
    rb.hold.assert_not_called()
    assert gate.hold_one.call_count == 10
    assert all(c.args == ("terminal_settle",) for c in gate.hold_one.call_args_list)
    h.close_execution.assert_called_once()
