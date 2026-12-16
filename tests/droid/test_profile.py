"""Fixed C parameters and wire contract from the seed-0 paired reference run."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from reham.robots.droid import config, protocol
from reham.agent import protocol as common, session
from reham.world import visibility
from traceplan.clearance import DEFAULT_TRACKING


def test_reference_settings_and_wire_contract():
    ref = Path(__file__).parents[1] / "fixtures/one_system/robolab_c.json"
    reference = json.loads(ref.read_text())
    assert reference["mode"] == "C"
    assert not any(hasattr(config, name) for name in ("FLAGS", "FEATURES", "version", "params"))
    from dataclasses import asdict
    for key, name in {"F0": "CLOSE_GATE", "F1": "SELF_CLEARANCE", "F2": "CONTACT_LEASH",
                      "F4": "THIN_ATTACH", "F5": "LIMIT_ESCAPE", "F7": "SELF_COLLISION_ESCAPE",
                      "F8": "ZONE_GUARD_ALIGN", "F9": "LIMIT_PIN_ESCAPE"}.items():
        calibration = asdict(DEFAULT_TRACKING if key == "F8" else getattr(config, "P_" + name))
        if key == "F1":
            # Visibility is shared, joint-speed limits come from the drive.
            calibration.update(offtable_occ_dz_m=visibility.OFF_TABLE_HEIGHT,
                               free_ray_dz_m=visibility.FREE_RAY_HEIGHT,
                               r_mount_m=visibility.MOUNT_RADIUS)
        historical = reference["params"][key].copy()
        # The fixed controller has no legacy mode switches or unused sampling fields.
        removed = {
            "F7": {"dip_m": .0005, "trace_relief_max": 32},
            "F9": {"hold_gain": .1, "hold_residual": True, "prompt_addendum": False},
        }.get(key, {})
        for field, value in removed.items():
            assert historical.pop(field) == value and field not in calibration
        assert json.loads(json.dumps(calibration)) == historical
    assert set(reference["params"]) == {"F0", "F1", "F2", "F3", "F4", "F5", "F7", "F8", "F9", "P1", "P2", "T1"}
    assert hashlib.sha256(json.dumps(reference["params"], sort_keys=True).encode()).hexdigest() == "698630dabbebf939c6da0b70392cef246be7bfd6f66188efd931940a5e62e917"
    assert session.AgentProtocol is common.AgentProtocol
    assert protocol.Calibration is common.Calibration
    assert "three_view" not in common.INSTRUCTIONS
    assert set(common.harness_schema()["properties"]) == {"s", "why", "meas", "ops", "boxes"}
    wire = json.dumps([common.INSTRUCTIONS, common.harness_schema()], sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(wire.encode()).hexdigest() == common.protocol_hash()


def test_cli_help_needs_only_standard_library():
    script = Path(__file__).resolve().parents[2] / "scripts" / "eval_robolab.py"
    result = subprocess.run([sys.executable, "-I", "-B", "-S", str(script), "--help"],
                            capture_output=True, text=True, check=True)
    assert "RoboLab" in result.stdout and "--replay-responses" in result.stdout and "--task" in result.stdout

def test_frozen_robolab_manipulation_replies():
    """The reference covers one block only, with a distinct observation boundary."""
    from reham.agent.actions import compile_dsl
    from reham.agent.client import FrozenReplies
    from reham.execution.batch import ActionBatch

    path = Path(__file__).parents[1] / "fixtures/manipulation/robolab.jsonl"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "0bf58b679c4bd19a39df3193e16c5569a72a4c3380a607ccd0b994f091fb12d5"
    replies = FrozenReplies(path).answers
    assert [item["s"] for item in replies] == ["meas", "exec", "exec", "block"]
    views = {name: (360, 640) for name in ("left", "right", "wrist")}
    measure, pick, place, stop = [
        ActionBatch.parse(compile_dsl(reply, frame_id=i, views=views), i) for i, reply in enumerate(replies)
    ]
    assert len(measure.measurements) == 5 and not measure.actions
    for batch, gripper, checkpoint in ((pick, "close", "held"), (place, "open", "released")):
        transit, approach, grip, lift = batch.actions
        assert transit.candidates[0].profile == "transit"
        assert approach.candidates[0].profile == "contact"
        assert grip.candidates[0].gripper == gripper
        assert lift.candidates[0].target.xyz_m[2] > 0 and lift.checkpoint == checkpoint
    assert not stop.actions and not stop.measurements
