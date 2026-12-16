"""Official host encoder logs are comparison data only."""
import json
from pathlib import Path
import runpy

import numpy as np
import pytest

from reham.robots.droid.droid_model import DEFAULT_ASSET, DroidRobotModel


audit = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/audit_droid_encoders.py"))


@pytest.fixture(scope="module")
def robot():
    return DroidRobotModel()


@pytest.fixture()
def record(robot):
    theta = np.array([0., .4, .35, 0.])
    native = np.column_stack((np.tile(robot.init_q7, (4, 1)), theta[:, None] * robot.mimic_mult))
    actions = np.zeros((4, 8))
    feedback = robot.full_q(native[:, :7], robot.f_eff_from_theta(theta))
    steps = [dict(command=a.tolist(), acknowledged=k != 3, interrupted=k == 3,
                  measured=feedback[k].tolist() if k != 3 else None) for k, a in enumerate(actions)]
    return steps, actions, native


def test_order_uses_articulation_names_and_ignores_action_table():
    with np.load(DEFAULT_ASSET, allow_pickle=False) as f:
        names = json.loads(str(f["meta_json"]))["joint_order"]
    header = "| Index | Name | Stiffness | Damping |\n+-----+\n"
    body = "".join(f"| {i} | {name} | 0 | 0 |\n" for i, name in enumerate(names[::-1]))
    other = "+---+\n| Index | Name | Dimension |\n+---+\n| 1 | finger_joint | 1 |\n"
    order = audit["joint_order"]
    assert order(header + body + other) == list(reversed(range(13)))
    for bad in (body.replace(names[9], names[10]), body.replace("| 12 |", "| 11 |"),
                body.replace(names[2], "missing"), "", body + body):
        with pytest.raises(ValueError, match="host joint"):
            order(header + bad + other)


def test_follower_discrepancy_is_measured_offline_only(robot, record):
    steps, commands, native = record
    motor = audit["observations"](robot, steps, commands, native)
    transfer = dict(held=2, opening=4)
    expected = audit["geometry"](robot, native, motor, transfer)
    native[1, 10] += .04
    changed = audit["observations"](robot, steps, commands, native)
    np.testing.assert_array_equal(motor, changed)
    result = audit["geometry"](robot, native, changed, transfer)
    assert result["held_steps"] == 2 and result["peak_step"] == 2
    # Cross-check the host projection by transforming the full meshes to base_link.
    rotation, position = robot.fk(native[1:2], reference=True)
    R, p = rotation[0], position[0]
    base = robot.body_names.index("base_link")

    def pad(side):
        i = robot.body_names.index(side + "_pad_tip")
        vertices = np.concatenate([v for v, _ in robot.body_meshes[i]])
        return ((vertices @ R[i].T + p[i] - p[base]) @ R[base])[:, 1]

    gap = (pad("left").min() - pad("right").max()) * 1000
    assert result["native_pad_gap_mm"] == pytest.approx(gap, abs=1.e-9)
    assert result["held_gap_abs_mm"]["max"] > expected["held_gap_abs_mm"]["max"]
    assert result["linkage_max_mrad"] == pytest.approx(40.)
    assert result["max_fk_error"] <= 2.e-13
    assert steps[-1]["measured"] is None


@pytest.mark.parametrize("fault", ["last_command", "measured", "joint", "motor", "nonfinite",
                                   "partial", "unknown", "synthetic"])
def test_corrupt_or_fabricated_measurement_is_rejected(robot, record, fault):
    steps, commands, native = record
    if fault == "last_command":
        commands[-1, 1] = .001
    elif fault == "measured":
        steps[0]["measured"][8] += .00001
    elif fault == "joint":
        native[1, 2] += .001
    elif fault == "motor":
        native[1, 7] += .001
    elif fault == "nonfinite":
        native[-1, 12] = np.nan
    elif fault == "partial":
        native = native[:, :9]
    elif fault == "unknown":
        steps[1].update(measured=None, acknowledged=False, interrupted=True)
    else:
        steps[-1]["measured"] = steps[-2]["measured"]
    with pytest.raises(ValueError):
        audit["observations"](robot, steps, commands, native)
