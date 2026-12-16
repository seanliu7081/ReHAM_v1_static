#!/usr/bin/env python3
"""Compare completed RoboLab runs to the host recorder, outside the policy process.

Only the arm and the gripper motor are used to reconstruct online observations.
The five other joints are post-run measurements for checking the linkage model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from reham.offline.evidence import require, rows
from reham.robots.droid.droid_model import DEFAULT_ASSET, DroidRobotModel
from validate_one_system import MATRIX, check_run


def joint_order(log):
    """Map the host joint table to the geometry asset. Never infer order from width."""
    with np.load(DEFAULT_ASSET, allow_pickle=False) as data:
        names = json.loads(str(data["meta_json"]))["joint_order"]
    # The action table also lists finger_joint, with a different index.
    header = r"^\| *Index *\| *Name *\| *Stiffness *\|[^\n]*\n[-+]+\n"
    blocks = re.findall(header + r"((?:\|[^\n]*\n)+)", log, re.MULTILINE)
    pattern = r"^\| *(\d+) *\| *([a-zA-Z_]\w*) *\|"
    table = [(name, int(i)) for block in blocks for i, name in re.findall(pattern, block, re.MULTILINE)
             if name in names]
    indices = dict(table)
    require(len(table) == len(indices) == len(names) == 13 and set(indices.values()) == set(range(13)),
            "missing, duplicate or invalid host joint indices")
    return [indices[name] for name in names]


def observations(robot, steps, actions, native):
    """Check all actions, including the last action without a policy callback."""
    count = len(steps)
    require(count and native.shape == (count, 13) and np.isfinite(native).all(), "invalid recorded joints")
    require(actions.shape == (count, 8) and np.isfinite(actions).all()
            and np.array_equal(actions, [step["command"] for step in steps]), "host action mismatch")
    slide = robot.f_eff_from_theta(native[:, 7])
    q = np.column_stack((native[:, :7], slide, -slide))
    for k, step in enumerate(steps):
        if step["acknowledged"]:
            require(np.array_equal(step["measured"], q[k]), f"feedback mismatch on step {k + 1}")
        else:
            require(k == count - 1 and step["interrupted"] and step["measured"] is None,
                    "missing or fabricated observation")
    return q


def pad_gap(robot, fk):
    """Minimum distance between inner pad planes along the gripper's local Y axis."""
    R, p = fk
    base = robot.body_names.index("base_link")

    def coordinates(side):
        i = robot.body_names.index(side + "_pad_tip")
        vertices = np.concatenate([v for v, _ in robot.body_meshes[i]]).astype(float)
        axis = R[:, base, :, 1]
        projected = np.einsum("nij,ni->nj", R[:, i], axis)
        offset = np.einsum("ni,ni->n", p[:, i] - p[:, base], axis)
        return projected @ vertices.T + offset[:, None]

    return coordinates("left").min(axis=1) - coordinates("right").max(axis=1)


def geometry(robot, native, q, transfer):
    """Replay the full linkage for diagnostics, retaining every recorded angle."""
    reference = robot.fk(native, reference=True)
    calculated = robot.fk(native)
    error = max(float(np.abs(a - b).max()) for a, b in zip(reference, calculated))
    require(error <= 2.e-13, "native FK mismatch")
    observed = pad_gap(robot, reference)
    motor = robot.opening_from_theta(native[:, 7])
    delta = (observed - motor) * 1000.
    peak = int(np.argmax(np.abs(delta)))
    result = dict(compiled_fk=robot._chain.compiled, max_fk_error=error,
                  linkage_max_mrad=float(np.max(np.abs(native[:, 7:] - robot._expand_q13(q)[:, 7:])) * 1000.),
                  peak_step=peak + 1, peak_gap_delta_mm=float(delta[peak]),
                  motor_gap_mm=float(motor[peak] * 1000.), native_pad_gap_mm=float(observed[peak] * 1000.))
    if transfer is not None:
        start, stop = transfer["held"], transfer["opening"]
        require(0 < start < stop <= len(native), "invalid carrying interval")
        carried = np.abs(delta[start-1:stop-1])
        result.update(held_steps=len(carried), held_gap_abs_mm=dict(
            zip(("p50", "p95", "max"), np.percentile(carried, [50, 95, 100]).tolist())))
    return result


def audit(folder, case):
    import h5py

    run = MATRIX[case]["robolab"]
    directory = folder / case / "robolab"
    report = check_run(directory, case, "robolab")
    order = joint_order(directory.with_suffix(".log").read_text(errors="replace"))
    task = directory / run.task
    steps = rows(task / f"reham_ep{run.episode}" / "steps.jsonl")
    with h5py.File(task / f"run_{run.episode}.hdf5", "r") as file:
        data = file["data/demo_0"]
        native = np.asarray(data["states/articulation/robot/joint_position"], dtype=float)
        actions = np.asarray(data["actions"], dtype=float)
    require(native.shape == (len(steps), len(order)), "unexpected host joint dimensions")
    native = native[:, order]
    robot = DroidRobotModel()
    q = observations(robot, steps, actions, native)
    return dict(policy_sha256=report["policy_sha256"], task=run.task, matched_actions=len(steps),
                matched_feedback=sum(s["acknowledged"] for s in steps),
                **geometry(robot, native, q, report["transfer"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="validation output directory")
    parser.add_argument("--case", choices=tuple(MATRIX))
    args = parser.parse_args()
    selected = [args.case] if args.case else MATRIX
    print(json.dumps({case: audit(args.folder, case) for case in selected}, indent=2, allow_nan=False))
