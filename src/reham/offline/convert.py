"""Convert recorded model replies to the common compact schema without executing them."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re


def _vector(seq):
    if any(type(x) not in (float, int) or not math.isfinite(x) for x in seq):
        raise ValueError("expected finite recorded coordinates")
    return ",".join(map(str, seq))


def _op(command):
    skill = command["skill"]
    if skill in ("open", "close"):
        return skill
    if skill == "wait":
        return "wait " + str(command["steps"])
    kind = {"contact": "C", "transit": "T"}[command["profile"]]
    ref = {"move_to_pose": "", "move_relative": "d ", "approach": "a "}[skill]
    text = f"{kind} {ref}" + _vector(command["xyz_m"])
    q = command["quaternion_wxyz"]
    if q is not None:
        # The recorded structured parser normalized any nonzero hand quaternion.
        norm = math.hypot(*q)
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError("invalid recorded quaternion")
        text += " q=" + _vector([x/norm for x in q])
    return text


def _segment(segment):
    text = " | ".join(_op(c) for c in segment["candidates"])
    obj, check = segment["object"], segment["checkpoint"]
    if obj is not None:
        text += " obj=" + obj
    if check is not None:
        text += " " + {"observe": "@obs", "held": "@held", "released": "@rel"}[check["state"]]
        if check["object"] != obj:
            text += "=" + (check["object"] or "")
    return text


def _measurement(item):
    # Historical three-view tool calls provided feedback only.
    line = f'{item["id"]}: inspect {item["kind"]} {item["view"]}'
    if item["pixel"] is not None:
        line += " " + _vector(item["pixel"])
    if item["region"] is not None:
        line += " box=" + _vector(item["region"])
    if item["query"] is not None:
        line += " q=" + item["query"]
    return line


def convert_three_view(reply):
    if set(reply) != {"status", "why", "measurements", "segments", "obstacle_map"}:
        raise ValueError("expected a raw three-view response")
    if (reply["status"] == "measure") != bool(reply["measurements"]):
        raise ValueError("mixed historical action and measurement batch")
    route = reply["obstacle_map"]
    boxes = None if route is None else {
        "c": route["clearance_m"],
        "b": [b["lower_xyz_m"] + b["upper_xyz_m"] for b in route["avoid_boxes"]],
    }
    status = {"execute": "exec", "finish": "done", "blocked": "block", "measure": "meas"}
    return dict(s=status[reply["status"]], why=reply["why"], boxes=boxes,
                meas=[_measurement(m) for m in reply["measurements"]],
                ops=[_segment(s) for s in reply["segments"]])


def convert_p22(reply):
    if set(reply) != {"s", "why", "meas", "ops", "boxes"}:
        raise ValueError("expected a raw compact response")
    # Only the camera token is renamed. Preserve object names, coordinates and mask queries.
    pattern = r"^(\s*[^:]+:\s*(?:(?:point|surface|segment)\s+)?)ext(?=\s|$)"
    return dict(reply, meas=[re.sub(pattern, r"\1external", row) for row in reply["meas"]])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="JSON/JSONL stream or model directory for one episode")
    parser.add_argument("output", type=Path, help="new JSON or JSONL file")
    parser.add_argument("--format", choices=("p22", "three-view"), required=True)
    args = parser.parse_args(argv)
    path = args.source
    if path.is_dir():
        rows = [json.loads(f.read_text()) for f in sorted(path.glob("*.response.json"))]
    elif path.suffix == ".jsonl":
        rows = [json.loads(row) for row in path.read_text().splitlines() if row.strip()]
    else:
        rows = json.loads(path.read_text())
        if isinstance(rows, dict):
            rows = [rows]
    if not rows:
        parser.error("no replies found")
    convert = {"p22": convert_p22, "three-view": convert_three_view}[args.format]
    converted = [convert(row.get("output", row)) for row in rows]
    with args.output.open("x", encoding="utf-8") as out:
        if args.output.suffix == ".jsonl":
            for row in converted:
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=out)
        else:
            json.dump(converted, out, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
