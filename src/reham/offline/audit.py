"""Compare historical parser semantics on archived observations. No model calls or simulator steps."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from reham.agent.actions import compile_batch
from .convert import convert_three_view, convert_p22


# Run the archived implementation in a separate interpreter. Loading by directory keeps archived
# module objects and optional dependencies out of the current production package.
_REFERENCE = """
from pathlib import Path
import sys, json
sys.path.insert(0, str(Path(sys.argv[1]).resolve() / "src"))
if sys.argv[2] == "three-view":
    from reham.robots.droid.protocol import validate_contract as parse
else:
    from reham.robots.panda.v3_turbo_protocol import compile_dsl as parse
for line in sys.stdin:
    raw, opts = json.loads(line)
    try:
        output = parse(raw, **opts)
    except ValueError as e:
        output = {"error": str(e)}
    print(json.dumps(output, separators=(",", ":")))
"""


def _same(x, y):
    if isinstance(x, dict):
        return isinstance(y, dict) and x.keys() == y.keys() and all(_same(v, y[k]) for k, v in x.items())
    if isinstance(x, (list, tuple)):
        return isinstance(y, (list, tuple)) and len(x) == len(y) and all(_same(a, b) for a, b in zip(x, y))
    if isinstance(x, float):
        return isinstance(y, (int, float)) and abs(x-y) <= 1e-12
    return x == y


def _semantic(answer, batch=None):
    """Project the typed batch to the normalized execution fields that were available in the archive."""
    if batch is None:
        segments, queries = answer["segments"], answer["measurements"]
    else:
        queries, segments = list(batch.measurements), list(batch.segments)
    for query in queries:
        query.pop("read_only", None)
    for segment in segments:
        for c in segment["candidates"]:
            # Historical C moves ignored this placeholder. Wait duration is significant.
            if c["profile"] == "contact" and c["skill"] not in ("wait", "set_gripper") and c["max_steps"] == 80:
                c["max_steps"] = None
            if c.get("anchor_id") is None:
                c.pop("anchor_id", None)
                c.pop("offset_xyz_m", None)
    return dict(status=answer["status"], segments=segments, measurements=queries, obstacle_map=answer["obstacle_map"],
                why=answer["why"])


def recorded(path, kind):
    request_path = path.with_name(path.name.replace(".response.", ".request."))
    request = json.loads(request_path.read_text())
    response = json.loads(path.read_text())
    parts = request["input"][-1]["content"]
    fields = json.loads(parts[0]["text"])
    cameras = fields["geometry"]["cameras"]
    image = fields["geometry"]["image"]
    shape = image["height"], image["width"]
    opts = dict(frame_id=fields["frame_id"], image_shape=shape)
    if kind == "p22":
        caps = fields["context"]["capabilities"]
        opts.update(active_anchors=caps["active_anchors"], down0_hand_wxyz=caps["down0_hand_wxyz"])
    names = [part["file"] for part in parts if part["type"] == "input_image"]
    complete = len(names) == len(cameras) and all((path.parent / Path(name).name).is_file() for name in names)
    return response["output"], opts, {k: shape for k in cameras}, complete


def audit(paths, kind, baseline):
    convert = {"three-view": convert_three_view, "p22": convert_p22}[kind]
    files = sorted({f.resolve() for path in paths for f in path.rglob("*.response.json")})
    if not files:
        raise ValueError("no recorded responses")
    rows = [recorded(f, kind) for f in files]
    wire = "".join(json.dumps([raw, opts], sort_keys=True) + "\n" for raw, opts, _, _ in rows)
    old = subprocess.run([sys.executable, "-B", "-c", _REFERENCE, str(baseline), kind],
                         input=wire, text=True, check=True, capture_output=True)
    results = [json.loads(s) for s in old.stdout.splitlines() if s.startswith("{")]
    count, errors = Counter(matched=0), []
    for path, (raw, opts, views, complete), before in zip(files, rows, results, strict=True):
        args = dict(opts)
        del args["image_shape"]
        count["complete_images"] += int(complete)
        try:
            answer, batch = compile_batch(convert(raw), views=views, **args)
        except ValueError as exc:
            if "error" in before:
                count["both_rejected"] += 1
                continue
            errors.append((str(path), str(exc)))
            continue
        if "error" in before:
            errors.append((str(path), "previously rejected: " + before["error"]))
            continue
        actual = _semantic(answer, batch)
        expected = _semantic(before)
        if _same(actual, expected):
            count["matched"] += 1
        else:
            errors.append((str(path), [name for name in expected if not _same(actual[name], expected[name])]))
            continue
        count[answer["status"]] += 1
        count["measurements"] += len(answer["measurements"])
        count["candidates"] += sum(len(s["candidates"]) for s in answer["segments"])
        count["distinct_checkpoint_object"] += sum(
            s["checkpoint"] != "none" and s["checkpoint_object"] != s["object"] for s in answer["segments"])
    return dict(inputs_sha256=sha256(wire.encode()).hexdigest(), episodes=len({x.parent for x in files}),
                recordings=len(rows), **count, mismatches=len(errors), errors=errors[:12])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--format", choices=("p22", "three-view"), required=True)
    parser.add_argument("--baseline", type=Path, default=Path(".cache/one/baseline"))
    args = parser.parse_args(argv)
    if not (args.baseline / "src/reham/robots/panda/v3_turbo_protocol.py").is_file():
        parser.error("pass the archived source tree as --baseline")
    result = audit(args.paths, args.format, args.baseline)
    print(json.dumps(result, indent=2))
    return int(result["mismatches"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
