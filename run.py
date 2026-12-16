#!/usr/bin/env python3
"""Run the shared ReHAM policy with the selected environment and its native simulator."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from reham.runtime.config import PROFILES, command, interpreter, profile


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
        epilog="Use PROFILE --help for simulator options. --check verifies local dependencies offline."
               " --dry-run prints the resolved launch command without starting the simulator.")
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check", action="store_true")
    argv = sys.argv[1:]
    if argv and argv[0] in PROFILES and ("--help" in argv or "-h" in argv):
        opts, rest = parser.parse_known_args(argv[:1])[0], argv[1:]
    else:
        opts, rest = parser.parse_known_args(argv)
    spec = profile(opts.profile)
    try:
        if opts.check:
            if rest or opts.dry_run:
                parser.error("--check only takes a profile")
            cmd = [str(interpreter(spec["robot"])), "-m", "reham.runtime.check", opts.profile]
        else:
            cmd = command(opts.profile, rest)
    except ValueError as exc:
        parser.error(str(exc))
    if opts.dry_run:
        print(json.dumps({"profile": opts.profile, "config": spec, "argv": cmd}, indent=2))
        return
    if not os.access(cmd[0], os.X_OK):
        parser.error(f"unavailable interpreter {cmd[0]}")
    paths = [ROOT / "src", ROOT / "third_party" / "sam3"]
    if spec["simulator"] == "isaaclab":
        paths.append(ROOT / "third_party" / "RoboLab")
    else:
        paths.append(ROOT / "third_party" / "Libero10-Collision")
    env = dict(os.environ, REHAM_PROFILE=opts.profile)
    # Give local packages precedence even if a developer has installed an older traceplan.
    env["PYTHONPATH"] = os.pathsep.join([str(p) for p in paths] +
                                        ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    os.execve(cmd[0], cmd, env)


if __name__ == "__main__":
    main()
