#!/usr/bin/env python3
"""Link local environments, simulation packages and weights into a source checkout."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Each marker also verifies that a dependency is a checkout, not its parent directory.
LINKS = {
    "panda-env": (".venv-panda", "bin/python"),
    "droid-env": (".venv-droid", "bin/python"),
    "libero": ("third_party/LIBERO", "libero"),
    "collision": ("third_party/Libero10-Collision", "benchmark.json"),
    "robolab": ("third_party/RoboLab", "robolab"),
    "sam3": ("third_party/sam3", "sam3"),
    "checkpoint": ("artifacts/models/sam3.1_multiplex.pt", None),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--from-checkout", type=Path, help="reuse runtime links from a configured ReHAM v1 checkout")
    for key, (relative, _) in LINKS.items():
        parser.add_argument("--" + key, type=Path, help=f"target of {relative}")
    args = vars(parser.parse_args())
    plan = []
    for key, (relative, marker) in LINKS.items():
        dest = ROOT / relative
        supplied = args[key.replace("-", "_")]
        if supplied is None and args["from_checkout"]:
            supplied = args["from_checkout"].expanduser() / relative
        if supplied is None:
            continue
        source = supplied.expanduser().resolve()
        if not ((source / marker).exists() if marker else source.is_file()):
            parser.error(f"invalid {key} path {source}")
        if dest.is_symlink() or dest.exists():
            if dest.resolve() == source:
                continue
            parser.error(f"{dest} already exists, leaving links unchanged")
        plan.append((dest, source))
    for dest, source in plan:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(source, target_is_directory=source.is_dir())
        print(f"{dest.relative_to(ROOT)} -> {source}")
    print(f"Added {len(plan)} local runtime links")


if __name__ == "__main__":
    main()
