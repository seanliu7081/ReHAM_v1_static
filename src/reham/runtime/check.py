"""Offline installation diagnostics. No CUDA, model, login or simulator startup."""
import importlib.util
from importlib.metadata import PackageNotFoundError, version
import json
import sys

from pathlib import Path
from .config import ROOT, profile, validate_worker


def optional_compiler():
    """An installed distribution can still fail to import with incompatible tooling."""
    report = {}
    for package in ("numba", "coverage"):
        try:
            report[package] = version(package)
        except PackageNotFoundError:
            report[package] = None
    try:
        # Importing these symbols does not request a CUDA device or compile kernels.
        from numba import cuda, njit
        from numba.cuda import libdevice
    except (ImportError, AttributeError) as error:
        return dict(report, importable=False, reason=str(error))
    return dict(report, importable=True)


def check(name):
    spec = profile(name)
    modules = ["numpy", "scipy", "cv2", "torch", "sam3", "PIL", "torchvision"]
    assets = []
    policy = None
    if spec["robot"] == "droid":
        modules.extend(["isaaclab", "robolab", "gymnasium", "rtree", "trimesh"])
        assets.append(ROOT / "assets" / "droid_robot_geometry.npz")
    else:
        modules.extend(["mujoco", "robosuite", "libero10_collision", "triton", "numba"])
        assets.append(ROOT / "third_party" / "LIBERO" / "libero")
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    if not missing:
        from reham.perception.segment import DEFAULT_CKPT
        assets.append(DEFAULT_CKPT)
        validate_worker(spec)
        from reham.agent.policy import Policy
        policy = Policy(trace_budget_ms=spec["defaults"]["trace-budget-ms"]).manifest()
        import reham.agent.loop
        import traceplan.service
        if not all(m.__file__ and ROOT in Path(m.__file__).resolve().parents
                   for m in (reham.agent.loop, traceplan.service)):
            raise RuntimeError("ReHAM or TRACE imported from outside this checkout")
        if spec["robot"] == "panda":
            import reham.robots.panda.binding
        else:
            import reham.robots.droid.binding
    missing += [str(p) for p in assets if not p.exists()]
    print(json.dumps({"profile": name, "python": sys.executable, "missing": missing,
                      "offline_check": "failed" if missing else "passed", "config": spec,
                      "policy": policy, "optional_compiler": optional_compiler()}, indent=2))
    return int(bool(missing))


if __name__ == "__main__":
    sys.exit(check(sys.argv[1]))
