"""Exercise the frozen-reply scheduler without starting a simulator."""
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from reham.runtime.config import ROOT


SCRIPT = ROOT / "scripts/validate_one_system.py"


@pytest.fixture
def scheduler():
    spec = spec_from_file_location("validation", SCRIPT)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def flag(args, key):
    assert args.count(key) == 1
    return args[args.index(key) + 1]


def test_four_native_commands_from_an_unrelated_directory(tmp_path, scheduler):
    folder = tmp_path / "matrix with spaces"
    plan = json.loads(subprocess.check_output(
        [sys.executable, str(SCRIPT), folder.name, "--dry-run", "--gpu", "3"], cwd=tmp_path))
    assert plan["scope"] == "full" and plan["cwd"] == str(ROOT)
    assert plan["env"] == dict(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="3",
                               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4",
                               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    assert {j["label"] for j in plan["jobs"]} == {
        f"{case}/{name}" for case in ("wait", "manipulation") for name in ("libero", "robolab")}
    for job in plan["jobs"]:
        case, name = job["label"].split("/")
        run = scheduler.MATRIX[case][name]
        assert Path(job["out"]) == folder / case / name
        assert Path(job["log"]) == folder / case / f"{name}.log"
        cmd = job["argv"]
        assert cmd[1:3] == [str(ROOT / "run.py"), name]
        # Exercise run.py's actual profile resolution, still without launching the native worker.
        launch = json.loads(subprocess.check_output(cmd + ["--dry-run"], cwd=tmp_path))
        args = launch["argv"]
        assert flag(args, "--task") == run.task
        assert Path(flag(args, "--replay-responses")) == ROOT / "tests/fixtures" / run.fixture
        if job["label"] == "manipulation/libero":
            assert (run.task, run.episode, run.fixture) == ("t01", 1, "manipulation/libero_cheese.jsonl")
        if name == "robolab":
            assert flag(args, "--task-dirs") == "benchmark" and flag(args, "--device") == "cuda:0"
            assert "--kit_args=--/renderer/activeGpu=3" in args and "--gpu" not in args
            assert flag(args, "--num-runs") == "1" and flag(args, "--video-mode") == "none"
            assert flag(args, "--output-folder-name") == job["out"]
        else:
            assert flag(args, "--gpu") == "3" and flag(args, "--out") == job["out"]
            assert flag(args, "--episode") == str(run.episode)
            assert "--sim-model-latency" not in args
    assert not folder.exists()


@pytest.mark.parametrize("options", [
    ["--profile", "libero"], ["--case", "wait"], ["--gpu", "2"], ["--run"], ["--dry-run", "--gpu", "-1"],
    ["--gpu", "0", "--run", "--dry-run"],
])
def test_no_filtered_audit_or_implicit_device(scheduler, tmp_path, options):
    with pytest.raises(SystemExit) as error:
        scheduler.main([str(tmp_path), *options])
    assert error.value.code == 2
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("existing", ["directory", "log", "broken symlink"])
def test_conflicting_output_refuses_entire_batch_before_launch(scheduler, tmp_path, monkeypatch, existing):
    out = tmp_path / "manipulation" / "robolab"
    out.parent.mkdir()
    if existing == "directory":
        out.mkdir()
        (out / "episode_results.jsonl").write_text("keep")
    elif existing == "log":
        out.with_suffix(".log").write_text("keep")
    else:
        out.symlink_to(tmp_path / "missing")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("launched a simulator"))
    with pytest.raises(SystemExit) as error:
        scheduler.main([str(tmp_path), "--run", "--gpu", "0"])
    assert error.value.code == 1 and not (tmp_path / "wait").exists()
    if existing == "directory":
        assert (out / "episode_results.jsonl").read_text() == "keep"
    elif existing == "log":
        assert out.with_suffix(".log").read_text() == "keep"
    else:
        assert out.is_symlink()


def test_disjoint_jobs_are_isolated_and_never_report_a_full_audit(scheduler, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONPATH", "/unrelated/checkout")
    def simulate(cmd, *, cwd, env, stdout, stderr):
        assert "PYTHONPATH" not in env
        assert cwd == str(ROOT) and stderr == subprocess.STDOUT
        assert env["CUDA_VISIBLE_DEVICES"] == (flag(cmd, "--gpu") if "--gpu" in cmd else "0")
        assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID" and env["HF_HUB_OFFLINE"] == "1"
        Path(flag(cmd, "--out" if "--out" in cmd else "--output-folder-name")).mkdir()
        stdout.write(b"worker output")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", simulate)
    monkeypatch.setattr(scheduler, "check_run", lambda *args: dict(core_sha256="shared", protocol_sha256="wire"))
    before = os.environ.get("CUDA_VISIBLE_DEVICES")
    for device, profile in enumerate(("robolab", "libero")):
        scheduler.main([str(tmp_path), "--run", "--gpu", str(device), "--case", "wait", "--profile", profile])
        assert json.loads(capsys.readouterr().out) == {
            "scope": "partial", "reports": {f"wait/{profile}": {"core_sha256": "shared", "protocol_sha256": "wire"}}}
        assert (tmp_path / "wait" / f"{profile}.log").read_bytes() == b"worker output"
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == before


def test_failed_worker_preserves_log_and_returns_failure(scheduler, tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 9))
    monkeypatch.setattr(scheduler, "check_run", lambda *args: pytest.fail("audited a failed launch"))
    with pytest.raises(SystemExit) as error:
        scheduler.main([str(tmp_path), "--run", "--gpu", "1", "--case", "manipulation", "--profile", "libero"])
    assert error.value.code == 1 and (tmp_path / "manipulation/libero.log").is_file()


def test_default_audit_requires_all_four_and_one_core(scheduler, tmp_path, monkeypatch):
    seen = []

    def read(folder, case, name):
        seen.append(folder.relative_to(tmp_path))
        return {"protocol_sha256": "wire", "core_sha256": "first" if case == "wait" else "second"}

    monkeypatch.setattr(scheduler, "check_run", read)
    with pytest.raises(SystemExit) as error:
        scheduler.main([str(tmp_path)])
    assert error.value.code == 1 and len(set(seen)) == 4
