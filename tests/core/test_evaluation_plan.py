"""Static inventory and CLI expansion without credentials or simulator workers."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from reham.runtime.config import ROOT


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import evaluation_plan
    import general_eval
    return evaluation_plan, general_eval


def flag(argv, key):
    assert argv.count(key) == 1
    return argv[argv.index(key) + 1]


def test_canary_is_one_command_per_static_episode(scripts, tmp_path):
    ep, audit = scripts
    manifest = tmp_path / "plan.json"
    args = [sys.executable, str(ROOT / "scripts/evaluation_plan.py"), "--gpu", "4", "--also-gpu", "5",
            "--output", str(manifest), "--out-root", str(tmp_path)]
    subprocess.run(args, check=True, cwd=tmp_path, env=dict(os.environ, OPENAI_API_KEY="test-secret"))
    assert "test-secret" not in manifest.read_text()
    data = audit.read_plan(manifest)
    assert data["dry_run"] and data["live_calls"] == data["executed"] == 0
    assert data["counts"] == {"libero": 4, "robolab": 3}
    assert data["planned_runs"] == 7 and len(data["jobs"]) == 7
    assert [row["task"] for row in data["jobs"]] == [
        "t05", "t06", "t08", "t09", "BananaInBowlTask", "PickOrangeObjectTask", "RubiksCubeBehindBowlTask"]
    assert data["commit"] == ep.revision(ROOT)
    for i, job in enumerate(data["jobs"]):
        assert job["gpu"] == 4 + i % 2
        args = job["live_argv"]
        assert job["dry_run_argv"] == args[:2] + ["--dry-run"] + args[2:]
        assert Path(args[1]) == ROOT / "run.py"
        assert args[2] == job["profile"] and flag(args, "--task") == job["task"]
        assert not set(args) & {"--replay-responses", "--instruction", "--dry-run"}
        assert [flag(args, k) for k in ("--model", "--effort", "--service-tier")] == [
            "gpt-6.2-astra", "high", "default"]
        host = job["host"]
        assert args[0] == str(ROOT / (".venv-droid" if host else ".venv-panda") / "bin/python")
        assert [flag(args, k) for k in ("--max-calls", "--max-wall", "--trace-budget-ms")] == (
            ["0", "0", "10000"] if host else ["50", "600", "2000"])
        if host:
            assert flag(args, "--device") == "cuda:0" and f"--kit_args=--/renderer/activeGpu={job['gpu']}" in args
            assert [flag(args, k) for k in ("--seed", "--num-runs", "--instruction-type")] == ["0", "1", "default"]
        else:
            assert flag(args, "--gpu") == str(job["gpu"]) and flag(args, "--episode") == "0"
        assert flag(args, "--output-folder-name" if host else "--out") == job["out"]
        assert audit.preview(job, dict(os.environ, **data["env"]))["id"] == job["id"]
        assert not Path(job["out"]).exists()
    data["jobs"][0]["live_argv"].extend(["--model", "different"])
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="commands changed"):
        audit.read_plan(manifest)


def test_prespecified_splits_overlap_only_where_intended(scripts, tmp_path):
    ep, _ = scripts
    canary, dev, full = [ep.plan([4], tmp_path, suite) for suite in ("canary", "development", "frozen")]
    assert dev["counts"] == dict(robolab=24, libero=10) and dev["planned_runs"] == 34
    assert full["counts"] == dict(robolab=120, libero=100) and full["planned_runs"] == 220
    keys = [{r["id"] for r in panel["jobs"]} for panel in (canary, dev, full)]
    assert keys[0] < keys[1] < keys[2] and len(keys[1] - keys[0]) == 27
    reg = "\n".join(j["task"] for j in dev["jobs"] if j["host"])
    assert sha256(reg.encode()).hexdigest() == "2ccad3b13d894460d135ae8d52c46383d5f5e396deb8657e1a0efee2b5e7ec9e"
    assert len({j["out"] for panel in (canary, dev, full) for j in panel["jobs"]}) == 261
    for gpus in ([1, 1], [-1], []):
        with pytest.raises(ValueError, match="distinct"):
            ep.plan(gpus, tmp_path)
    Path(dev["jobs"][0]["out"]).mkdir(parents=True)
    with pytest.raises(FileExistsError):
        ep.plan([4], tmp_path, "development")


def test_first_executable_batch_recovery_uses_acknowledged_new_commands(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from recovery_progress import first_batch

    def contract(queue, status):
        return dict(event="v3_contract", step=0, queue=queue, answer=dict(status=status, segments=[{}]))

    events = [contract(1, "measure"), contract(2, "execute"),
              dict(event="v3_segment_end", index=0, queue=2, result=dict(ok=False, reason="interrupted")),
              dict(event="v3_handoff", step=0, queue=2, feedback=dict(reason="interrupted")),
              dict(event="model_request", step=0), contract(3, "measure"),
              dict(event="model_request", step=0), contract(4, "execute")]
    action = dict(step=1, queue=4, phase="contact", executed=True, acknowledged=True, candidate=0, segment="s")
    ignored = [dict(action, phase="review_hold"), dict(action, phase="terminal_settle"),
               dict(action, queue=2), dict(action, acknowledged=False), dict(action, phase="escape")]
    left = first_batch(events, ignored)
    right = first_batch(events, [action])
    assert left["request_step"] == 0 and left["next_step"] is None
    assert right["next_step"] == 1 and right["next_queue"] == 4
    assert first_batch(events[:1], [])["state"] == "no_executable_batch"
    events[2]["result"]["ok"] = True
    assert first_batch(events, [])["state"] == "complete"
