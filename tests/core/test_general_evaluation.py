"""Counterexamples for the offline statistical audit. No models or simulators."""
import json
from pathlib import Path

import pytest

from reham.runtime.config import ROOT


@pytest.fixture
def stats(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import general_eval_stats
    return general_eval_stats


def test_missing_receipts_never_become_losses_or_zero_rates(stats, tmp_path):
    from evaluation_plan import plan

    manifest = plan([0], tmp_path, "canary")
    audit = dict(manifest_sha256=stats.fingerprint(manifest))
    report = stats.collect(manifest, audit)
    assert report["collected_runs"] == 0 and len(report["missing_or_invalid"]) == 7
    assert all(group["reported"] == 0 and group["success_rate"] is None for group in report["groups"].values())
    manifest["gpus"] = [999]
    with pytest.raises(ValueError, match="manifest"):
        stats.collect(manifest, audit)


def test_replay_and_wrong_service_rejected_even_for_explicit_model_name(stats, tmp_path):
    data = dict(model="gpt-6.2-astra", effort="high", service_tier="default")
    calls = dict(calls=1, effort="high", max_calls=50, ok=1)
    with pytest.raises(ValueError, match="fixed replies"):
        stats.check_transport(tmp_path, dict(calls, replayed=1), data["model"], 50, data)
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "01.request.json").write_text(json.dumps(dict(model=data["model"], reasoning=dict(effort="high"),
                                                            service_tier="default")))
    reply = dict(model=data["model"], record=dict(status="ok", effective_service_tier="fast"))
    path = folder / "01.response.json"
    path.write_text(json.dumps(reply))
    with pytest.raises(ValueError, match="tier changed"):
        stats.check_transport(tmp_path, calls, data["model"], 50, data)
    reply["record"]["effective_service_tier"] = "default"
    path.write_text(json.dumps(reply))
    assert stats.check_transport(tmp_path, calls, data["model"], 50, data) == [data["model"]]


@pytest.mark.parametrize("profile, name, change", [
    ("robolab", "scene/run_0.hdf5", "replace"),
    ("libero", "collision.json", "replace"),
    ("robolab", "scene/reham_ep0/model/01.request.json", "remove"),
    ("robolab", "scene/reham_ep0/model/01.response.json", "replace"),
    ("libero", "model/01_img1_abc.png", "replace"),
    ("libero", "model/02.response.json", "add"),
    ("robolab", "scene/reham_ep0/steps.jsonl", "replace"),
    ("libero", "steps.jsonl", "remove"),
    ("libero", "step_audit.jsonl", "replace"),
    ("libero", "args.json", "add"),
])
def test_receipt_seals_independent_and_model_evidence(stats, tmp_path, monkeypatch, profile, name, change):
    import general_eval as runner

    out = tmp_path / "current"
    job = dict(id="fixture", profile=profile, task="scene", host=profile == "robolab",
               live_argv=["stub"], cwd=tmp_path, out=str(out))
    audit = dict(manifest_sha256="fixture")
    artifact = out / name

    def worker(*args, **kwargs):
        artifact.parent.mkdir(parents=True)
        if change != "add":
            artifact.write_bytes(b"a" * (2**20 + 1))
        summary = dict(success=False, status="blocked", reham_exit_reason="blocked",
                       model=dict(calls=1, ok=1), astra=dict(calls=1, ok=1))
        filename = "episode_results.jsonl" if profile == "robolab" else "summary.json"
        (out / filename).write_text(json.dumps(summary))

    monkeypatch.setattr(runner.subprocess, "run", worker)
    saved = runner._run_once(job, audit, {})
    (artifact.parent / "notes.txt").write_text("unrelated")
    assert runner.receipt(job, audit) == saved
    if change == "remove":
        artifact.unlink()
    else:
        artifact.write_bytes(b"a" * 2**20 + b"b")
    with pytest.raises(ValueError, match="receipt"):
        runner.receipt(job, audit)
    with pytest.raises(ValueError, match="receipt"):
        stats.episode(job, {}, audit)


def test_dry_run_and_live_are_separate_and_resume_checks_receipts(monkeypatch, tmp_path):
    """A fake subprocess writes only this fixture's metadata, never an external request."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import general_eval as runner

    calls = []

    def fake_worker(argv, *, cwd, env, **kwargs):
        assert env["CUDA_VISIBLE_DEVICES"] == "5"
        calls.append(argv[0])
        out = Path(argv[1])
        out.mkdir()
        (out / "summary.json").write_text(json.dumps(dict(status="blocked", success=False, model={"calls": 1, "ok": 1})))

    def fake_preview(pair, env):
        assert env["CUDA_VISIBLE_DEVICES"] == "5"
        return dict(pair=pair["id"])

    monkeypatch.setattr(runner, "preview", fake_preview)
    monkeypatch.setattr(runner, "runtime", lambda data: {})
    monkeypatch.setattr(runner, "source_hash", lambda path: "fixture")
    monkeypatch.setattr(runner.subprocess, "run", fake_worker)
    jobs = [dict(id=name, gpu=5, host=False, out=str(tmp_path / name), cwd=str(tmp_path),
                 live_argv=[name, str(tmp_path / name)]) for name in ("first", "second")]
    monkeypatch.setattr(runner, "revision", lambda _: "commit")
    manifest = dict(jobs=jobs, gpus=[5], env={}, planned_runs=2, source_sha256="fixture", commit="commit")
    audit = runner.verify(manifest)
    assert not calls and audit["dry_runs"] == 2 and audit["launched_episodes"] == 0
    with pytest.raises(ValueError, match="planned"):
        runner.launch(manifest, audit, 6)
    with pytest.raises(ValueError, match="preflight"):
        runner.launch(manifest, dict(audit, dry_runs=0), 5)
    runner.launch(manifest, audit, None)
    assert calls == ["first", "second"]
    runner.launch(manifest, audit, None)
    assert calls == ["first", "second"]
    (tmp_path / "first/summary.json").write_text('{"edited": true}')
    with pytest.raises(ValueError, match="receipt"):
        runner.launch(manifest, audit, None)


def test_failed_response_must_still_have_a_matching_transport_record(stats, tmp_path):
    data = dict(model="gpt-6.2-astra", effort="high", service_tier="default")
    calls = dict(calls=1, effort="high", max_calls=50, ok=0)
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "01.request.json").write_text(json.dumps(dict(model=data["model"], reasoning=dict(effort="high"),
                                                            service_tier="default")))
    with pytest.raises(ValueError, match="response"):
        stats.check_transport(tmp_path, calls, data["model"], 50, data)
    response = folder / "01.response.json"
    response.write_text(json.dumps({"record": {"status": "error"}}))
    assert stats.check_transport(tmp_path, calls, data["model"], 50, data) == []
    (folder / "02.response.json").write_text(response.read_text())
    with pytest.raises(ValueError, match="response"):
        stats.check_transport(tmp_path, calls, data["model"], 50, data)


def test_transport_needs_every_reported_model_and_referenced_image(stats, tmp_path):
    from hashlib import sha1

    data = dict(model="requested", effort="high", service_tier="default")
    calls = dict(calls=2, effort="high", max_calls=50, ok=2)
    folder = tmp_path / "model"
    folder.mkdir()
    payload = b"archived bytes"
    image = folder / ("01_test_img0_" + sha1(payload).hexdigest()[:12] + ".png")
    first = dict(model="requested", reasoning=dict(effort="high"), service_tier="default",
                 input=[dict(role="user", content=[dict(type="input_image", file=image.name)])])
    second = dict(first, input=[])
    reply = dict(model="served-version", record=dict(status="ok", effective_service_tier="default"))
    for i, sent in enumerate((first, second), 1):
        (folder / f"{i:02d}_test.request.json").write_text(json.dumps(sent))
        (folder / f"{i:02d}_test.response.json").write_text(json.dumps(reply))
    for missing in (True, False):
        if not missing:
            image.write_bytes(b"other observation")
        with pytest.raises(ValueError, match="image"):
            stats.check_transport(tmp_path, calls, data["model"], 50, data)
    image.write_bytes(payload)
    assert stats.check_transport(tmp_path, calls, data["model"], 50, data) == ["served-version"]
    (folder / "02_test.response.json").write_text(json.dumps(dict(reply, model=None)))
    with pytest.raises(ValueError, match="reported model"):
        stats.check_transport(tmp_path, calls, data["model"], 50, data)


@pytest.mark.parametrize("success,progress,score", [
    (True, 0., 1.), (True, None, 1.), (False, 0., 0.), (False, .33, .33), (False, None, None),
    (False, "invalid", None), (False, True, None), (False, float("nan"), None),
    ("False", 0., None), (2, 0., None), (None, 0., None),
])
def test_robolab_official_status_and_progress_are_independent(stats, tmp_path, success, progress, score):
    pytest.importorskip("h5py")
    pair = dict(host=True, task="task")
    row = dict(env_name="task", episode=0, run=0, env_id=0, instruction_type="default", episode_step=1,
               reham_steps=1, success=success, score=progress, reham_exit_reason="environment_terminated")
    (tmp_path / "episode_results.jsonl").write_text(json.dumps(row))
    if type(success) is not bool:
        with pytest.raises(ValueError, match="success"):
            stats.official(pair, tmp_path)
        return
    _, result = stats.official(pair, tmp_path)
    assert result["success"] is success and result["score"] == score


@pytest.mark.parametrize("fault", ["none", "program_not_terminated", "wrong_command", "wrong_success",
                                   "missing_action", "invented_feedback", "pending_postcheck",
                                   "missing_file", "missing_demo", "empty_progress", "same_progress",
                                   "different_progress", "host_refusal"])
def test_host_termination_requires_independent_action_and_result(stats, tmp_path, fault):
    h5py = pytest.importorskip("h5py")

    folder = tmp_path / "reham_ep0"
    folder.mkdir()
    step = dict(episode=0, step=1, phase="trajectory", command=[0.] * 8, predicted=[0.] * 7, posture=[0.] * 7,
                measured=None, post_status="interrupted", interrupted=True, executed=True, acknowledged=False,
                queue=1, segment=0, candidate=0)
    s = dict(episode=0, policy_active_steps=1, host_post_policy_steps=0, reham_steps=1, episode_step=1,
             reham_exit_reason="environment_terminated", policy_finished=False, success=True, dt=1/15, duration=1/15,
             policy_steps=dict(issued=1, executed=1, acknowledged=0, unresolved=0),
             host_hold_steps=dict(issued=0, executed=0, acknowledged=0, unresolved=0), host_checked_steps=0)
    s["score"] = .25  # A successful run's official 1.0 is independent of recorded raw progress.
    events = [dict(event="terminal_settle_stop")] if fault == "host_refusal" else []
    with h5py.File(tmp_path / "run_0.hdf5", "w") as f:
        demo = f.create_group("data/demo_1" if fault == "missing_demo" else "data/demo_0")
        if fault.endswith("_progress"):
            scores = [] if fault == "empty_progress" else [0., .5 if fault == "different_progress" else .25]
            demo.create_dataset("subtask/score", data=scores)
        demo.attrs["success"] = fault != "wrong_success"
        demo.attrs["num_samples"] = 1
        if fault != "missing_action":
            demo.create_dataset("actions", data=[[float(fault == "wrong_command")] * 8])
    if fault == "program_not_terminated":
        s["reham_exit_reason"] = "blocked"
    if fault == "invented_feedback":
        step["measured"] = [0.] * 9
    if fault == "pending_postcheck":
        step["post_status"] = "pending"
    (folder / "steps.jsonl").write_text(json.dumps(step) + "\n")
    profile = dict(step_owner="host", control_hz=15)
    if fault == "missing_file":
        (tmp_path / "run_0.hdf5").unlink()
    if fault in ("none", "empty_progress", "same_progress"):
        stats.check_execution(folder, s, events, profile)
    else:
        error = {"missing_file": FileNotFoundError, "missing_demo": KeyError}.get(fault, (ValueError, KeyError))
        match = {"different_progress": "progress", "host_refusal": "refused"}.get(fault)
        with pytest.raises(error, match=match):
            stats.check_execution(folder, s, events, profile)


@pytest.mark.parametrize("post", [False, True])
@pytest.mark.parametrize("fault", ["none", "unlogged", "host_move", "policy_count", "checked_count",
                                   "invented_receipt", "wrong_phase", "missing_guard"])
def test_robolab_host_only_holds_match_official_record_without_policy_credit(stats, tmp_path, post, fault):
    h5py = pytest.importorskip("h5py")
    folder = tmp_path / "reham_ep0"
    folder.mkdir()
    active = int(fault == "wrong_phase")
    gated = int(post)
    n = 3
    total = gated + n + active
    command = [0.] * 8
    warning = dict(step=gated + active, reason="blocked", executed=post)
    audit = dict(host_only_steps=n, host_only_command=command, gate_warning=warning)

    def counts(count):
        return dict(issued=count, executed=count, acknowledged=count, unresolved=0)

    s = dict(episode=0, policy_active_steps=active, host_post_policy_steps=gated + n,
             reham_steps=total, episode_step=total, reham_exit_reason="blocked", policy_finished=False,
             success=False, dt=1/15, policy_steps=counts(active + int(fault == "policy_count")),
             host_hold_steps=counts(gated), host_checked_steps=int(fault == "checked_count"),
             host_settle_audit=audit)
    events = [dict(event="policy_end", step=active, status="blocked", finished=False)]
    if fault != "unlogged":
        events.append(dict(event="host_hold_warning", **warning, command=command))
    if fault == "missing_guard":
        del audit["gate_warning"]
    rows = [dict(episode=0, step=i + 1, phase="terminal_settle", command=command,
                 predicted=[0.] * 7, posture=[0.] * 7, measured=[0.] * 9, post_status="blocked",
                 executed=True, acknowledged=True, interrupted=False)
            for i in range(active + gated + int(fault == "invented_receipt"))]
    (folder / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    with h5py.File(tmp_path / "run_0.hdf5", "w") as f:
        demo = f.create_group("data/demo_0")
        demo.attrs["success"] = False
        demo.attrs["num_samples"] = total
        actions = demo.create_dataset("actions", data=[command] * total)
        if fault == "host_move":
            actions[-1, 1] = .001
    profile = dict(step_owner="host", control_hz=15)
    if fault == "none":
        stats.check_execution(folder, s, events, profile)
    else:
        with pytest.raises((ValueError, KeyError)):
            stats.check_execution(folder, s, events, profile)
