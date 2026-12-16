"""Historical replies must preserve every ordered action field, including step hints."""
import json
from types import SimpleNamespace

import pytest

from reham.offline import audit
from reham.agent.actions import compile_dsl


def _proposal(*ops):
    raw = dict(s="exec", why="test", ops=list(ops), meas=[], boxes=None)
    return raw, compile_dsl(raw, frame_id=3, views={})


@pytest.mark.parametrize("mutation", ["step_hint", "close", "changed_object", "other_action", "reordered"])
def test_cli_rejects_any_unexpected_action_change(tmp_path, monkeypatch, capsys, mutation):
    archive = tmp_path / "src/reham/robots/panda/v3_turbo_protocol.py"
    archive.parent.mkdir(parents=True)
    archive.touch()
    items = [_proposal("open | open obj=cup @rel=plate"), _proposal("wait 1 | wait 3")]
    for candidate in items[0][1]["segments"][0]["candidates"]:
        assert candidate["max_steps"] == 16
    for i in range(len(items)):
        (tmp_path / f"{i}.response.json").touch()

    def archived(*args, **kwargs):
        return SimpleNamespace(stdout="\n".join(json.dumps(row) for _, row in items))

    def recorded(path, kind):
        i = int(path.name.split(".")[0])
        return items[i][0], dict(frame_id=3, image_shape=(24, 32)), {}, True

    monkeypatch.setattr(audit.subprocess, "run", archived)
    monkeypatch.setattr(audit, "recorded", recorded)
    args = ["--format", "p22", "--baseline", str(tmp_path), str(tmp_path)]
    assert audit.main(args) == 0
    strict = json.loads(capsys.readouterr().out)
    assert strict["matched"] == 2 and strict["mismatches"] == 0
    assert strict["distinct_checkpoint_object"] == 1
    segment = items[0][1]["segments"][0]
    if mutation == "step_hint":
        segment["candidates"][0]["max_steps"] = 24
    elif mutation == "close":
        segment["candidates"][1]["gripper"] = "close"
    elif mutation == "changed_object":
        segment["checkpoint_object"] = "basket"
    elif mutation == "other_action":
        items[1][1]["segments"][0]["candidates"][0]["max_steps"] = 2
    elif mutation == "reordered":
        items[1][1]["segments"][0]["candidates"].reverse()
    assert audit.main(args) == 1
    mixed = json.loads(capsys.readouterr().out)
    assert mixed["matched"] == mixed["mismatches"] == 1
    assert mixed["errors"][0][1] == ["segments"]
