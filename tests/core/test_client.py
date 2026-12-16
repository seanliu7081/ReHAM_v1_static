"""Shared compact reply transport. Old formats are handled by the offline converter only."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from reham.agent.actions import ProtocolRepairError, compile_dsl
from reham.agent.client import episode_client, FrozenReplies
from reham.agent.llm import AstraError, image_part, text_part
from reham.execution.batch import ActionBatch
from reham.offline.convert import convert_p22, convert_three_view, main


@pytest.mark.parametrize("codec", ["p22", "three-view"])
@pytest.mark.parametrize("suffix", [".json", ".jsonl"])
def test_replay_reaches_same_queue_and_stops_at_end(tmp_path, codec, suffix):
    packet = (dict(s="exec", ops=["wait 1"], why="test", boxes=None, meas=[]) if codec == "p22"
              else dict(status="execute", why="test", obstacle_map=None, measurements=[],
                        segments=[dict(object=None, checkpoint=None, candidates=[dict(skill="wait", steps=1)])]))
    source = tmp_path / ("legacy" + suffix)
    source.write_text(json.dumps(packet if suffix == ".jsonl" else [packet]))
    if codec == "three-view":
        with pytest.raises(ValueError, match="converter"):
            FrozenReplies(source)
    path = tmp_path / ("converted" + suffix)
    main([str(source), str(path), "--format", codec])
    args = SimpleNamespace(max_calls=0, replay_responses=path, effort="high")
    client = episode_client(args, tmp_path)
    inputs = [text_part("context"), image_part(np.zeros((3, 5, 3), np.uint8))]
    reply, record = client.call("test", "", inputs, {})
    batch = ActionBatch.parse(compile_dsl(reply, frame_id=5, views={}), 5)
    assert batch.segments[0]["candidates"][0]["skill"] == "wait"
    assert record["status"] == "replayed"
    with pytest.raises(AstraError) as reason:
        client.call("test", "", [], {})
    assert reason.value.code == "budget"
    assert client.stats()["live_model_calls"] == 0
    files = list((tmp_path / "model").iterdir())
    assert len(files) == 3 and all(p.stat().st_mode & 0o077 == 0 for p in files)
    request = json.loads(next(p for p in files if p.name.endswith(".request.json")).read_text())
    png = request["input"][-1]["content"][1]
    assert png["sha256"] == hashlib.sha256((tmp_path / "model" / png["file"]).read_bytes()).hexdigest()


@pytest.mark.parametrize("field", ["why", "ops", "meas"])
def test_rejected_unicode_reply_is_recorded_and_repairable(tmp_path, field):
    source = tmp_path / "responses.jsonl"
    reply = dict(s="exec", why="夹起", meas=[], ops=["close"], boxes=None)
    reply[field] = "\ud800" if field == "why" else ["\ud800"]
    source.write_text(json.dumps(reply))
    transport = FrozenReplies(source, log_dir=tmp_path / "model")
    answer, _ = transport.call("action", "test", [], {})
    saved = next((tmp_path / "model").glob("*.response.json"))
    assert json.loads(saved.read_text())["output"] == reply
    with pytest.raises(ProtocolRepairError, match="Unicode") as error:
        compile_dsl(answer, frame_id=1, views={})
    assert json.loads(error.value.evidence["draft_json"]) == reply
    json.dumps(error.value.evidence, ensure_ascii=False).encode("utf-8")


def test_archived_query_and_independent_checkpoint_object_survive_conversion():
    old = dict(status="measure", why="test", obstacle_map=None, segments=[],
               measurements=[dict(id="x", pixel=[2, 3], view="upper", query="cup", region=[1, 2, 3, 4], kind="point")])
    answer = compile_dsl(convert_three_view(old), views={"upper": (8, 9)}, frame_id=7)
    assert answer["measurements"] == [dict(old["measurements"][0], read_only=True, frame_id=7)]
    commands = [dict(skill="move_to_pose", xyz_m=[0., .1, .02], quaternion_wxyz=[0., 1.2, 0., 0.], profile="transit")]
    segment = dict(object="pad", checkpoint={"state": "observe", "object": "target"}, candidates=commands)
    old.update(status="execute", measurements=[], segments=[segment])
    action = compile_dsl(convert_three_view(old), views={}, frame_id=7)["segments"][0]
    assert (action["object"], action["checkpoint_object"]) == ("pad", "target")
    assert action["candidates"][0]["quaternion_wxyz"] == [0., 1., 0., 0.]
    source = dict(s="meas", why="x", ops=[], meas=["a: point ext 3,4 q=ext box"], boxes=None)
    assert convert_p22(source)["meas"] == ["a: point external 3,4 q=ext box"]
