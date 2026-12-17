"""The same prompt, parser and measurement path serve arbitrary calibrated RGB-D registries."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from reham.agent.actions import ProtocolRepairError, compile_dsl
from reham.agent.protocol import AgentProtocol, Calibration, INSTRUCTIONS, harness_schema
from reham.execution.batch import ActionBatch
from reham.perception.frames import Frame, FrameSet
from reham.perception.measurement import measure_and_register


def packet(*ops, meas=(), s="exec", boxes=None):
    return dict(s=s, why="test", boxes=boxes, meas=list(meas), ops=list(ops))


def camera(name, *, size=(24, 32), native_scale=1, step=4):
    h, w = size
    k = np.array([[100., 0., w/2.], [0., 100., h/2.], [0., 0., 1.]])
    frame = Frame(name, np.zeros((h, w, 3), np.uint8), np.ones((h, w)), k, np.eye(4),
                  np.zeros((h, w), bool), step, np.zeros(9))
    if native_scale > 1:
        shape = h * native_scale, w * native_scale
        frame.meta["native"] = dict(depth=np.ones(shape), robot_mask=np.zeros(shape, bool),
                                    K=np.diag([native_scale, native_scale, 1.]) @ k)
    return frame


def make_protocol(raw, aliases, dt=.05, R=np.eye(3)):
    model = SimpleNamespace(site_pose=lambda q: (np.eye(3)[None], np.zeros((1, 3))))
    rb = SimpleNamespace(model=model, joint_vel=lambda: np.zeros(7), steps=4,
                         finger_opening=lambda: .04, grip_cmd=-1)
    h = SimpleNamespace(instruction="move", rb=rb, seg=None, log=Mock(), astra=SimpleNamespace(effort="high"),
                        model_call=Mock(return_value=(raw, {})))
    return AgentProtocol(h, Calibration(R, {"nominal_open_inner_gap_m": .08}, aliases, dt))


def test_shared_guidance_uses_supplied_closing_reach_and_available_action_steps():
    from reham.robots.droid.protocol import calibration

    proto = make_protocol(packet("close"), {"wrist": "wrist"})
    proto.rb.max_steps = 100
    budget = {"steps_remaining": 76, "reserved_terminal_steps": 20}
    requests = []
    for hand in (proto.calibration, calibration(proto.h)):
        names = list(hand.views.values())
        frames = FrameSet(names, [camera(n) for n in names])
        AgentProtocol(proto.h, hand).request(frames, {"budget": budget})
        _, instructions, content, _ = proto.h.model_call.call_args.args
        fields = json.loads(content[0]["text"])
        assert instructions == INSTRUCTIONS and "context.budget.steps_remaining" in instructions
        assert fields["context"]["budget"] == budget
        assert fields["context"]["timing"]["steps_remaining"] == 96
        requests.append(fields["geometry"]["gripper"])
    reach = "max_tip_ahead_of_grip_site_during_closing_m"
    assert reach in INSTRUCTIONS and reach not in requests[0]
    assert requests[1][reach] == pytest.approx(.0327)
    assert requests[1]["open_tip_ahead_of_grip_site_m"] == pytest.approx(.019)


@pytest.mark.parametrize("count,dt", [(1, .05), (2, .05), (3, 1./15), (4, 1./30)])
@pytest.mark.parametrize("inline", [False, True])
def test_named_frames_and_measurement_memory(count, dt, inline):
    names = [f"rgb_{i}" for i in range(count)]
    aliases = {f"camera_{i}": n for i, n in enumerate(names)}
    frames = FrameSet(names, [camera(n, native_scale=3 if i == 0 else 1) for i, n in enumerate(names)])
    raw = packet(*(["T @a+0,0,.01 down90 | T 0,0,.2"] if inline else []),
                 s="exec" if inline else "meas", meas=["a: camera_0 7,9"])
    proto = make_protocol(raw, aliases, dt)
    answer, _ = proto.request(frames, {"segment_history": [{"stop": {"reason": "joint_limit"}}]})
    data = json.loads(proto.h.model_call.call_args.args[2][0]["text"])
    assert proto.h.model_call.call_args.args[1] == INSTRUCTIONS
    assert proto.h.model_call.call_args.args[3] == harness_schema()
    assert data["context"]["segment_history"][0]["stop"]["reason"] == "joint_limit"
    meta = data["geometry"]["cameras"]["camera_0"]
    assert meta["t_phys_s"] == pytest.approx(4*dt, abs=1.e-6)
    assert meta["native_scale_xy"] == [3., 3.] and meta["depth_wh"] == [96, 72]
    assert meta["display_wh"] == [32, 24]
    output = proto.measure(frames, answer["measurements"])
    assert output["status"] == "ok"
    item = output["results"][0]
    assert item["depth_source"] == "native_96x72"
    np.testing.assert_allclose(item["point_world_m"], [-.085, -.025, 1.])
    assert proto.active_anchors["a"]["view"] == "camera_0"
    assert item["crossview"]["status"] == "single_view_unverified"  # extra views have zero baseline
    proto.h.model_call.return_value = (packet("C @a+0,0,.01"), {})
    more, _ = proto.request(frames, {"tool_results": [output]})
    data = json.loads(proto.h.model_call.call_args.args[2][0]["text"])
    assert data["context"]["measured_anchors"][0]["pixel"] == [7, 9]
    assert data["context"]["active_anchors"]["a"]["frame_id"] == 4
    assert more["segments"][0]["candidates"][0]["xyz_m"] is None


def test_alias_can_be_another_sensors_name_without_rebinding_the_pixel():
    left, right = camera("left"), camera("right", native_scale=3)
    aliases = {"left": "right", "right": "left"}
    frames = FrameSet(["left", "right"], [left, right])
    proto = make_protocol(packet(s="meas", meas=["p: left 7,8"]), aliases)
    query, _ = proto.request(frames, {})
    result = proto.measure(frames, query["measurements"])["results"][0]
    assert result["depth_source"] == "native_96x72"
    assert proto._views(frames)["left"].name == right.name


@pytest.mark.parametrize("name", ["mask", "reward", "mask_candidates", "task_id", "rgb", "obs", "纸盒_2",
                                  "success", "goal", "score", "carrier_score", "strict_dynamic_success"])
def test_model_ids_are_data_not_evidence_fields(name):
    frames = FrameSet(["left"], [camera("left")])
    proto = make_protocol(packet(s="meas", meas=[f"{name}: scene 7,8"]), {"scene": "left"})
    query, _ = proto.request(frames, {})
    output = proto.measure(frames, query["measurements"])
    proto.h.model_call.return_value = (packet(f"T @{name}+0,0,.01 obj={name} @obs={name}"), {})
    reply, _ = proto.request(frames, {
        "tool_results": [output],
    })
    context = json.loads(proto.h.model_call.call_args.args[2][0]["text"])["context"]
    assert context["active_anchors"][name]["frame_id"] == 4
    segment = reply["segments"][0]
    assert segment["object"] == segment["checkpoint_object"] == segment["candidates"][0]["anchor_id"] == name


@pytest.mark.parametrize("key", [
    "task_id", "task_name", "success", "score", "carrier_score", "strict_dynamic_success",
    "post_retreat_settled_goal", "first_libero_done_step", "added_obstacle_collision_free",
    "colliding_pairs", "physically_lifted", "physically_released", "bilateral_contact", "final_stable_10",
])
@pytest.mark.parametrize("source", ["feedback", "obstacle_map", "calibration", "sensor"])
def test_evaluator_data_rejected_at_every_nested_input_boundary(key, source):
    proto = make_protocol(packet(s="done"), {"scene": "left"})
    hidden = {"nested": [{key: 1}]}
    context = {}
    if source == "calibration":
        proto.calibration.gripper.update(hidden)
    elif source == "sensor":
        proto.rb.finger_joint_rad = lambda: hidden
    elif source == "obstacle_map":
        context[source] = {"score": hidden}
    else:
        context[source] = hidden
    with pytest.raises(ValueError, match="private"):
        proto.request(FrameSet(["left"], [camera("left")]), context)
    proto.h.model_call.assert_not_called()


def test_only_segmentation_confidence_is_public_and_locked_encoding_is_unchanged():
    proto = make_protocol(packet(s="done"), {"scene": "left"})
    frames = FrameSet(["left"], [camera("left")])
    proto.active_anchors["reward"] = {"xyz_m": [.2, 0., .1], "frame_id": 4}
    mask = dict(bbox_pixels=[0, 0, 4, 3], area_pixels=10, score=.87654, score_calibrated=False)
    context = dict(feedback={"reason": "visual_checkpoint"},
                   tool_results=[{"results": [{"id": "reward", "mask_candidates": [mask]}]}])
    proto.request(frames, context)
    text = proto.h.model_call.call_args.args[2][0]["text"]
    visible = json.loads(text)["context"]["tool_results"][0]["results"][0]
    assert visible["mask_candidates"][0]["score"] == .8765
    assert '"close obj=cup","C d 0,0,.04 obj=cup @held"' in INSTRUCTIONS
    for invalid in (
        {"feedback": {"mask_candidates": [mask]}},
        {"tool_results": [{"mask_candidates": [{"score": 1}]}]},
        {"tool_results": [{"mask_candidates": [dict(mask, score={"reward": True})]}]},
        {"tool_results": [{"mask_candidates": [dict(mask, bbox_pixels=[{"score": 1}])]}]},
    ):
        with pytest.raises(ValueError, match="private"):
            proto.request(frames, invalid)
    assert proto.h.model_call.call_count == 1


@pytest.mark.parametrize("name", ["__motion_1", "__released_60", "__prior_x_4", "__other",
                                  "a\x00b", "a\t", "\nb", "a\u200bb", "a\u202eb", "\ud800"])
def test_internal_names_and_control_characters_require_repair_before_side_effects(name):
    for raw in (
        packet(s="meas", meas=[f"{name}: scene 7,8"]),
        packet("close", meas=[f"{name}: inspect point scene 7,8"]),
        packet("close", f"T @{name}+0,0,0"),
        packet(f"close obj= {name} @held"),
        packet(f"open obj=mask @rel= {name}"),
    ):
        with pytest.raises(ProtocolRepairError) as exc:
            compile_dsl(raw, frame_id=4, views={"scene": (24, 32)}, active_anchors={name: {"frame_id": 4}})
        assert exc.value.evidence["no_candidate_executed"]
        exc.value.evidence["draft_json"].encode("utf-8")

    proto = make_protocol(packet(s="done"), {"scene": "left"})
    frames = FrameSet(["left"], [camera("left")])
    query = dict(id="p", kind="point", view="scene", frame_id=4, pixel=[7, 8], region=None, query=None)
    proto.active_anchors["p"] = {"frame_id": 1}
    with pytest.raises(ProtocolRepairError, match=r"meas\[1\]"):
        proto.measure(frames, [query, dict(query, id=name)])
    assert proto.active_anchors == {"p": {"frame_id": 1}}
    assert not proto.measured_anchors


def test_target_frame_direction_rotation_and_original_candidate_index():
    result = compile_dsl(packet("T @a+.1,0,0 down90 | T d 0,.2,.1 keep | T .1,.2,.3 q=0,1,0,0"),
                         frame_id=5, views={}, active_anchors={"a": dict(frame_id=3)})
    batch = ActionBatch.parse(result, 5)
    a, b, c = batch.actions[0].candidates
    assert [v.index for v in (a, b, c)] == [0, 1, 2]
    assert [v.target.reference for v in (a, b, c)] == ["anchor", "entry", "world"]
    assert [v.target.rotation for v in (a, b, c)] == ["down", "keep", "quaternion"]
    assert [v.directional for v in (a, b, c)] == [True, False, True]
    assert a.target.source_frame_id == 3
    assert b.target.source_frame_id == 5
    with pytest.raises(ValueError, match="frame"):
        ActionBatch.parse(result, 4)


@pytest.mark.parametrize("proposal", [
    packet("T 1,2,3", "C 0,0,0 tilt10,20"),
    packet("wait 121"), packet("T a 0,0,.01"), packet("C d 0,0,.09"),
    packet("close | open"), packet("T 0,0,1 | wait 1"), packet("wait 1 | wait 2 | wait 3 | wait 4"),
    packet("T @p+.6,0,0", meas=["p: upper 0,0"]), packet("T @p+0,0,0", meas=["p: inspect point upper 0,0"]),
    packet("T @p+0,0,0", meas=["p: surface upper 0,0"]), packet("T @x+0,0,0"),
    packet("T 0,1,2 q=1.06,0,0,0"), packet("T nan,1,2"), packet("T 1e309,1,2"),
    packet(s="meas", meas=["p: upper 0,0","p: upper 1,1"]),
    packet(s="meas", meas=["p: upper 10,12"]), packet(s="meas", meas=["p: bad 1,2"]),
    packet(s="meas", meas=["p: upper 3,3 box=4,2,5,7"]),
    packet(s="done", meas=["p: upper 1,1"]), packet(s="meas", meas=[]),
    packet("wait 1", boxes={"c": .02, "b": [[1, 2, 3, 1, 4, 5]]}),
])
def test_invalid_proposals_reject_whole_batch(proposal):
    with pytest.raises(ProtocolRepairError) as error:
        compile_dsl(proposal, frame_id=1, views={"upper": (12, 10)})
    assert error.value.evidence["no_candidate_executed"]


def test_unavailable_or_read_only_measurement_invalidates_previous_anchor():
    frames = {"upper": camera("upper")}
    frames["upper"].robot_mask[:] = True
    query = dict(id="p", view="upper", kind="point", pixel=[7, 9], frame_id=4, region=None, query=None)
    anchors = {"p": dict(xyz_m=[0., 0., 1.])}
    result = measure_and_register(frames, [query], 4, None, anchors)
    assert not anchors and result["results"][0]["reason"] == "selected_pixel_robot_occluded"
    frames["upper"].robot_mask[:] = False
    result = measure_and_register(frames, [dict(query, read_only=True)], 4, None, anchors)
    assert result["status"] == "ok" and not anchors


def test_no_evaluator_fields_and_no_mixed_frames():
    proto = make_protocol(packet(s="done"), {"scene": "left", "hand": "right"})
    frames = FrameSet(["left", "right"], [camera("left"), camera("right")])
    with pytest.raises(ValueError, match="private"):
        proto.request(frames, {"feedback": {"nested": {"task_success": True}}})
    frames["left"].q[0] = .3
    with pytest.raises(ValueError, match="state"):
        proto.request(frames, {})
    proto.h.model_call.assert_not_called()


@pytest.mark.parametrize("name", [
    "libero", "libero_retry", "libero_seated", "libero_local",
    "libero_local_transit", "libero_local_offset", "libero_cheese",
])
def test_manipulation_fixture_requests_lift_transfer_release_and_retreat(name):
    """Validate the intent only. Contact and separation require a physics replay."""
    from pathlib import Path
    from reham.agent.client import FrozenReplies

    path = Path(__file__).resolve().parents[1] / "fixtures/manipulation" / f"{name}.jsonl"
    replay = FrozenReplies(path)
    if name == "libero_retry":
        baseline = FrozenReplies(path.with_name("libero.jsonl")).answers
        assert replay.answers[:2] + replay.answers[3:] == baseline
        assert replay.answers[2]["ops"] == baseline[1]["ops"][1:]
    if name == "libero_seated" or name.startswith("libero_local"):
        baseline = FrozenReplies(path.with_name("libero.jsonl")).answers
        assert replay.answers[0] == baseline[0]
        assert replay.answers[-1]["s"] == "block"
        if name == "libero_seated":
            assert replay.answers[1]["ops"][:2] == baseline[1]["ops"][:2]
            assert replay.answers[1]["ops"][-2:] == baseline[1]["ops"][-2:]
        if name.startswith("libero_local_"):
            local = FrozenReplies(path.with_name("libero_local.jsonl")).answers
            assert replay.answers[1]["ops"][0].startswith("T ")
            assert replay.answers[1]["ops"][1:] == local[1]["ops"][1:]
    segments = []
    for index, raw in enumerate(replay.answers):
        result = compile_dsl(raw, frame_id=index, views={"external": (512, 512), "wrist": (512, 512)})
        batch = ActionBatch.parse(result, index)
        if not index:
            assert len(batch.measurements) == (1 if name == "libero_cheese" else 2)
            assert batch.actions[0].candidates[0].target.reference == "anchor"
        segments.extend(batch.actions)
    actions = [s.candidates[0] for s in segments]
    close = next(i for i, a in enumerate(actions) if a.gripper == "close")
    opening = next(i for i, a in enumerate(actions) if a.gripper == "open")
    assert close < opening
    assert actions[close+1].target.xyz_m[2] > 0
    assert any(a.target.xyz_m[0] or a.target.xyz_m[1] or a.target.anchor_id for a in actions[close+1:opening])
    assert actions[opening+1].target.xyz_m[2] > 0 and segments[opening+1].checkpoint == "released"
