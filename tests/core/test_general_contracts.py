"""Physical counterexamples from the general audit, with positive controls.

No measurements, success flags or contacts from a simulator enter the policy.
"""
from contextlib import ExitStack
import json
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
from test_one_system import make_session, reply
from reham.execution.trace import TraceSession
from traceplan import synthetic
from traceplan.service import TraceService
from traceplan.contract import EndCandidate
import numpy as np
from reham.execution.batch import ActionBatch
from reham.execution.observation import BoxChecker, LoadObservation
from reham.execution.ownership import BatchGrasps
from reham.execution.transit import contact_target
from reham.perception.frames import Frame
from reham.world.scene import SceneMap, FREE, mask_points, voxel_down
from reham.world.snapshot import build_snapshot
from traceplan.contract import Spheres, GROUPS
from traceplan.search import end_test


def rig(scene):
    robot = NS(points=NS(group=None, radius=None))
    h = NS(objects={}, held=None, id_map={}, scene=scene, table_z=scene.table_z,
           rb=NS(eef_pose=lambda: (np.eye(3), np.zeros(3))),
           wrist_views=("wrist",))
    h.checker = BoxChecker(robot, scene, h.objects)
    return h


def test_same_voxel_new_surface_invalidates_the_actual_launch():
    scene = SceneMap([0.] * 3, [.20] * 3, res=.01)
    scene.state.fill(FREE)
    p = np.array([[.025, .105, .125]])
    q = p + [0., .004, 0.]
    scene.add_surface(p)
    h = rig(scene)
    h.rb.q = lambda: np.zeros(9)
    reasons = []
    h.log = lambda event, **data: reasons.append(data["reason"])

    class Planner(TraceSession):
        def robot_geometry(self):
            return NS(limits={"dt": .05})

    tm = Planner(h, device="cpu")
    old = tm._snapshot("test")
    req = NS(request_id="test", _launch_domain=None, limits=tm.geometry.limits,
             meta=dict(tag="test", observation_s=0., finger_slides_m=np.zeros(2)))
    resp = NS(timed=NS(t=[0., .05]), valid_while=dict(holding=None, start_q=np.zeros(7), scene_version=old.version))
    assert tm.valid(req, resp, old)
    assert old.exact(q, (), False)[0] == pytest.approx(.002)

    scene.add_surface(q)
    new = tm._snapshot("test")
    assert np.array_equal(old.occ, new.occ)
    assert old.meta["exact_revision"] != new.meta["exact_revision"]
    assert new.exact(q, (), False)[0] == pytest.approx(-.002)
    # The exact query follows the live checker. The stored certificate must not.
    assert not tm.valid(req, resp, old)
    assert reasons == ["exact_geometry_changed"]


def two_objects():
    # The two cameras look at disjoint patches. The scripted detector provides one local
    # mask per image. Keep the map fixed, independent of the assignment of the target.
    mask = np.zeros((16, 16), bool)
    mask[4:12, 4:12] = True
    def camera(name, x):
        T = np.diag([1., -1., -1., 1.])
        T[0, 3], T[2, 3] = x, 1.
        K = np.array([[300., 0., 8.], [0., 300., 8.], [0., 0., 1.]])
        return Frame(name, np.zeros((16, 16, 3), np.uint8), np.where(mask, .5, np.nan),
                     K, T, np.zeros((16, 16), bool), 0, np.zeros(9))
    obs = LoadObservation()
    scene = SceneMap([-.25, -.1, .3], [.25, .1, .6], table_z=.3)
    obs.h = h = rig(scene)
    h.seg = NS(detect=lambda rgb, name: [(mask, .9)])
    obs.frames = [camera("head", -.015), camera("wrist", .015)]
    patches = [voxel_down(mask_points(fr, mask, erode=1), .004) for fr in obs.frames]
    for fr in obs.frames:
        scene.integrate(fr)
    scene.finalize()
    goal = np.array([-.015, 0., .5])
    auto = obs._object_points("block", goal[None])
    bodies = Spheres(np.array([[-.030, 0., 0.], [.030, 0., 0.]]), np.full(2, .004),
                     np.full(2, GROUPS.index("finger")))
    out = dict(auto_left_points=int((auto[:, 0] < 0).sum()), auto_right_points=int((auto[:, 0] > 0).sum()))
    for label, points in (("left_only", patches[0]), ("automatic", auto)):
        with contact_target(h, "block", points) as entity:
            snap = build_snapshot(h)
            verdict = end_test(snap, bodies, np.eye(3), goal, entity=entity, contact=True)
            out[label] = dict(version=snap.version, ok=verdict["ok"],
                              worst_mm=round(1000*verdict["worst"]["clearance"], 4),
                              sigma_mm=round(1000*np.sqrt(snap.entities[entity].cov[0, 0]), 4))
        out[label]["same_snapshot_ok_after_scope"] = end_test(
            snap, bodies, np.eye(3), goal, entity=entity, contact=True)["ok"]
    # Independent semantic-memory probe with a scripted positive grip signal.
    b = BatchGrasps()
    anchors = {"left": dict(xyz_m=goal, query="block"), "right": dict(xyz_m=[.015, 0., .5], query="block")}
    for c, held, gap in ((dict(skill="move_to_pose", anchor_id="left"), False, .05),
                         (dict(skill="set_gripper", gripper="close"), True, .01)):
        b.observe(dict(ok=True, candidate=0), dict(candidates=[c], object="block"), anchors, gap, goal, held=held)
    out["removed_semantic_anchors"] = b.handoff(anchors)
    return out


def run_to_second_request(session):
    h = session.h
    status = session.run([h.capture(view) for view in session.views])
    assert status == 'blocked' and len(h.astra.calls) == 2, (status, h.ledger)
    assert h.astra.stats()['live_model_calls'] == 0
    request = json.loads(next(h.run_dir.glob('02*.request.json')).read_text())
    context = json.loads(request['input'][-1]['content'][0]['text'])['context']
    return request, context


def candidate_feedback(root, reverse):
    """Hold the state fixed, inject two distinct zero-command controller refusals."""
    targets = ['C d .01,0,0', 'C d -.01,0,0']
    if reverse:
        targets.reverse()
    session = make_session(root, script=[reply('exec', ' | '.join(targets) + ' obj=part'), reply('block')])
    h = session.h
    attempts = []

    def refuse(candidate, R, p, name):
        self_stop = candidate['xyz_m'][0] > 0
        reason = 'robot_self_collision' if self_stop else 'obstacle_clearance'
        attempts.append(dict(index=h.rb.step_candidate_index, reason=reason))
        return False, reason, dict(self_stop='elbow') if self_stop else dict(body='palm')

    session.motion._contact = refuse
    request, context = run_to_second_request(session)
    assert h.rb.steps == 0 and len(attempts) == 2
    return dict(attempts=attempts, commands=len(h.rb.step_ledger.receipts),
                feedback=context['feedback'], visible_in_request={
                    row['reason']: row['reason'] in json.dumps(request) for row in attempts})


def suspended_intent(root):
    """Same observation checkpoint and same measured state. Only the remaining wait differs."""
    requests, queues = [], {}
    for duration in (1, 120):
        script = [reply('exec', 'wait 1 @obs', f'wait {duration}'), reply('block')]
        session = make_session(root / str(duration), script=script)
        req, ctx = run_to_second_request(session)
        assert session.h.rb.steps == 1
        requests.append(req)
        queues[f'wait {duration}'] = ctx['queue_remaining']
    return dict(queues=queues, identical_second_requests=requests[0] == requests[1])


def trace_diagnosis():
    """Adapt tests/trace/test_traceplan.py's explicit 5 mm window. No claim of default frequency."""
    block = dict(id='block', center=[.5, 0., .1], half=[.05, .05, .1])
    snap = synthetic.box_scene(boxes=[block], cov=.02)
    scene = dict(synthetic.standard_scenes()['S1'], snap=snap)
    end = EndCandidate(synthetic.R_DOWN, np.r_[.5, 0., .2], q=np.zeros(7),
                       approach=np.r_[0., 0., -1.], standoff='auto', window=.005, entity='block')
    req = synthetic.make_request(scene, ends=[end])
    resp = TraceService({'device':'cpu'}).plan(req, snap, synthetic.trivial_arm_check)
    summary = TraceSession.why(NS(h=NS(nearest_obstacle=lambda x: None)), resp)
    return dict(result=resp.result, look_at=resp.look_at, summary=summary)



@pytest.fixture
def fixed_computation_time():
    # Physical time still advances from driver receipts at the chosen frequency.
    with ExitStack() as stack:
        for module in ('agent.loop', 'agent.session', 'perception.measurement'):
            stack.enter_context(patch(f'reham.{module}.monotonic', lambda: 5.))
        yield


@pytest.mark.parametrize('reverse', [False, True])
def test_m1_two_refusals_visible_without_commands(tmp_path, fixed_computation_time, reverse):
    result = candidate_feedback(tmp_path, reverse)
    assert result['commands'] == 0
    assert [row['index'] for row in result['attempts']] == [0, 1]
    assert all(result['visible_in_request'].values())
    feedback = json.dumps(result['feedback'])
    assert 'elbow' in feedback and 'palm' in feedback


def test_m1_suspended_duration_survives(tmp_path, fixed_computation_time):
    result = suspended_intent(tmp_path)
    assert not result['identical_second_requests']
    for n in (1, 120):
        c, = result['queues'][f'wait {n}'][0]['candidates']
        assert c['max_steps'] == n


def test_m1_look_at_reaches_summary():
    result = trace_diagnosis()
    assert result['result'] == 'not_certifiable'
    assert result['look_at']['axis'] == 'lateral'
    assert result['summary'].get('look_at') == result['look_at']


def test_m2_same_name_does_not_exempt_another_surface():
    result = two_objects()
    assert not result['left_only']['ok']
    assert not result['automatic']['ok'] and result['auto_right_points'] == 0
    assert result['auto_left_points'] > 0


def test_m2_grasp_does_not_revoke_namesakes():
    assert two_objects()['removed_semantic_anchors'] == ['left']


def test_m3_snapshot_does_not_consult_live_permission_scope():
    result = two_objects()
    for key in ('left_only', 'automatic'):
        assert result[key]['same_snapshot_ok_after_scope'] == result[key]['ok']


def test_m1_one_validated_batch_per_reply(tmp_path, fixed_computation_time):
    session = make_session(tmp_path, script=[reply('exec', 'wait 1 @obs', 'wait 120'), reply('block')])
    with patch.object(ActionBatch, 'parse', wraps=ActionBatch.parse) as parse:
        run_to_second_request(session)
    assert parse.call_count == 2


def test_m1_suspended_intent_has_original_indices_and_measurement_domain():
    from reham.agent.actions import compile_batch
    from reham.execution.engine import suspend
    _, batch = compile_batch(reply('exec', 'C d 0,.001,0 @obs', 'T 0,0,.3 | T @p+.02,0,0 down90'),
                             frame_id=8, views={}, active_anchors={'p': dict(frame_id=3)})
    pending, = suspend(batch.actions[1:])
    assert pending["id"] == 'segment_02'
    first, second = pending["candidates"]
    assert [first["index"], second["index"]] == [0, 1]
    assert second["anchor_id"] == 'p' and second["offset_xyz_m"] == [.02, 0., 0.]
    assert second["source_frame_id"] == 3
    assert second["rotation"] == 'down' and second["directional"]


def test_m1_grouped_refusals_respect_ik_seeds_and_original_indices():
    from reham.execution.trace import rejected_goals
    req = NS(ends=[NS(v3_index=i) for i in (0, 0, 1, 1, 2)])
    dropped = [dict(end=0, why="blocked", group="palm", clearance=-.002),
               dict(end=1, why="no_posture"), dict(end=2, why="no_posture"),
               dict(end=4, why="insufficient_observation", look_at={"axis": "lateral"})]
    errors = rejected_goals(req, NS(stats=dict(ends_dropped=dropped)))
    assert set(errors) == {0, 2}  # a second valid posture survives for candidate 1
    assert errors[0]["group"] == "palm" and errors[0]["clearance_m"] == -.002
    assert errors[0]["other_causes"] == [dict(reason="no_posture")]
    assert errors[2]["look_at"] == {"axis": "lateral"}
