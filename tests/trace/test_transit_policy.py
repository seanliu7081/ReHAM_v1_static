"""One ranked proposal and measured handoff policy, with either drive calibration."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution.handoff import Handoff
from reham.execution.transit import TransitPolicy, compile_ends, contact_target
from reham.world.scene import SceneMap, OCC, FREE


def motion_rig(cls=TransitPolicy):
    motion = cls.__new__(cls)
    motion.gripper_command = "open"
    motion._refresh = lambda: None
    motion._attach = lambda name: True
    motion.trace_ladder = {"tube0":.004, "tube_k":.022, "v_min":.05, "guard":{"finger":.005}}
    rb = NS(steps=0, dt_s=.05, grip_cmd=-1., q=lambda: np.r_[np.zeros(7), .04, -.04])
    rb.eef_pose = lambda: (np.eye(3), np.array([0.,0.,-.03]))
    def ik(R, p, q, **kw):
        # Only the first upright pose lacks an IK posture away from limits.
        return np.full((1,7), 2.99 if p[0] == 0. and R[0,0] > 0 else 0.)
    tm = NS(begin_search=lambda: True)
    rm = NS(limits=np.tile([-3.,3.],(9,1)), solve_ik=ik)
    motion.h = NS(rb=rb, held=None, checker=NS(attached=None), rm=rm, tm=tm, log=lambda *a,**kw:None)
    motion.rb = rb
    motion.bridge = NS(pose_wxyz=lambda R,p: [*p,1.,0.,0.,0.])
    return motion


def contact(p):
    return dict(skill="move_to_pose", profile="contact", xyz_m=p, quaternion_wxyz=None)


def test_drive_classes_share_posture_search_and_guarded_handoff():
    pytest.importorskip("mujoco")
    from reham.robots.panda.servo import PandaServo
    from reham.robots.droid.reham import ReHAMMotion
    for fn in ("_transit", "_transit_grip", "_stabilize_grip", "candidate_pose"):
        assert getattr(PandaServo, fn) is getattr(ReHAMMotion, fn) is getattr(TransitPolicy, fn)
    receipts = []
    for cls in (PandaServo, ReHAMMotion):
        motion = motion_rig(cls)
        tm = motion.h.tm
        def move(ends, tag, **kw):
            chosen = next((e for e in ends if e.standoff == (0.,.03)), None)
            if chosen is None:
                return None
            tm.last_end = chosen
            tm.last_executed = NS(), NS(standoff=.03), chosen
            return NS(status="done")
        tm.move = move
        nxt = dict(candidates=[contact([0.,0.,.075])], _candidate_indices=[17])
        ok, why, detail = motion._transit([(5,np.eye(3),np.zeros(3))],None,next_segment=nxt)
        assert ok and why == "arrived" and detail["candidate"] == 5
        assert detail["next_entry"]["eligible_candidate_indices"] == [17]
        assert detail["standoff_m"] == .03
        assert motion._standoff_relay.valid_for(motion, 17)
        assert not motion._standoff_relay.valid_for(motion, 0)
        receipts.append(detail)
    assert receipts[0] == receipts[1]


def test_symmetric_wrist_is_last_and_requires_open_unloaded_hand():
    motion = motion_rig()
    goals = [(5,np.eye(3),np.zeros(3)), (7,np.eye(3),np.ones(3)*.01)]
    def proposals():
        return compile_ends(motion, goals, motion.rb.q(), .04, None)
    ends, events = proposals()
    assert [end.v3_index for end in ends] == [5, 5, 7, 7, 5, 5]
    assert [end.standoff for end in ends] == [0., (0., .03)] * 3
    assert events[0]["candidate"] == 5 and events[0]["upright_ends_before"] == 4
    assert events[0]["flipped_safe_ik"] and events[0]["original_ik_margin_rad"] < .1
    motion.gripper_command = "close"
    assert not proposals()[1]
    motion.gripper_command, motion.h.held = "open", 1
    assert not proposals()[1]


@pytest.mark.parametrize("drift,kept", [(.001, True), (.003, False)])
def test_carry_relay_requires_the_certified_standoff_pose(drift, kept):
    motion = motion_rig()
    relay = Handoff(np.zeros(3), np.array([0., 0., 1.]), .03, np.eye(3), eligible=(3,))
    motion.rb.eef_pose = lambda: (np.eye(3), relay.standoff_p + [drift, 0., 0.])
    motion._standoff_relay = None
    motion._carry_relay(relay, dict(candidates=[dict(skill="wait", profile="contact")]))
    assert (motion._standoff_relay is not None) == kept
    if kept:
        assert motion._standoff_relay.carried == 1 and motion._standoff_relay.eligible is None


def test_temporary_target_restores_prior_mapping_and_keeps_neighbor_on_abort():
    scene = SceneMap([0.,0.,0.], [.25,.25,.25], res=.01, table_z=0.)
    scene.state.fill(FREE)
    scene.state[10,10,10] = scene.state[11,10,10] = OCC
    scene.label[11,10,10] = 6
    points = np.array([[.105,.105,.105], [.115,.105,.105]])
    h = NS(objects={2:object()}, id_map={"part":2}, scene=scene)
    with pytest.raises(RuntimeError):
        with contact_target(h, "part", points):
            assert h.id_map["part"] != 2
            assert scene.label[11,10,10] == 6
            raise RuntimeError
    assert h.id_map == {"part":2} and list(h.objects) == [2]
    assert scene.label[10,10,10] == 0 and scene.label[11,10,10] == 6
