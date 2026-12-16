"""The same parsed grasp and release through native OSC and joint-position transports."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.agent.actions import compile_dsl
from reham.execution.batch import ActionBatch
from reham.execution.engine import execute_segment
from reham.execution.self_escape import SelfDistance
from reham.execution.steps import StepLedger
from reham.perception.frames import Frame
from reham.robots.droid.droid_model import DroidControllerModel, DroidRobotModel
from reham.robots.droid.droid_sim import DroidSimRobot, JointGate
from reham.robots.droid.reham import ReHAMMotion
from reham.robots.panda.servo import PandaServo
from reham.robots.panda.step_gate import StepCommitGate as OSCGate


@pytest.fixture(scope="module")
def intent():
    reply = dict(s="exec", why="Carry the sample, release and withdraw.", meas=[], boxes=None,
                 ops=["close obj=sample", "C d 0.018,0,0.018 keep obj=sample @held",
                      "open | open | open obj=sample", "C d 0,0,0.016 keep obj=sample @rel"])
    return ActionBatch.parse(compile_dsl(reply, frame_id=0, views={}), 0)


def panda(aperture):
    pytest.importorskip("mujoco")
    from reham.robots.panda.sim_iface import SimRobot

    # Locally linear Cartesian plant. SimRobot still publishes the real OSC wire
    # and measures both slides independently in the actuator's coordinate system.
    rb = SimRobot.__new__(SimRobot)
    rb.d = NS(qpos=np.r_[0., 0., .2, np.zeros(4), .04, -.04])
    rb.posture = rb.d.qpos[:7].copy()
    rb.ctrl = NS(update_initial_joints=lambda q: None)
    rb.model = NS(limits=np.tile([-2., 2.], (7, 1)), qpos_adr=np.arange(9),
                  site_pose=lambda q: (np.eye(3)[None], q[:, :3]), mass_matrix=lambda q: np.eye(7),
                  gripper_geometry=lambda q: dict(pad_inner_open=.04, pad_z=(-.01, .01), pad_y=.01))
    rb.joint_vel = lambda: np.zeros(9)
    rb.wrench = lambda: (np.zeros(3), np.zeros(3))
    cm = NS(rm=rb.model, dt=rb.dt_s, kp=150., kp_null=10., lam=.03, coupling=lambda q: (np.eye(6), np.eye(6, 7)),
            predict=lambda A, error, velocity: (.5 * error, velocity))

    def advance(wire):
        rb.d.qpos[:3] += .5 * (wire[:3] - rb.d.qpos[:3])
        gap = aperture(wire[-1], rb.finger_opening())
        rb.d.qpos[7:] = (.5 * gap, -.5 * gap)
        return None, None, False, {}

    rb.env = NS(step=advance)
    return rb, cm, PandaServo


def droid(aperture):
    # The scripted plant accepts the compensated float32 actuator positions.
    # The real linkage converts measured finger angles back to pad gap.
    rb = DroidSimRobot.__new__(DroidSimRobot)
    rm = rb.model = DroidRobotModel()
    rb.device, rb._arm_jidx, rb._finger_jidx = "cpu", list(range(7)), 7
    data = NS(joint_pos=np.r_[rm.init_q7, 0.][None], joint_vel=np.zeros((1, 8)), applied_torque=np.zeros((1, 8)))

    def advance(action):
        wire = action[0].numpy()
        assert wire.dtype == np.float32
        data.joint_pos[0, :7] = wire[:7]
        width = aperture(wire[7], rb.finger_opening())
        data.joint_pos[0, 7] = rm.theta_from_finger(.5 * width - rm._pad_offset)
        return None, None, False, False, {}

    rb.env = rb.robot = NS(step=advance, data=data)
    rb._init_controller()
    return rb, DroidControllerModel(rm), ReHAMMotion


def wrist(motion):
    """Calibrated optical rays see a patch at the pads or free space beyond."""
    rb = motion.rb
    R, p = rb.eef_pose()
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p - .20 * R[:, 2]
    depth = np.full((64, 64), .5)
    geometry = motion.h.gripper_geom
    z = np.mean(geometry["pad_z"])
    if hasattr(rb.model, "gripper_sweep"):
        z += rb.model.gripper_sweep(2 * geometry["pad_inner_open"], rb.finger_opening()).axial_delta_m
    depth[22:42, 23:41] = .2 + z
    K = np.array([[200., 0., 32.], [0., 200., 32.], [0., 0., 1.]])
    return Frame("wrist", np.zeros((64, 64, 3), np.uint8), depth, K, T,
                 np.zeros(depth.shape, bool), rb.steps, rb.q(), dt_s=rb.dt_s)


@pytest.mark.parametrize("plant", [panda, droid])
@pytest.mark.parametrize("mode", ["release", "insufficient-opening", "oscillating"])
def test_shared_grasp_carry_refusal_retry_and_acknowledged_release(intent, plant, mode):
    def aperture(grip, gap):
        if grip > 0:
            return max(.020, gap - .012)
        if mode == "oscillating" and gap > .060:
            return .069 if gap > .070 else .071
        return min(.026 if mode == "insufficient-opening" else .076, gap + .003 if gap < .025 else gap + .012)

    rb, cm, controller = plant(aperture)
    rb.steps, rb.step_queue, rb.grip_cmd, rb.max_steps, rb.on_step = 0, 1, -1., None, None
    rb.episode_id = "shared"
    rb.step_ledger = StepLedger()
    m = controller.__new__(controller)
    m.rb = rb
    if plant is panda:
        from reham.robots.panda.arm_stroke import ArmStrokeCheck
        m.self_guard = ArmStrokeCheck.__new__(ArmStrokeCheck)
        m.self_guard.distance = lambda q, cap: SelfDistance(cap, None, None, None)
    events, carried, retired = [], [], []
    m.h = NS(rb=rb, rm=rb.model, cm=cm, held=None, objects={}, id_map={}, checker=NS(attached=None),
             scene=NS(table_z=-1., cloud=np.empty((0, 3)), finalize=lambda: None),
             table_xy=(-2., 2., -2., 2.), visual_table_z=-1., workspace=NS(vacated_table_margin_m=.008),
             gripper_geom=rb.model.gripper_geometry(rb.q()[:7]), seg=NS(detect=lambda *args: ()),
             _clear_vacated=lambda *args, **kwargs: None, _clear_held_ghost=lambda *args: None,
             _forget_free=retired.append, log=lambda event, **data: events.append((rb.steps, event, data)))
    m._init_grasp()
    gate = m._contact_drive().gate
    assert isinstance(gate, OSCGate if plant is panda else JointGate)
    rb.step_ledger.bind(gate)

    def clear(checker, exclude, q, finger):
        carried.append((checker.attached, exclude))
        return {body: (1., np.zeros(3), .005) for body in ("arm", "palm", "payload")}

    m._contact_clearances = clear
    close, carry, opening, withdraw = intent.segments
    result = execute_segment(m, close)
    assert result["ok"] and result["reason"] == "stable_gap"
    assert m.gripper_command == "close" and m.close_step == 1
    assert rb.finger_opening() == pytest.approx(.020)
    closed_at = rb.steps
    assert m._stabilize_grip() is None
    assert m._attach(close["object"], frames=[wrist(m)])
    load, owner = m.h.checker.attached, m.h.held
    assert owner == load.oid and len(load.model_site) >= 8
    start = rb.eef_pose()[1]
    initial_payload = m._payload_world()
    carried.clear()
    assert execute_segment(m, carry)["ok"]
    assert carried and all(item is load and ids == (owner,) for item, ids in carried)
    np.testing.assert_allclose(rb.eef_pose()[1] - start, [.018, 0., .018], atol=.002)
    assert np.linalg.norm((m._payload_world() - initial_payload).mean(axis=0)) > .020

    # The first alternative is refused before transport. Admission of the second
    # must still see the measured hold, the original drive, and no extra receipt.
    before = rb.steps
    attempts, observations = [], []

    def veto(phase, cmd, predicted):
        # A failed opening after real ticks cannot try the third alternative.
        assert rb.step_candidate_index != 2
        if rb.steps == before:
            assert phase == "gripper" and cmd.grip < 0
            assert len(rb.step_ledger.receipts) == before and rb.grip_cmd > 0
            assert m.gripper_command == "close"
            assert m.h.checker.attached is load and m.h.held == owner and not retired
            attempts.append(rb.step_candidate_index)
            if rb.step_candidate_index == 0:
                return "obstacle_clearance", {}

    def observe():
        receipt = rb.step_ledger.receipts[-1]
        assert receipt.acknowledged and receipt.executed and rb.steps == receipt.step
        observations.append((rb.steps, m.gripper_command, m.h.held, m.h.checker.attached, len(retired)))

    rb.step_pre, rb.after_step = veto, observe
    result = execute_segment(m, opening)
    end_open = rb.steps
    assert attempts == [0, 1] and result["candidate"] == 1
    assert observations[0] == (before + 1, "open", None, None, 1)
    assert all(row[1:] == ("open", None, None, 1) for row in observations)
    assert not m.h.objects and not m.h.id_map
    if mode == "oscillating":
        assert not result["ok"] and result["gripper_check"] == "convergence_timeout"
        assert result["reason"] == "segment_stall" and result["duration_s"] == pytest.approx(6.)
        assert result["actions"] == end_open - before == round(6. / cm.dt)
    elif mode == "insufficient-opening":
        assert not result["ok"] and result["open_check"] == "insufficient_opening"
        assert result["reason"] == "segment_stall" and result["actions"] > 0
    else:
        assert result["ok"] and result["reason"] == "stable_gap"
        assert execute_segment(m, withdraw)["ok"]
        assert m.h.held is m.h.checker.attached is None and len(retired) == 1

    assert [(step, e["gripper"]) for step, event, e in events if event == "gripper_ack"] == [
        (1, "close"), (before + 1, "open")]
    assert [step for step, event, _ in events if event == "v3_detached"] == [before + 1]
    ledger = rb.step_ledger
    assert ledger.summary() == dict(issued=rb.steps, executed=rb.steps, acknowledged=rb.steps, unresolved=0)
    for step, row in enumerate(ledger.receipts, 1):
        assert (row.episode, row.queue, row.step) == ("shared", 1, step)
        assert row.post_status == "ok" and row.measured and row.predicted and row.posture
        assert row.phase == ("gripper" if row.step <= closed_at or row.segment == opening["id"] else "contact")
        assert len(row.command) == (7 if plant is panda else 8)
        assert row.candidate == int(row.segment == opening["id"])
        assert row.command[-1] == (1. if row.step <= before else (-1. if plant is panda else 0.))
