"""Native OSC relief is useful only when its null space can improve the selected joint."""
from types import SimpleNamespace

import numpy as np
import pytest

from reham.execution.recovery import ReliefIntent
from reham.robots.panda.servo import PandaServo
from reham.robots.panda.sim_iface import Frame, SimRobot
from reham.robots.panda.robot_model import RobotModel


@pytest.mark.parametrize("joint, feasible", [(6, True), (4, False)])
def test_limit_relief_preserves_the_cartesian_target_and_rejects_zero_gain(joint, feasible):
    q = np.zeros(9)
    q[joint] = 1.99
    h = SimpleNamespace()
    h.rm = SimpleNamespace(limits=np.tile([-2., 2.], (7, 1)), mass_matrix=lambda q: np.eye(7))
    h.cm = SimpleNamespace(rm=h.rm, dt=.05, kp_null=10., coupling=lambda q: (None, np.eye(6, 7)),
                           predict=lambda A, delta, v: (np.zeros(6), v))
    m = PandaServo.__new__(PandaServo)
    m.h = h
    m.rb = SimpleNamespace(q=lambda: q, eef_pose=lambda: (np.eye(3), np.zeros(3)),
                           joint_vel=lambda: np.zeros(9))
    intent = ReliefIntent(np.eye(3), np.array([0., .002, 0.]), q[:7].copy(), -1.)
    relief = m.propose_limit_relief(q, intent, joint, 1.)
    assert relief.feasible is feasible
    if feasible:
        assert relief.improvement_rad > 0. and relief.bias is None
        np.testing.assert_array_equal(relief.command.R, intent.R)
        np.testing.assert_array_equal(relief.command.p, intent.p)
        assert relief.predicted[joint] < q[joint]
        # A plausible wrist improvement still has no authority to enter
        # self-collision. The native arm check sees the whole biased pose.
        from reham.robots.panda.step_gate import gate_for
        m.rb.steps = 0
        m.rb.step = lambda *a, **k: pytest.fail("submitted a self-colliding relief")
        m.self_guard = object()
        m._self_collision = lambda state: ("robot_self_collision"
                                           if state[joint] < q[joint] else None)
        gate = gate_for(m.rb, m.h.cm)
        gate.motion = m
        tick = gate.commit_one(relief.command, "contact", q_pred=relief.predicted)
        assert tick.reason == "robot_self_collision" and not tick.executed and m.rb.steps == 0
    else:
        assert relief.reason == "no_margin_gain"


def test_parallel_jaws_still_cover_lateral_sweep():
    model = RobotModel.__new__(RobotModel)
    model._pad_tip_z, model._pad_inner_open = .027, .04
    sweep = model.gripper_sweep(.08, .012)
    assert sweep.axial_delta_m == sweep.max_advance_m == 0.
    assert sweep.half_gap_bounds_m == (.006, .04)
    assert Frame.dt_s == SimRobot.dt_s == .05


def test_parallel_jaw_grasp_must_show_motion_even_with_zero_axial_sweep():
    from .servo import _turbo_servo
    m = _turbo_servo(finger=.08)
    m.h.gripper_geom = {"pad_inner_open": .04}
    op = dict(skill="set_gripper", gripper="close", profile="contact")
    ok, why, info = m._contact(op, *m.rb.eef_pose(), "parcel")
    assert not ok and why == "segment_stall" and info["close_check"] == "no_finger_motion"
    assert m.rb.steps == 12 and m.gap_floor is None


def test_thin_payload_needs_an_uninterrupted_measured_rise():
    m = PandaServo.__new__(PandaServo)
    p = np.zeros(3)
    m.rb = SimpleNamespace(steps=0, eef_pose=lambda: (np.eye(3), p))
    m.h = SimpleNamespace(gripper_geom={"pad_inner_open": .04})
    m.gripper_command = "close"
    assert not m._thin_run_read(.001).certified
    p[2], m.rb.steps = .02, 2
    assert not m._thin_run_read(.001).certified
    p[2], m.rb.steps = .033, 3
    assert m._thin_run_read(.001).certified
    m.rb.steps = 4
    assert not m._thin_run_read(.0002).certified


def test_observed_opening_keeps_asymmetric_pad_evidence():
    rb = SimRobot.__new__(SimRobot)
    rb.model = SimpleNamespace(gripper_geometry=lambda arm: {"pad_inner_open": .041})
    q = np.r_[np.zeros(7), .021, -.031]
    assert rb.measured_opening(q) == pytest.approx(.054)
    assert rb.measured_opening(q, conservative=True) == pytest.approx(.044)
    q[7] = -.002
    assert rb.measured_opening(q, conservative=True) == 0.


def test_fast_open_cannot_end_during_gripper_motor_latency():
    from .servo import _turbo_servo
    from reham.execution.servo import ContactProgress
    # Encoders from the real run at ticks 423..427. All four motor commands
    # are open. The small changes are below the convergence threshold.
    m = _turbo_servo(finger=.0617513)
    from .servo import jaw_encoder
    m.rb.q = lambda: np.r_[np.zeros(7), [.5 * m.rb.finger + .0005, -.5 * m.rb.finger - .0005]]
    m.rb.measured_opening = jaw_encoder(-.0005)
    m.gripper_command = "close"
    m.h.gripper_geom = {"pad_inner_open": .0395}
    R, p = m.rb.eef_pose()
    progress = ContactProgress(m, "set_gripper", -1., p, history=18)
    progress.stable = 2
    info = {"position_error_m": 0., "orientation_error_rad": 0.}
    def read(index, gap):
        m.rb.finger = gap
        m.gaps.append(gap)
        return progress.gripper(index, R, p, p, info, None, False)
    for n, gap in enumerate((.0617497, .0617481, .0617888, .0619137), 1):
        assert read(n, gap) is None
    assert progress._grip_converged(m.settled_response, False, 4, m.rb.finger, m.gaps)
    assert read(5, .063) is None
    assert read(6, .069) is None
    assert read(7, .0721) is None
    assert read(8, .074)[:2] == (True, "stable_gap")


@pytest.fixture(scope="module")
def native_panda():
    import mujoco
    from robosuite.models.grippers import PandaGripper
    from robosuite.models.robots import Panda
    from reham.robots.panda.body import ControllerModel
    from reham.robots.panda.arm_stroke import ArmStrokeCheck

    arm = Panda(idn=0)
    arm.add_gripper(PandaGripper(idn=0))
    xml = arm.get_xml().replace("<actuator>", '<compiler angle="radian"/><actuator>', 1)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rm = RobotModel(model, data)
    h = SimpleNamespace(rm=rm, cm=ControllerModel(rm), held=None)
    return h, ArmStrokeCheck(h)


@pytest.mark.parametrize("case", ["clear", "palm", "unknown_finger", "self", "joint", "incomplete",
                                   "arm_once", "palm_once", "partial_map", "nan_distance"])
def test_osc_recovery_checks_the_same_final_command_and_settle_horizons(native_panda, case):
    from collections import deque
    from reham.execution.steps import StepLedger
    from reham.execution.recovery import RecoveryMotion
    from reham.execution.servo import ContactServo, ServoPolicy
    from reham.robots.droid.reham import ReHAMMotion
    assert ReHAMMotion.__bases__ == PandaServo.__bases__ == (ServoPolicy,)
    assert ReHAMMotion._contact is PandaServo._contact is ContactServo._contact
    assert ReHAMMotion._relief_gates is PandaServo._relief_gates is RecoveryMotion._relief_gates
    m = PandaServo.__new__(PandaServo)
    m.h, m.self_guard = native_panda
    rm = m.h.rm
    q = np.array([0., -.3, 0., -2., 0., 1.7, rm.limits[6,1] - .019, .02, -.03])
    start = q.copy()

    def pose():
        R, p = rm.site_pose(q[None])
        return R[0], p[0]

    def submit(R, p, grip, posture):
        # The test transport acknowledges the exact plant forecast. The first
        # release or collision veto must happen before this function runs.
        q[:7] = rb.step_gate._predict(SimpleNamespace(R=R, p=p, posture=posture))
        rb.steps += 1

    seen, restored = [], []

    def scene(Q, exclude, *, finger, exact, unknown):
        assert exact and not exclude
        np.testing.assert_equal(rm.full_q(Q, finger)[:,7:], np.broadcast_to(start[7:], (len(Q), 2)))
        seen.append(unknown)
        distances = {key: np.full(len(Q), .1) for key in ("finger", "palm", "arm")}
        if case.endswith("_once"):
            distances[case.removesuffix("_once")][1] = -.001
        if case == "palm":
            distances["palm"][2] = -.001
        if case == "unknown_finger" and unknown:
            distances["finger"][2] = -.001
        if case == "partial_map" and unknown:
            distances.pop("finger")
        if case == "nan_distance" and unknown:
            distances["finger"][1] = np.nan
        return distances

    rb = m.rb = SimpleNamespace(steps=0, q=lambda: q.copy(), eef_pose=pose, joint_vel=lambda: np.zeros(9),
                              finger_opening=lambda: .05, wrench=lambda: (np.zeros(3), np.zeros(3)),
                              posture=np.clip(q[:7], rm.limits[:7,0]+.15, rm.limits[:7,1]-.15),
                              ctrl=SimpleNamespace(update_initial_joints=restored.append),
                              step=submit, step_ledger=StepLedger(), grip_cmd=-1.)
    home = rb.posture.copy()
    m.gripper_command, m.gap_floor, m._obstacle_stop = "open", None, None
    m.gaps, m.frames = deque(maxlen=5), ()
    m._contact_clearances = lambda *args: {"arm": (.3, np.zeros(3), .01)}
    m._contact_checker = lambda: SimpleNamespace(attached=None, clearance=scene)
    native_rollout = m._pin_settle
    rollouts = []

    def settle(*args):
        qs = native_rollout(*args)
        assert len(qs) == 2
        rollouts.append(qs)
        if len(rollouts) == 1:
            if case == "incomplete":
                return []
            if case == "self":
                # A physically folded wrist collides with the robot base.
                qs[0][:] = [-.839345687, -1.24671139, 2.55426807, -2.92524748,
                            1.16870926, .82839027, 1.94636926]
            if case == "joint":
                qs[1][0] = rm.limits[0, 1] + .001
        return qs

    m._pin_settle = settle
    ok, why, data = m._contact({"skill": "wait", "max_steps": 1}, *pose(), None)
    assert len(rollouts) == 2
    if case == "clear":
        assert ok and why == "wait_elapsed" and rb.steps == 1 and seen == [False, True]
        assert len(restored) == 1
        np.testing.assert_equal(restored[0], home)
        np.testing.assert_equal(rb.posture, home)
        assert q[6] < start[6] - .0001
        return
    assert not ok and rb.steps == 0 and rb.step_ledger.receipts == [] and not restored
    assert data["horizon"] == ("one_step" if case.endswith("_once") else "settle")
    invalid = case in ("incomplete", "partial_map", "nan_distance")
    assert data["relief"] == ("invalid_rollout" if invalid else case.removesuffix("_once"))
    assert why == ("joint_limit" if invalid or case == "joint"
                   else "robot_self_collision" if case == "self" else "obstacle_clearance")
    np.testing.assert_equal(q, start)


def test_mujoco_contact_guard_reports_a_real_pair_and_signed_gradient(native_panda):
    from reham.execution import self_escape
    m = PandaServo.__new__(PandaServo)
    m.h, m.self_guard = native_panda
    m.gripper_command = "open"
    q = m.h.rm.full_q([-.839345687, -1.24671139, 2.55426807, -2.92524748,
                       1.16870926, .82839027, 1.94636926])[0]
    guard = m._f7_guard("wait")
    guard.start(q)
    witness = guard.clearance_at(q).fine
    assert witness.d < -.0005 and witness.pair is not None
    assert self_escape.has_finger(m.h.rm, witness.pair)
    grad = self_escape.witness_gradient(m.h.rm, q, witness)
    step = np.r_[.0001 * grad / np.linalg.norm(grad), 0., 0.]
    assert m.self_guard.distance(q + step).d > witness.d
    feedback = m._f7_feedback(guard, q, "entered_band")
    assert feedback["self_pair"] == m.self_guard.pair_name(witness.pair)
    assert feedback["self_clearance_m"] == pytest.approx(witness.d, abs=1.e-5)


def test_close_with_one_stuck_pad_remains_unverified_on_retry():
    from .servo import _turbo_servo
    motion = _turbo_servo(finger=.08)
    motion.h.gripper_geom = {"pad_inner_open": .04}
    rb = motion.rb
    rb.q = lambda: np.r_[np.zeros(7), .04 if not rb.steps else .012, -.04]
    rb.finger_opening = lambda: rb.measured_opening(rb.q())
    action = dict(skill="set_gripper", gripper="close", profile="contact")
    for attempt in range(2):
        ok, reason, info = motion._contact(action, *rb.eef_pose(), "parcel")
        assert not ok and reason == "segment_stall" and info["close_check"] == "one_pad_blocked"
        np.testing.assert_allclose(info["slide_motion_m"], [.028, 0.])
        assert rb.steps == 12 * (attempt+1) and motion.gap_floor is None


def test_same_relative_lift_reaches_both_native_actuators():
    # No perception, cameras, object truth or task scoring. The empty-space
    # fixture keeps the actuator, predictor and contact observer in the loop.
    import robosuite
    from robosuite.controllers import load_controller_config
    from collections import deque
    from droid.contact_plant import WallPlant, make_robot, make_motion, P_A, start_pose
    from reham.robots.droid.droid_model import DroidRobotModel, DroidControllerModel
    from reham.robots.panda.body import ControllerModel
    from reham.robots.panda.arm_stroke import ArmStrokeCheck

    cfg = load_controller_config(default_controller="OSC_POSE")
    cfg["control_delta"] = False
    env = robosuite.make("Lift", robots="Panda", controller_configs=cfg, has_renderer=False,
                         has_offscreen_renderer=False, use_camera_obs=False, control_freq=20,
                         ignore_done=True, hard_reset=False, initialization_noise=None)
    try:
        env.reset()
        cartesian = PandaServo.__new__(PandaServo)
        rb = cartesian.rb = SimRobot(env)
        cartesian.h = SimpleNamespace(rb=rb, rm=rb.model, held=None, checker=SimpleNamespace(attached=None),
                                      cm=ControllerModel(rb.model),
                                      gripper_geom=rb.model.gripper_geometry(rb.q()[:7]))
        cartesian.self_guard = ArmStrokeCheck(cartesian.h)
        cartesian.gripper_command = "open"
        cartesian.gap_floor = cartesian._obstacle_stop = None
        cartesian.gaps, cartesian.frames = deque(maxlen=5), ()
        cartesian._contact_checker = lambda: None
        cartesian._contact_clearances = lambda *args: {"arm": (1., np.zeros(3), .005),
                                                       "palm": (1., np.zeros(3), .003)}
        rm = DroidRobotModel()
        joint = make_motion(rm, DroidControllerModel(rm), make_robot(rm, WallPlant(rm, start_pose(rm, P_A))))
        action = {"skill": "move_relative", "profile": "contact", "gripper": "open"}
        delta = np.array([0., 0., .020])
        for motion, channels, rate in ((cartesian, 7, 20), (joint, 8, 15)):
            rb = motion.rb
            R, p = rb.eef_pose()
            target = p + delta
            # A preflight veto cannot reach either transport.
            rb.step_pre = lambda *args: ("obstacle_clearance", {"body": "arm"})
            assert motion._contact(action, R, target, None)[:2] == (False, "obstacle_clearance")
            assert rb.steps == 0 and not rb.step_ledger.receipts
            rb.step_pre = None

            # No executable proposal exists for a singular native predictor.
            original = motion.h.cm.coupling
            def singular(_):
                raise np.linalg.LinAlgError("rank deficient")
            motion.h.cm.coupling = singular
            assert motion._contact(action, R, target, None)[:2] == (False, "kinematic_reach_limit")
            assert rb.steps == 0 and not rb.step_ledger.receipts
            motion.h.cm.coupling = original
            ok, reason, detail = motion._contact(action, R, target, None, step_cap=120)
            assert ok and reason == "arrived" and not detail.get("constrained")
            displacement = rb.eef_pose()[1]-p
            assert np.linalg.norm(displacement - delta) <= .002
            assert rb.dt_s == pytest.approx(1./rate)
            assert rb.steps > 1 and rb.step_ledger.summary() == {
                "issued": rb.steps, "executed": rb.steps, "acknowledged": rb.steps, "unresolved": 0}
            assert all(len(r.command) == channels and len(r.predicted) == 7 and len(r.measured) == 9
                       and r.phase == "contact" and r.post_status == "ok" for r in rb.step_ledger.receipts)
            stats = motion._f2_segment.summary()
            assert stats["free_steps"] == rb.steps and not stats["contact_steps"]
            print(f"{type(rb).__name__} {rb.steps} steps, delta_mm={np.round(1.e3 * displacement, 4)}, "
                  f"free_ratio={stats['free_ratio_min']}, band_steps={stats['band_steps']}")
    finally:
        env.close()


def test_relief_checks_the_full_unresolved_payload_against_native_arm(native_panda):
    m = PandaServo.__new__(PandaServo)
    m.h, m.self_guard = native_panda
    rm = m.h.rm
    q = np.array([0., -.3, 0., -2., 0., 1.7, 1., .02, -.03])
    R, p = rm.fk(q[None])
    rotation, site = rm.site_pose(q[None], R, p)
    link = next(b for b in rm.arm_chain[:-2] if b in m.self_guard.samples)
    arm_point = R[0, link] @ m.self_guard.samples[link][0] + p[0, link]
    extra = (arm_point - site) @ rotation[0]
    checker = SimpleNamespace(attached=SimpleNamespace(pts_site=np.zeros((1,3))))
    assert m._pin_payload_self(checker, q[None,:7], q)[0] > .005
    checker.attached.pts_site = np.vstack([checker.attached.pts_site, extra])
    assert m._pin_payload_self(checker, q[None,:7], q)[0] < 1.e-10

def test_native_residual_detectors_share_the_contact_rule(native_panda):
    from reham.execution.contact_detector import TransitContactDetector
    from reham.robots.droid.guard import ContactDetector as JointDetector
    from reham.robots.panda.guard import ContactDetector as OscDetector

    assert JointDetector.guard is OscDetector.guard is TransitContactDetector.guard
    assert JointDetector.update is OscDetector.update is TransitContactDetector.update
    h, _ = native_panda
    q = np.array([0., -.3, 0., -2., 0., 1.7, 1., .02, -.03])
    R, p = h.rm.site_pose(q[None])
    rb = SimpleNamespace(q=lambda: q.copy(), joint_vel=lambda: np.zeros(9),
                         last_goal=(R[0], p[0] + [.005, 0., 0.]))
    detector = OscDetector(h.cm)
    guard = detector.guard("contact")
    assert guard(rb, None, None, 0) is None
    assert guard(rb, None, None, 1) is None
    assert detector.e_min < detector.last["err"] < detector.cfg["strong"]*detector.e_min
    assert guard(rb, None, None, 2) == "contact"
    # A motionless gripper cannot provide a travel direction. Even strong
    # wrist force alone must leave the contact decision false after reset.
    rb.last_goal = (R[0], p[0])
    guard = detector.guard("contact")
    for k in range(6):
        assert guard(rb, np.array([30., 0., 0.]), np.zeros(3), k) is None

def test_shared_pin_self_and_thin_evidence_reaches_both_drives_without_mutating_failure():
    from reham.robots.droid.reham import ReHAMMotion
    from reham.execution.servo import ServoPolicy

    for driver in (PandaServo, ReHAMMotion):
        assert driver.segment_evidence is ServoPolicy.segment_evidence
        assert driver._failure_details is ServoPolicy._failure_details
        motion = object.__new__(driver)
        info = dict(detail=dict(pinned_start=True, pin_reason="below_floor", joint=5, unrelated=7))
        actual = motion._failure_details(info)
        assert actual == dict(**info, pinned_start=True, pin_reason="below_floor", joint=5)
        assert set(info) == {"detail"}
        log = []
        motion.h = SimpleNamespace(log=lambda key, **kw: log.append((key, kw)),
                                   gripper_geom={"pad_inner_open": .04},
                                   rm=SimpleNamespace(pad_gaps=np.array([.0847, .00155]),
                                                      pad_thetas=np.array([0., .8]), theta_max=.8))
        motion.rb = SimpleNamespace(finger_opening=lambda: .0018)
        motion.gripper_command = "close"
        result = dict(reason="robot_self_collision", self_stop="approach", candidate=0)
        motion.segment_evidence(result)
        assert log == [("v9_f7_feedback", dict(decision="info", candidate=0, self_stop="approach"))]
        assert result["thin_check"] == dict(fingers_off_closed_stop=True, certified_hold=False)
        motion.gripper_command = "open"
        result = dict(reason="stable_gap")
        motion.segment_evidence(result)
        assert "thin_check" not in result
