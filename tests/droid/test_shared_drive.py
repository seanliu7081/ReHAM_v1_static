"""Controller-level checks using the measured DROID drive and CPU wall plant."""
from types import SimpleNamespace

import numpy as np
import pytest

from reham.execution.recovery import ReliefIntent
from reham.robots.droid.droid_model import DroidControllerModel, DroidRobotModel
from reham.robots.droid.droid_sim import Frame
from .contact_plant import make_motion, make_robot, WallPlant, start_pose, P_A


@pytest.fixture(scope="module")
def model():
    rm = DroidRobotModel()
    return rm, DroidControllerModel(rm), start_pose(rm, P_A)


def drive(model):
    rm, cm, q0 = model
    return make_motion(rm, cm, make_robot(rm, WallPlant(rm, q0)))


@pytest.mark.parametrize("grip,gap,span,force,drift,arrives", [
    (1., .0035, .04, 2., 0., True),
    (-1., .0035, .04, 2., 0., False),   # open approach
    (1., .0035, .004, 0., 0., False),   # tiny correction
    (1., .008, .04, 0., 0., False),     # outside loaded approach tolerance
    (1., .0035, .04, 20., 0., False),   # blocked under load
    (1., .0031, .04, 0., .0006, False), # still crossing the target
])
def test_contact_rest_needs_progress_and_a_quiet_endpoint(model, grip, gap, span, force, drift, arrives):
    from reham.execution.servo import ContactProgress

    m = drive(model)
    R, p = m.rb.eef_pose()
    u = np.array([0., 0., 1.])
    goal = p + span * u
    progress = ContactProgress(m, "move_relative", grip, p, history=m.stall_history)
    for n in range(4):
        dp = (gap + (3 - n) * drift) * u
        result = progress.observe(n, R, goal - dp, goal, dp, u, span, np.linalg.norm(dp),
                                  0., False, False, 0., 0., 1., 1., force * u)
        if n < 3:
            assert result is None
    if arrives:
        assert result[:2] == (True, "arrived") and result[2]["arrival_basis"] == "compliant_rest"
    else:
        assert result is None


@pytest.mark.parametrize("velocity,expected", [(0., "wait_elapsed"), (.01, "wait_drift")])
def test_explicit_wait_reports_an_uncontrolled_slide(model, velocity, expected):
    m = drive(model)
    rb = m.rb
    def slide(action):
        rb.env.data.joint_pos[0, 0] += velocity
        return None, None, False, False, {}
    rb.env.step = slide
    candidate = dict(skill="wait", gripper="keep", profile="contact", max_steps=20)
    ok, reason, info = m._contact(candidate, *rb.eef_pose(), None)
    assert reason == expected and ok == (velocity == 0.)
    if not ok:
        assert info["position_error_m"] > .015 and 1 < rb.steps < 20
    else:
        assert rb.steps == 20


def test_local_load_allows_close_clearance_but_keeps_table_and_obstacle_checks(model):
    from reham.execution.motion import Checker
    from reham.world.scene import SceneMap, FREE

    m = drive(model)
    rm, _, q = model
    m._contact_model = rm
    del m._contact_clearances  # exercise the real geometry query instead of the empty test scene
    _, p = m.rb.eef_pose()
    scene = m.h.scene = SceneMap(p - .1, p + .1, res=.01)
    scene.state[:] = FREE
    scene.table_z = p[2] - .002
    ck = Checker(rm, scene)
    ck.attached = SimpleNamespace(pts_site=np.zeros((1, 3)))
    scene.finalize()
    scene.cloud = np.array([p + [ck.near.SAMPLING + .0015, 0., 0.]])
    rows = m._contact_clearances(ck, (), q, .04)
    assert rows["payload"][0] == pytest.approx(.0015)
    assert rows["plane_payload"][2] == .003
    assert rows["arm"][2] == .005 and rows["palm"][2] == .003
    for body, distance, blocked in [("payload", .0015, False), ("payload", .0003, True),
                                    ("payload", -.0002, True), ("plane_payload", .002, True)]:
        _, point, floor = rows[body]
        entry = {body: (.01, point, floor)}
        actual = {body: (distance, point, floor)}
        assert bool(m._contact_obstacle(ck, (), actual, entry, entry, p)) == blocked


def test_curve_interior_peak_and_wrist_relief_are_measured_before_submission(model):
    m = drive(model)
    rb, rm = m.rb, m.h.rm
    assert Frame.dt_s == rb.dt_s == pytest.approx(1/15)
    sweep = m.gripper_sweep(max(rm.pad_gaps), min(rm.pad_gaps))
    assert sweep.axial_delta_m == pytest.approx(.01350, abs=.00002)
    assert sweep.max_advance_m == pytest.approx(.01368, abs=.00002)
    assert sweep.tip_z_bounds_m[1] == pytest.approx(.03268, abs=.00002)
    rb.env.data.joint_pos[0, 4] = rm.limits[4,1] - .0001
    q = rb.q()
    intent = ReliefIntent(*rb.eef_pose(), q[:7].copy(), 1.)
    a = m.propose_limit_relief(q, intent, 4, .03)
    assert a.feasible and a.improvement_rad > 0. and a.bias[4] == -.03
    assert a.command.action.dtype == np.float32
    np.testing.assert_allclose(a.predicted, rb.step_gate._preview(a.command, None))
    assert not m.propose_limit_relief(q, intent, 4, .2).feasible
    assert not m.propose_limit_relief(q, intent, 0, .03).feasible
    assert not rb.steps


def test_opening_preserves_load_on_rejection_and_detaches_at_first_receipt(model):
    m = drive(model)
    rb = m.rb
    rb.grip_cmd = 1.
    m.gripper_command = "close"
    m._f0_failed_gap = .071
    m.h.held = 1
    m.h.checker.attached = load = SimpleNamespace(pts_site=np.zeros((4,3)))
    m.h.objects, m.h.id_map = {1: SimpleNamespace(name="part")}, {"part": 1}
    m.h._forget_free = lambda world: None
    candidate = dict(skill="set_gripper", gripper="open", profile="contact")
    rb.step_pre = lambda *args: ("obstacle_clearance", {})
    result = m._contact(candidate, *rb.eef_pose(), "part")
    assert not result[0] and not rb.steps and m.gripper_command == "close"
    assert m.h.checker.attached is load and m.h.held == 1
    assert m._f0_failed_gap == .071
    rb.step_pre = None
    assert m._contact(candidate, *rb.eef_pose(), "part", step_cap=1)[:2] == (True, "step_cap")
    event, = rb.step_ledger.receipts
    assert event.phase == "gripper" and event.command[-1] == 0.
    assert m.gripper_command == "open" and m.h.held is m.h.checker.attached is None
    assert not m.h.objects and not m.h.id_map
    assert m._f0_failed_gap is None


def test_pd_brake_subsamples_match_the_applied_wire_equilibrium(model):
    from reham.robots.droid.motion import Executor
    rm, cm, _ = model
    m = drive(model)
    ex = Executor(m.rb, rm)
    gate = ex._gate(cm)
    q = m.rb.q()[:7]
    v = np.linspace(-.024, .012, 7)
    cmd = gate.joints(q - .008 * v)
    path, velocity = ex._brake_trace(cm, q, v, cmd)
    end_q, end_v = cm.predict_joint_step(q, v, cmd.action[:7].astype(float), cmd.load)
    assert cm.dt / (len(path) - 1) <= .002
    np.testing.assert_allclose(path[0], q)
    np.testing.assert_allclose(velocity[0], v)
    np.testing.assert_allclose(path[-1], end_q, atol=1e-10)
    np.testing.assert_allclose(velocity[-1], end_v, atol=1e-10)


def test_pd_transport_preview_checks_intermediate_states_and_only_submits_once(model):
    from reham.robots.droid.motion import Executor
    rm, cm, _ = model
    rb = drive(model).rb
    ex = Executor(rb, rm)
    gate = ex._gate(cm)
    cmd = gate.joints(rb.q()[:7] + .005)
    path, velocity = ex._trajectory_preview(cm, cmd)
    assert path.shape == velocity.shape and len(path) >= 34
    assert rb.steps == 0
    assert gate.commit_one(cmd, "trajectory", q_pred=path[-1]).ok
    receipt, = rb.step_ledger.receipts
    np.testing.assert_allclose(path[-1], receipt.predicted)
    assert rb.steps == 1


def test_measured_opening_matches_absolute_robotiq_by_linkage_coordinate(model):
    rb = drive(model).rb
    rm = model[0]
    assert rb.measured_opening(rb.q()) == pytest.approx(rb.finger_opening())
    for theta in np.linspace(0., rm.theta_max, 35):
        slide = rm.f_eff_from_theta(theta)
        q = np.r_[np.zeros(7), slide, -slide]
        assert rb.measured_opening(q) == pytest.approx(rm.opening_from_theta(theta))
        assert rb.measured_opening(q, conservative=True) == pytest.approx(rm.opening_from_theta(theta))


def test_stationary_close_must_clear_arm_before_backoff(model):
    m = drive(model)
    rb = m.rb
    calls = []
    m._refresh = lambda: None
    def obstacle(checker, exclude, measured, initial, previous, at):
        calls.append(rb.steps)
        return {"body": "palm", "clearance_m": -.001}
    m._contact_obstacle = obstacle
    action = dict(skill="set_gripper", gripper="close", profile="contact")
    ok, reason, info = m._contact(action, *rb.eef_pose(), "part")
    assert not ok and reason == "obstacle_clearance" and info["body"] == "palm"
    # This CPU fixture intentionally does not integrate the gripper linkage.
    # Once the hand starts to retract, even one unchecked step is forbidden.
    assert rb.steps == len(rb.step_ledger.receipts) == 6
    assert calls and set(calls) == {6}
    assert m._f0_failed_gap == pytest.approx(rb.finger_opening())
    assert info["close_check"] == "unresolved"

@pytest.mark.parametrize("case", ["free", "pin", "stuck", "self", "arm", "unknown", "opposed",
                                  "lost", "nan", "short"])
def test_pd_contact_uses_drive_evidence_then_rechecks_each_relief_level(model, case):
    from reham.robots.droid.droid_model import DroidSelfCollisionCheck

    m = drive(model)
    rb, rm = m.rb, m.h.rm
    j, side = (5, -1) if case == "opposed" else (4, 1)
    rb.env.data.joint_pos[0, j] = rm.limits[j, int(side > 0)] - side * .0001
    initial = rb.q()
    rb.posture = initial[:7].copy()
    m.self_guard = DroidSelfCollisionCheck(rm)
    R, p = rb.eef_pose()
    integrate = rb.env.step

    dropout = {"lost": None, "nan": np.full(7, np.nan), "short": np.zeros(6)}
    def remove_drive_evidence():
        if rb.steps == 2:
            rb.last_q_applied = dropout[case]
    if case in dropout:
        rb.after_step = remove_drive_evidence

    def step(action):
        result = integrate(action)
        if case in dropout or case == "stuck" or (case != "free" and not rb.steps):
            # A hard stop resists the first inward actuator command, or all commands.
            rb.env.data.joint_pos[0, j] = initial[j]
            rb.env.data.joint_vel[0, j] = 0.
        return result

    def scene(Q, exclude, *, finger, exact, unknown):
        assert exact and not exclude
        result = {body: np.ones(len(Q)) for body in ("arm", "palm", "finger")}
        if case == "arm":
            result["arm"][1] = -.001
        if case == "unknown" and unknown:
            result["finger"][2] = -.001
        return result

    rb.env.step = step
    m._contact_checker = lambda: SimpleNamespace(attached=None, clearance=scene)
    if case == "self":
        native = m._pin_self_distance
        m._pin_self_distance = lambda q, full: .003 if q[j] < initial[j] - .002 else native(q, full)
    events = []
    m.h.log = lambda name, **kw: events.append((name, kw))
    action = dict(skill="move_relative", profile="contact", gripper="open")
    ok, reason, data = m._contact(action, R, p + [0., 0., .020], None, step_cap=4)
    assert rb.steps == len(rb.step_ledger.receipts)
    assert all(r.acknowledged and r.executed and r.predicted and r.measured for r in rb.step_ledger.receipts)
    biases = [v["bias_rad"] for key, v in events if key == "v9_f9_bias"]
    if case == "free":
        assert ok and rb.steps == 4 and not biases and "pin_escape" not in data
        assert initial[j] - rb.q()[j] > .0001
    elif case == "pin":
        assert ok and rb.steps == 4 and biases[0] == .030 and data["pin_escape"] == "freed"
        assert initial[j] - rb.q()[j] > .001
    elif case in dropout:
        assert not ok and reason == "joint_limit" and data["pin_escape"] == "refused"
        assert rb.steps == 2 and biases == [.030] and data["pin_refused_by"] == "drive_evidence"
        assert not [key for key, v in events if key == "v9_f9_escalate"]
    elif case == "stuck":
        assert not ok and reason == "joint_limit" and data["pin_escape"] == "not_freed"
        assert rb.steps == 4 and biases == [.030, .060, .090]
    else:
        assert not ok and reason == "joint_limit" and rb.steps == 1 and not biases
        if case == "opposed":
            assert data["pin_escape"] == "declined"
        else:
            assert data["pin_escape"] == "refused"
            assert data["pin_refused_by"] == {"arm": "arm", "self": "self_clearance",
                                              "unknown": "unknown_finger"}[case]

def test_contact_forecast_uses_same_float32_actuator_target_as_transport(model):
    from reham.geometry import rotvec_to_mat

    m = drive(model)
    rb = m.rb
    rb._tau_load_ema[:] = [.3, -.6, .2, .1, -.5, .3, .5]
    rb.grip_cmd = 1.
    m.gripper_command = "close"
    gate = m._contact_drive().gate
    R, p = rb.eef_pose()
    target = np.array([.001, -.0002, .0004, -.01, .02, .003])
    bias = np.array([0., 0., 0., 0., .008, 0., 0.])
    forecast = m._contact_predictor(rb.q(), rb.posture, bias)(target)
    cmd = gate.pose(rotvec_to_mat(target[3:]) @ R, p + target[:3], rb.posture, 1., bias)
    np.testing.assert_array_equal(forecast, gate._preview(cmd, None))
    assert not rb.steps and not rb.step_ledger.receipts


@pytest.mark.parametrize("case", ["initial", "inside", "past_soft", "past_hard", "other_joint", "below_floor", "braking", "lost"])
def test_native_pd_rollout_checks_each_pinned_departure_sample(model, case):
    from reham.robots.droid.droid_model import DroidSelfCollisionCheck
    from reham.robots.droid.motion import Executor
    from reham.robots.droid.levels import LADDER
    from reham.execution.guard import StepGuard
    from traceplan import synthetic as scene

    # Keep the initial model pose except for the deliberate J5 margin.
    rm, cm, _ = model
    start = rm.init_q7.copy()
    if case != "initial":
        start[4] = rm.limits[4, 1] - (-.0003 if case in ("past_soft", "past_hard") else .0001)
    rb = make_robot(rm, WallPlant(rm, start))
    # F9 can recover from a soft bound while the measured arm remains inside the physical limit.
    rb.hard_limits = rm.limits.copy()
    if case == "past_soft":
        rb.hard_limits[4, 1] += .001
    motion = make_motion(rm, cm, rb)
    motion.h.rb = rb
    motion.h.checker.pr = rm.points.radius
    motion.self_guard = DroidSelfCollisionCheck(rm)
    executor = Executor(rb, rm)
    gate = executor._gate(cm)
    gate.motion = motion
    rb.step_ledger.bind(gate)
    Q = np.tile(start, (5, 1))
    Q[:, 4] -= .0007 * np.arange(len(Q))
    R, p = rm.site_pose(rm.full_q(Q))
    timed = SimpleNamespace(q=Q, p=p, R=R, t=np.arange(len(Q)) * cm.dt, tube=np.full(len(Q), .01))
    request = SimpleNamespace(bodies=scene.default_hand(.08), start_q=start.copy())
    guard = StepGuard(motion.h, scene.box_scene(boxes=[], table_z=-.5), request, timed, LADDER, .05,
                      pin=motion.pin_calibration, self_check=motion.self_guard)
    if case == "lost":
        rb.last_q_applied = None
    preview = executor._trajectory_preview
    lengths = []
    def perturb(cm, command):
        path, velocity = preview(cm, command)
        lengths.append(len(path))
        if case == "other_joint":
            path[len(path)//2, 6] = rm.limits[6, 1] - .0005
        elif case == "below_floor":
            path[len(path)//2, 4] = rm.limits[4, 1] + .0007
        elif case == "braking":
            velocity[-1, 4] = .18
        return path, velocity
    executor._trajectory_preview = perturb
    result = executor.run_timed(timed, cm, guard=guard, settle=False)
    assert lengths and min(lengths) >= 34
    if case == "past_hard":
        assert result.status == "joint_limit" and not rb.steps and not rb.step_ledger.receipts
    elif case in ("initial", "inside", "past_soft"):
        assert result.status == "done"
        assert len(lengths) == guard.f9_n == rb.steps == len(rb.step_ledger.receipts) == 5
        assert all(row.post_status == "ok" for row in rb.step_ledger.receipts)
        if case != "initial":
            first, second = rb.step_ledger.receipts[:2]
            for field in ("predicted", "measured"):
                assert 0. < rm.limits[4, 1] - getattr(first, field)[4] < .001
                assert rm.limits[4, 1] - getattr(second, field)[4] > .001
    else:
        assert not rb.steps and not rb.step_ledger.receipts and guard.f9_n == 0
        assert result.info["group"] == "joint_limit"
        if case == "other_joint":
            assert result.info["joint"] == 7
        elif case == "braking":
            assert result.info["reason"] == "braking_distance"
        else:
            assert result.info["pin_reason"] == ("below_floor" if case == "below_floor" else "drive_evidence")
