"""Cross-check the physical joint pack against the two native robot models."""
from copy import copy
from types import SimpleNamespace as NS

import numpy as np
import pytest


def make_panda():
    mj = pytest.importorskip("mujoco")
    pytest.importorskip("robosuite")
    from robosuite.models.grippers import PandaGripper
    from robosuite.models.robots import Panda
    from reham.robots.panda.robot_model import RobotModel
    from reham.robots.panda.body import ControllerModel

    arm = Panda(idn=0)
    arm.add_gripper(PandaGripper(idn=0))
    extra = '<compiler angle="radian"/>'
    xml = arm.get_xml().replace("<actuator>", extra + "<actuator>", 1)
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    robot = RobotModel(model, data)
    return robot, ControllerModel, np.array([0., -.3, 0., -2., 0., 1.7, .8])


def make_droid():
    from reham.robots.droid.droid_model import DroidRobotModel, DroidControllerModel
    model = DroidRobotModel()
    # A calibrated base may be different from the asset's initial transform.
    model.root_p = model.root_p + np.array([.2, .03, .04])
    return model, DroidControllerModel, model.init_q7


@pytest.mark.parametrize("factory", [make_panda, make_droid])
def test_native_kinematics_collision_samples_and_controller_predictions(factory):
    rm, controller, start = factory()
    rng = np.random.default_rng(701)
    # A native state of width 13 is independent encoder data. Do not
    # recompute its last six entries from a single pad-opening measurement.
    arms = start + rng.uniform(-.05, .05, (12, 7))
    states = [arms, rm.full_q(arms, np.linspace(0., .04, len(arms)))]
    if hasattr(rm, "_expand_q13"):
        full = rm._expand_q13(states[-1])
        full[:, -1] += .06
        states.append(full)
    else:
        states[-1][:, 8] *= .7
    assert "fk" not in vars(rm) and "jacobian" not in vars(rm)
    for state in states:
        R, P = rm.fk(state, reference=True)
        ra, pa = rm.fk(state)
        np.testing.assert_allclose(ra, R, atol=2.e-13, rtol=0)
        np.testing.assert_allclose(pa, P, atol=2.e-13, rtol=0)
        np.testing.assert_allclose(rm.jacobian(state), rm.jacobian(state, reference=True),
                                   atol=2.e-13, rtol=0)
        world = np.concatenate([P[:,i,None] + np.einsum("nij,kj->nki", R[:,i], pts)
                                for i, pts in enumerate(rm.points.local) if len(pts)], axis=1)
        for groups in (None, (0,), (1,2), (2,)):
            expected = world if groups is None else world[:, np.isin(rm.points.group, groups)]
            np.testing.assert_allclose(rm.points_world(state, groups), expected, atol=2.e-13, rtol=0)
    arm_path = start + np.linspace(0., .03, 25)[:,None]
    target_R, target_p = rm.site_pose(arm_path)
    cm = controller(rm)
    source = copy(rm)
    source._chain = copy(rm._chain)
    source._chain.compiled = False
    reference = controller(source)
    assert reference._fused_rollout is None
    expected = reference.rollout(start, target_R, target_p, arm_path)
    observed = cm.rollout(start, target_R, target_p, arm_path)
    if rm._chain.compiled:
        keys = np.unique(np.r_[np.arange(0, len(arm_path), cm.cfg["stride"]), len(arm_path)-1])
        assert cm._fused_rollout(start, target_R, target_p, arm_path, keys, cm.lo, cm.hi) is not None
    for fast, native in zip(observed, expected):
        np.testing.assert_allclose(fast, native, atol=1.e-10, rtol=0)


def test_continuous_linkage_sweep_includes_the_interior_tip_extremum():
    from reham.execution.finger import finger_volumes, native_slide_bounds
    from reham.robots.droid.droid_sim import DroidSimRobot

    model, _, arm = make_droid()
    drive = DroidSimRobot.__new__(DroidSimRobot)
    drive.robot = NS(data=NS())
    drive.finger_joint_rad = lambda: .1
    drive.model = model
    low, high = native_slide_bounds(drive, 1., 1/15)
    assert low[0] == pytest.approx(model.closed_finger)
    assert high[0] == pytest.approx(.04)
    # A calibrated hard speed limit narrows the next-tick window only.
    drive.robot.data.joint_vel_limits = np.array([[.4]])
    drive._finger_jidx = 0
    lo1, hi1 = native_slide_bounds(drive, -1., 1/15)
    assert low[0] < lo1[0] <= model.f_eff_from_theta(.1) <= hi1[0] < high[0]
    q = model.full_q(arm)[0]
    qf, _ = model.finger_bins(low,high,.002)
    _, cloud, radii, _ = next(finger_volumes(model,q,arm,low,high))
    cloud = cloud.reshape(len(qf), -1, 3)
    radius = model.points.radius[model.points.group==2]
    margin = radii.reshape(len(qf), -1)-radius
    assert np.all(margin >= 0.) and margin.max() <= .001 + 1.e-9
    peak = model.pad_thetas[np.argmax(model.tip_max_x)]
    assert 0 < peak < model.theta_max
    theta = np.r_[np.linspace(0., model.theta_max, 39), peak]
    states = np.column_stack([np.tile(arm, (len(theta),1)), theta[:,None]*model.mimic_mult[None]])
    actual = model.points_world(states, groups=(2,))
    index = np.argmin(np.abs(qf[None,:,0] - theta[:,None]), axis=1)
    assert np.all(np.linalg.norm(actual - cloud[index], axis=-1) <= margin[index] + 1.e-12)


@pytest.mark.parametrize("factory", [make_panda, make_droid])
def test_common_preparation_compiles_the_actual_controller_without_an_episode(factory):
    from reham.execution.trace import warm_kernels
    from reham.execution.trace_ik import ArmIK

    rm, controller, start = factory()
    assert type(rm).solve_ik is ArmIK.solve_ik
    calibrated = rm.root_p.copy()
    stats = warm_kernels("cpu", controller=controller(rm))
    assert stats["kinematics_ms"] > 0 and not stats["gpu_near"]
    np.testing.assert_array_equal(rm.root_p, calibrated)
    R, p = rm.site_pose(rm.full_q(start))
    np.testing.assert_allclose(rm.solve_ik(R[0],p[0],start)[0], start, atol=1.e-10, rtol=0.)


@pytest.mark.parametrize("factory", [make_panda, make_droid])
def test_native_arm_certificate_shares_approach_floor_self_term_and_finite_support(factory):
    from reham.execution import trace_arm, trace_body
    from reham.execution.levels import ZONE
    from reham.robots.panda import tracemotion as cartesian
    from reham.robots.droid import tracemotion as joint

    for attr in ("make_arm_check", "make_ik_check"):
        assert getattr(cartesian, attr) is getattr(joint, attr) is getattr(trace_arm, attr)
    for attr in ("hand_spheres", "payload_spheres"):
        assert getattr(cartesian, attr) is getattr(joint, attr) is getattr(trace_body, attr)
    rm, controller, arm = factory()
    scene = NS(lo=np.full(3,-2.), hi=np.full(3,2.), table_z=4., table_xy=(3.,4.,3.,4.))
    h = NS(scene=scene, rm=rm, held=None, rb=NS(q=lambda:rm.full_q(arm)[0]), cm=controller(rm))
    if factory is make_panda:
        from reham.robots.panda.arm_stroke import ArmStrokeCheck
        from reham.robots.panda.levels import LADDER
        guard = ArmStrokeCheck(h)
    else:
        from reham.robots.droid.droid_model import DroidSelfCollisionCheck
        from reham.robots.droid.levels import LADDER
        guard = DroidSelfCollisionCheck(rm)
    h.motion = NS(self_guard=guard)
    radius = rm.points.radius[rm.points.group == 0]
    clearance = np.array([.006,.009,.011])
    h.checker = NS(pr=rm.points.radius, attached=None,
                   point_clearance=lambda points,*a,**kw:clearance[:,None]+radius[None])
    checker = trace_arm.make_arm_check(h,LADDER,ZONE)
    Q = np.tile(arm,(3,1))
    R, p = rm.site_pose(Q)
    times = np.linspace(0.,1.,3)
    result = checker(R,p,times,Q)
    assert result.ok and result.detail["f8_end_floor"]["samples"] == 2
    assert checker.f7_stats["last"]["ok"] and checker.f8_stats["relieved"] == 1
    assert trace_arm.make_ik_check(h)(R[0],p[0])[0]
    assert len(trace_body.hand_spheres(rm,.04).radii)
    # The endpoint still needs 10 mm. Extending the table under the arm
    # independently fails the plane check at unchanged world XYZ.
    clearance[-1] = .00999
    assert not checker(R,p,times,Q).ok
    clearance[-1] = .011
    scene.table_xy = (-2.,2.,-2.,2.)
    assert not checker(R,p,times,Q).ok


def test_cartesian_self_distances_follow_native_convex_geometry_and_pair_selection():
    rm, _, q = make_panda()
    import mujoco
    from reham.robots.panda.arm_stroke import ArmStrokeCheck

    h = NS(rm=rm, held=None)
    guard = ArmStrokeCheck(h)
    folded = [-.839345687, -1.24671139, 2.55426807, -2.92524748, 1.16870926, .82839027, 1.94636926]
    full = rm.full_q(np.array([q,q+.01,folded]))
    d, pair = guard.distance_many_fk(*rm.fk(full), cap=.06)
    assert d[0] > .0055 and d[-1] < -.0005
    data = mujoco.MjData(rm.m)
    for i, qf in enumerate(full):
        data.qpos[rm.qpos_adr] = qf
        mujoco.mj_fwdPosition(rm.m,data)
        reference = [mujoco.mj_geomDistance(rm.m,data,a,b,.06,None) for a,b in zip(guard.ga,guard.gb)]
        assert d[i] == pytest.approx(min(reference), abs=1.e-8)
        assert pair[i] == np.argmin(reference) and guard.pair_name(pair[i])

@pytest.mark.parametrize("factory", [make_panda, make_droid])
def test_native_sweep_indexes_the_measured_jaws(factory):
    from reham.execution.finger import check_sweep

    base, _, arm = factory()
    dense = copy(base)
    dense.points = base._collision_points(.008, .008, .004)
    q = base.full_q(arm[None], .036)[0]
    measured = dense.points_world(q, groups=(2,))[0]
    rb = NS(finger_bounds=lambda grip, dt: np.stack((q[7:9], q[7:9])))
    observed = []

    def record(volume, dt):
        observed.append(volume[1].copy())

    assert check_sweep(dense, rb, q, q, -1., .05, record) is None
    assert len(observed) == 2
    for points in observed:
        np.testing.assert_allclose(points, measured, atol=1.e-9, rtol=0.)


@pytest.mark.parametrize("factory", [make_panda, make_droid])
def test_contact_sweep_uses_native_encoder_poses_only(factory):
    rm, _, arm = factory()
    if factory is make_panda:
        from reham.robots.panda.tracemotion import TraceMotion
        body = rm.body_names.index("gripper0_finger_joint1_tip")
        pad = rm.m.body_geomadr[rm.bodies[body]]
        point = rm.m.geom_pos[pad]
    else:
        from reham.robots.droid.tracemotion import TraceMotion
        body = rm.body_names.index("left_inner_finger")
        point = rm.body_meshes[body][0][0].mean(axis=0)
    sweep = TraceMotion.robot_geometry().measured_sweep(rm)
    q = rm.full_q(np.stack([arm, arm + .5]))
    R, p = rm.fk(q)
    points = p[:, body] + np.einsum("nij,j->ni", R[:, body], point)
    queries = np.vstack([points, points[0] + 1])
    np.testing.assert_array_equal(sweep.excludes(queries, (R[:1], p[:1])), [True, False, False])
    np.testing.assert_array_equal(sweep.excludes(queries, (R, p)), [True, True, False])

    from reham.execution.motion import Checker
    from reham.execution.observation import SceneHistory
    from reham.world.scene import SceneMap

    h = SceneHistory()
    h.held, h.objects, h.rm = None, {}, rm
    h.rb = NS(q=lambda: q[0], steps=1)
    _, hand = rm.site_pose(q[:1])
    h.scene = SceneMap(hand[0] - .20, hand[0] + .20, res=.005)
    h.checker = Checker(rm, h.scene, h.objects)
    tm = TraceMotion(h, device="cpu")
    planned = np.tile(q[0], (3, 1))
    planned[:, 0] += [-.02, .01, .03]
    measured = np.stack([planned[0], q[0]])
    stop = dict(stop_q=q[0].tolist(), first_step=1, last_step=1, step=1)
    info, patch = tm._contact_front(NS(q=planned[:, :7]), stop, .04, measured)
    assert info["contact_localization"] == "blind_moving_surface_estimate"
    assert info["contact_body"] in rm.body_names
    assert 0 < len(patch) <= 49 and len(patch) == info["tactile_patch_points"]
    assert not tm._robot_sweep.excludes(patch, rm.fk(measured)).any()
