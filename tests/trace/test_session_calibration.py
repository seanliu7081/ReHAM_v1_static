"""Exercise the actual session log with fixed camera frames and independent robot mutations."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.agent.calibration import _compact
from reham.agent.policy import DEFAULT_POLICY, fingerprint
from reham.agent.protocol import AgentProtocol, Calibration
from reham.agent.session import ReHAMSession
from reham.perception.frames import Frame, FrameSet
from test_kinematic_backend import make_droid, make_panda


def _drive(factory, model):
    if factory is make_panda:
        from reham.robots.panda.sim_iface import SimRobot
        rb = SimRobot.__new__(SimRobot)
        rb.ctrl = NS(kp=np.full(6, 150.), use_delta=False)
        rb.sensorless, rb._near, rb._far = False, .01, 5.
        rb.sync_camera, rb.size = True, 16
    else:
        from reham.robots.droid.droid_sim import DroidSimRobot
        rb = DroidSimRobot.__new__(DroidSimRobot)
        rb.robot = NS(joint_names=model.joint_names, data=NS(
            soft_joint_pos_limits=model.limits.copy()[None], joint_vel_limits=np.full((1, 9), 2.)))
        rb._arm_jidx, rb._finger_jidx = list(range(7)), 7
        rb.sensorless, rb.downsample_2x = True, True
        rb._mask_local, rb._external_poses = [np.zeros((1, 3))], {"outside": np.eye(4)}
    rb.model = model
    return rb


@pytest.mark.parametrize("factory", [make_panda, make_droid])
def test_session_hashes_live_calibration_and_keeps_policy_and_input_independent(factory):
    model, controller, arm = factory()
    rb = _drive(factory, model)
    events = []
    h = NS(rb=rb, rm=model, cm=controller(model), gripper_geom=model.gripper_geometry(arm),
           log=lambda event, **fields: events.append((event, fields)), astra=NS(), max_wall_s=None)
    names = ("a", "b")
    calibration = Calibration(np.eye(3), {}, {s: s for s in names}, rb.dt_s)
    frames = FrameSet(names, [
        Frame(s, np.zeros((16, 16, 3), np.uint8), np.ones((16, 16)), np.eye(3), np.eye(4),
              np.zeros((16, 16), bool), 0, model.full_q(arm)[0], dt_s=rb.dt_s) for s in names])
    session = ReHAMSession.__new__(ReHAMSession)
    session.h, session.protocol, session.policy = h, AgentProtocol(h, calibration), DEFAULT_POLICY
    session.budget, session.world = NS(snapshot=dict), NS(dt_s=rb.dt_s)
    session.motion = type("TestDrive", (), {})()
    contact = model._collision_points(.008, .008, .004)
    session.motion._contact_model = NS(points=contact)
    public = session.protocol.metadata(frames)

    def logged():
        session._manifest(frames)
        event, row = events[-1]
        assert event == "session"
        assert session.protocol.metadata(frames) == public
        # Decode the same JSON representation the offline validator receives.
        geometry = json.loads(json.dumps(row["geometry"], allow_nan=False))
        assert len(json.dumps(geometry)) < 4096
        assert fingerprint(geometry) == h.policy_manifest["calibration_sha256"]
        assert row["policy_sha256"] == DEFAULT_POLICY.manifest()["policy_sha256"]
        return h.policy_manifest.copy(), geometry

    base, geometry = logged()
    assert set(geometry["components_sha256"]) == {
        "joint_limits", "model", "drive", "gripper", "controller", "collision", "contact_collision"}
    assert geometry["dt_s"] == rb.dt_s
    # Live observations and payload state must not be hashed as robot calibration.
    rb.last_goal = np.ones(7)
    frames["a"].depth.fill(.3)
    h.held = object()
    assert logged() == (base, geometry)

    def changed(section):
        now, values = logged()
        assert now["calibration_sha256"] != base["calibration_sha256"]
        assert {k: v for k, v in now.items() if k != "calibration_sha256"} == {
            k: v for k, v in base.items() if k != "calibration_sha256"}
        assert [key for key, digest in values["components_sha256"].items()
                if geometry["components_sha256"][key] != digest] == ([section] if section else [])

    changes = [
        ("joint_limits", model.limits, (4, 1), -.01),
        ("collision", model.points.radius, 0, .001),
        ("collision", next(a for a in model.points.local if len(a)), (0, 1), .001),
        ("contact_collision", contact.radius, 0, .001),
        ("gripper", h.gripper_geom, "tip_z", .001),
        ("model", model.root_p, 0, .001),
        ("model", model._chain.axes, (1, 2), .01),
        ("controller", h.cm.lo, 0, .01),
    ]
    if factory is make_panda:
        axis = next(v[1] for v in model.joint_of_body if v is not None)
        changes += [("model", axis, 0, .01),
                    ("model", model.m.body_mass, model.bodies[2], .02),
                    ("model", model.m.actuator_gainprm, (0, 0), .01),
                    ("drive", rb.ctrl.kp, 2, 1.)]
    else:
        changes += [("model", model.joint_axis, (1, 2), .01),
                    ("model", model.mimic_mult, 0, .01),
                    ("model", model.pad_gaps, 10, .0001),
                    ("model", model._eff_inertia, 0, .01),
                    ("drive", rb.robot.data.joint_vel_limits, (0, 2), .02)]
    for section, field, index, delta in changes:
        old = field[index]
        field[index] = old + delta
        changed(section)
        field[index] = old
    rb.dt_s += .001
    changed(None)
    rb.dt_s = calibration.dt_s
    assert logged() == (base, geometry)


def test_calibration_arrays_preserve_shape_and_dtype_but_ignore_layout():
    rows = np.arange(6, dtype=np.float64).reshape(2, 3)
    assert _compact(rows) == _compact(np.asfortranarray(rows)) == _compact(rows.astype(">f8"))
    assert _compact(rows) != _compact(rows.reshape(3, 2))
    assert _compact(rows) != _compact(rows.astype(np.float32))
    with pytest.raises(TypeError):
        _compact(np.array([object()]))


def test_native_physics_ignores_unrelated_body_joint_and_actuator_indices():
    mj = pytest.importorskip("mujoco")
    pytest.importorskip("robosuite")
    from robosuite.models.grippers import PandaGripper
    from robosuite.models.robots import Panda
    from reham.robots.panda.robot_model import RobotModel

    robot = Panda(idn=0)
    robot.add_gripper(PandaGripper(idn=0))
    xml = robot.get_xml().replace("<actuator>", '<compiler angle="radian"/><actuator>', 1)
    block = ('<body name="fixture" pos="2 3 1"><joint name="slide" type="slide"/>'
             '<geom type="box" size=".1 .2 .3"/></body>')
    extra = xml.replace("<worldbody>", "<worldbody>" + block, 1)
    extra = extra.replace("<actuator>", '<actuator><motor joint="slide" gear="35"/>', 1)
    results = []
    for text in (xml, extra):
        model = mj.MjModel.from_xml_string(text)
        state = mj.MjData(model)
        mj.mj_forward(model, state)
        rm = RobotModel(model, state)
        results.append((model.nbody, model.nu, fingerprint(_compact(rm.calibration_values()))))
    assert results[1][:2] == (results[0][0] + 1, results[0][1] + 1)
    assert results[1][2] == results[0][2]
