"""P0 execution and handoff regressions on deterministic CPU plants."""
from collections import deque
from io import StringIO
from types import SimpleNamespace

from reham.execution.engine import execute_segment

import numpy as np
import pytest

from reham.robots.panda.body import ControllerModel
from reham.robots.panda.motion import Executor
from reham.robots.panda.sim_iface import SimRobot
from reham.robots.panda.harness import Harness
from reham.robots.panda.servo import PandaServo
from .servo import _turbo_servo


def _audited_servo(parts=()):
    """Use the real SimRobot.step boundary with an independently recorded OSC actuator."""
    m = _turbo_servo(parts)
    plant = m.rb
    rb = m.h.rb = m.rb = SimRobot.__new__(SimRobot)
    rb.eef_pose, rb.q, rb.wrench = plant.eef_pose, plant.q, plant.wrench
    rb.measured_opening = plant.measured_opening
    rb.finger_opening = lambda: .014 if rb.grip_cmd > 0 else .08
    rb.joint_vel = lambda: np.zeros(9)
    rb.steps = 0
    rb.posture, rb.last_goal, rb.grip_cmd = np.zeros(7), rb.eef_pose(), -1.
    rb.ctrl = SimpleNamespace(update_initial_joints=lambda q: None)
    rb.on_step = None
    commands = []
    def apply(action):
        commands.append((action.copy(), rb.posture.copy()))
        plant.position[:] = action[:3]
        plant.steps += 1
        return {}, 0., False, {}
    rb.env = SimpleNamespace(step=apply)
    rb.model = m.h.rm
    m.h.checker = m._contact_checker()
    m.h.motion = m
    return m, commands


def test_full_grasp_lift_place_queue_step_audit(monkeypatch):
    from reham.robots.panda.motion import Executor
    from reham.agent.actions import compile_dsl
    from .rig_session import run_rig

    m, commands = _audited_servo()
    rb, h = m.rb, m.h
    h.ledger, h.timing, h.max_wall_s = [], {}, 300
    h.astra = SimpleNamespace(calls=[])
    h.elapsed = lambda: rb.steps * .05
    h.capture = lambda cam: SimpleNamespace(step=rb.steps)
    h.log = m.observe = m.set_obstacles = lambda *a, **kw: None
    h.turbo_parts = {"dsl"}
    m.grasp_name = m.close_pose = None
    ops = ["T 0,0,.04", "C 0,0,.02", "close", "C d 0,0,.04", "C d 0,0,-.03", "open"]
    replies = iter(compile_dsl(dict(s=status, why="test", ops=ops_, boxes=None, meas=[]),
                               views={}, frame_id=rb.steps)
                   for status, ops_ in [("exec", ops), ("done", []), ("done", [])])
    # Deterministic certified path in place of stochastic search; use the public timed executor.
    def transit(goals, name, **kw):
        i, R, p = goals[0]
        q = rb.q()[:7]
        timed = SimpleNamespace(t=np.array([0.,.05]), p=np.stack([rb.eef_pose()[1],p]),
                                R=np.stack([R,R]), q=np.stack([q,q]), tube=np.full(2,.08))
        cm = SimpleNamespace(command=lambda *a: np.zeros(6), coupling=lambda q: (None,None),
                             posture=lambda q,v,a:q, dt=.05)
        result = Executor(rb, h.rm).run_timed(timed, cm)
        return result.status == "done", result.status, {"candidate":i}
    m._transit = transit
    # The gate is initialized by the production motion constructor in a live episode.
    from reham.robots.panda.step_gate import gate_for, terminal_settle
    gate_for(rb).motion = m
    status = run_rig(h, m, replies)
    assert status == "finished" and len(h.ledger) == 6
    assert all(entry["status"] == "succeeded" for entry in h.ledger)
    h._events = StringIO()
    h.close_execution = lambda: Harness.close_execution(h)
    observed, postchecked = [], []
    rb.after_step = lambda: observed.append((rb.steps, h._events.closed))
    rb.step_post = lambda phase, cmd: postchecked.append((rb.steps, h._events.closed))
    assert terminal_settle(h, status) == ("finished", 10)
    assert [i for i, closed in observed if not closed] == list(range(rb.steps-9,rb.steps+1))
    assert postchecked == observed and h._events.closed
    receipts = rb.step_audit
    assert len(receipts) == rb.steps == len(commands)
    for step, ((action, posture), row) in enumerate(zip(commands, receipts), 1):
        assert row["step_id"] == step and row["pre_status"] == row["post_status"] == "ok"
        assert row["phase"] == row["policy_name"]
        np.testing.assert_allclose(row["cmd_p"], action[:3])
        from reham.geometry import mat_to_rotvec
        np.testing.assert_allclose(mat_to_rotvec(np.array(row["cmd_R"])), action[3:6])
        np.testing.assert_allclose(row["cmd_posture"], posture)
        assert row["cmd_grip"] == action[6]
    for entry, phase in zip(h.ledger, ["trajectory","contact","gripper","contact","contact","gripper"]):
        segment = [r for r in receipts if r["segment_id"] == entry["segment_id"] and r["phase"] == phase]
        assert segment and all(r["queue"] == 1 and r["candidate_index"] == 0 for r in segment)
    assert [r["phase"] for r in receipts[-10:]] == ["terminal_settle"] * 10
    rb.step(*rb.last_goal)
    assert rb.step_audit[-1]["step_id"] == rb.steps and rb.step_audit[-1]["policy_name"] is None


def test_hold_predicts_actual_last_goal_motion():
    m, commands = _audited_servo()
    rb = m.rb
    R, p = rb.eef_pose()
    rb.last_goal = R, p + [0., 0., .008]
    rb.posture[3] = .2
    seen = []
    def block(phase, cmd, predicted):
        seen.append((phase,cmd,predicted.copy()))
        if predicted[0] > rb.q()[0] + .005:
            return "moving_into_wall", {"joint":0}
    rb.step_pre = block
    from reham.robots.panda.step_gate import gate_for
    gate_for(rb).motion = m
    assert gate_for(rb).hold_one("safe_wait").reason == "moving_into_wall"
    assert rb.steps == len(commands) == 0 and len(seen) == 1
    phase, cmd, predicted = seen[0]
    assert phase == "safe_wait" and predicted[0] == pytest.approx(rb.q()[0] + .008)
    np.testing.assert_array_equal(cmd.posture, rb.posture)
    np.testing.assert_array_equal(cmd.p, rb.last_goal[1])


@pytest.mark.parametrize("parts", [()], ids=["native"])
def test_zero_step_open_rejection_preserves_payload(parts):
    m, commands = _audited_servo(parts)
    rb, h = m.rb, m.h
    h.held = 42
    attachment = h.checker.attached = SimpleNamespace(pts_site=np.array([[.01,0.,0.]]))
    m.gripper_command, m.grasp_name, m.close_pose = "close", "load", rb.eef_pose()
    rb.grip_cmd = 1.
    def detach():
        h.held = h.checker.attached = m.gap_floor = None
    m._detach = detach
    seen = []
    def admission(phase, cmd, predicted):
        seen.append((phase,h.held,h.checker.attached,cmd.grip))
        if phase == "gripper":
            return "blocked_open", {}
        return "payload_collision", {"surface":"load"}
    rb.step_pre = admission
    candidates = [dict(skill="set_gripper", gripper="open", xyz_m=None),
                  dict(skill="move_relative", gripper="keep", xyz_m=[0.,0.,.02])]
    for c in candidates:
        c.update(profile="contact", quaternion_wxyz=None)
    result = execute_segment(m, dict(id="alternatives", object="load", candidates=candidates))
    assert result["reason"] == "payload_collision" and result["actions"] == len(commands) == 0
    assert seen == [("gripper",42,attachment,-1.), ("contact",42,attachment,1.)]
    assert h.held == 42 and h.checker.attached is attachment


def test_tenth_terminal_tick_post_failure_excludes_stable_success():
    m, commands = _audited_servo()
    h, rb = m.h, m.rb
    h._events, h.timing = StringIO(), {}
    h.log = lambda event, **kw: h._events.write(event + "\n")
    h.astra = SimpleNamespace(stats=lambda: {})
    h._run = lambda: "finished"
    h.close_execution = lambda: Harness.close_execution(h)
    status = Harness.run(h)
    assert not h._events.closed, "the real event stream must stay open until terminal postchecks complete"
    from reham.robots.panda.step_gate import gate_for, terminal_settle
    gate_for(rb).motion = m
    post = []
    def check(phase, cmd):
        post.append((phase, rb.steps))
        h.log("measured")
        if rb.steps == 10:
            return "obstacle_clearance", {"body":"payload"}
    rb.step_post = check
    status, passed = terminal_settle(h, status)
    assert status == "obstacle_clearance" and passed == 9
    assert rb.steps == len(commands) == len(post) == 10
    assert rb.step_audit[-1]["post_status"] == status and h._events.closed


class _CartesianArm:
    """Locally Cartesian six-axis wrist and one redundant joint, with known limits."""
    limits = np.tile([-1., 1.], (9, 1))

    def jacobian(self, qs):
        return np.broadcast_to(np.eye(6, 7), (len(qs), 6, 7))

    def mass_matrix(self, q):
        return np.eye(7)

    def full_q(self, qs, finger=.04):
        return np.c_[qs[:, :7], np.full(len(qs), finger), np.full(len(qs), -finger)]

    def site_pose(self, qs):
        from scipy.spatial.transform import Rotation
        return Rotation.from_rotvec(qs[:, 3:6]).as_matrix(), qs[:, :3].copy()

    def solve_ik(self, R, p, q, **kw):
        return np.array([np.r_[p, q[3:7]]])


class _ServoStand(SimRobot):
    """Control steps traverse the actual SimRobot.step boundary. Record the 2 ms plant trace."""
    def __init__(self, gap=.5, inward=0., jammed=True):
        self.model = _CartesianArm()
        self.cm = ControllerModel(self.model)
        self.state = np.r_[1. - gap, np.zeros(6), .04, -.04]
        self.speed = np.r_[inward, np.zeros(6)]
        self.jammed = jammed
        self.substeps = []
        self.steps, self.on_step = 0, None
        self.grip_cmd, self.sensorless = -1., True
        self.posture = self.q()[:7]
        self.ctrl = SimpleNamespace(update_initial_joints=lambda q: None)
        self.last_goal = self.eef_pose()
        self.env = SimpleNamespace(step=self._advance)

    def eef_pose(self):
        r, p = self.model.site_pose(self.state[None])
        return r[0], p[0]

    def q(self):
        return self.state.copy()

    def joint_vel(self):
        return self.speed.copy()

    def finger_opening(self):
        return .08

    def _advance(self, action):
        for _ in range(25):
            if not self.jammed:
                # A speed-limited actuator has a measured maximum 4 rad/s² braking authority.
                acc = np.clip(self.cm.kp * (action[0] - self.state[0])
                              - self.cm.kd * self.speed[0], -4., 4.)
                self.state[0] += .002 * self.speed[0] + .5 * acc * .002**2
                self.speed[0] += .002 * acc
            self.substeps.append((self.steps + 1, 1. - self.state[0], self.speed[0], .1 + self.state[1]))
        return {}, 0., False, {}


def _single_terminal_pose(rb, distance=.03):
    R, p = rb.eef_pose()
    return SimpleNamespace(t=np.array([0.]), R=R[None], p=(p + [0., distance, 0.])[None],
                           q=rb.q()[None, :7], tube=np.array([.08]))


def test_settle_aborts_on_first_guard_violation():
    rb = _ServoStand()
    ex = Executor(rb, rb.model)
    checked = []

    def check(q):
        checked.append(rb.steps)
        if rb.steps == 1:
            return {"group": "finger", "clearance": -.002}

    result = ex.run_timed(_single_terminal_pose(rb), cm=rb.cm, guard=SimpleNamespace(check=check), max_extra=4)
    assert result.status == "guard_stop"
    assert result.info["group"] == "finger" and 1 in checked
    assert rb.steps == 1 and result.steps == 1
    assert rb.step_audit[0]["phase"] == "settle"


def test_settle_returns_timeout_from_public_queue(monkeypatch):
    from reham.robots.panda import tracemotion

    rb = _ServoStand()
    ex = Executor(rb, rb.model)
    timed = _single_terminal_pose(rb)
    h = SimpleNamespace(rb=rb, rm=rb.model, cm=rb.cm, ex=ex, held=None, last_move=None,
                        log=lambda *a, **kw: None, _rec=lambda *a: None, _tick=lambda *a: None,
                        carve_robot=lambda *a: None, detector=SimpleNamespace(guard=lambda *a, **kw: None, last={}))
    tm = h.tm = tracemotion.TraceMotion(h)
    snap = SimpleNamespace(version=1)
    tm._snapshot = lambda tag: snap
    monkeypatch.setattr("reham.execution.trace.StepGuard", lambda *a, **kw: None)
    def certified(ends, tag, **kw):
        tm.last_end = ends[0]
        request = SimpleNamespace(request_id="jammed", meta={"tag": tag}, ends=ends)
        response = SimpleNamespace(timed=timed, stats={}, end_index=0, standoff=0., valid_while={"scene_version": 1})
        return tm.execute(request, response, snap, rb.grip_cmd, .04)
    tm.move = certified
    m = h.motion = PandaServo.__new__(PandaServo)
    m.h, m.rb, m._obstacle_stop = h, rb, None
    m.gripper_command, m.gaps = "open", deque()
    m._refresh, m._attach = lambda: None, lambda name: True
    segment = dict(id="lift", object=None, checkpoint="none", candidates=[
        dict(skill="move_to_pose", profile="transit", xyz_m=timed.p[0].tolist(), quaternion_wxyz=None, gripper="keep")])
    result = execute_segment(m, segment)
    assert not result["ok"] and result["reason"] == "settle_timeout"
    assert result["actions"] == rb.steps == 40
    assert result["detail"]["final_err"] == pytest.approx(.03)
    assert result["detail"]["settled"] is False
