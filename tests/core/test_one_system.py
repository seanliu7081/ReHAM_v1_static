"""An analytic RGB-D rig. All decisions, including CPU TRACE, use the production core."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.agent.client import FrozenReplies
from reham.agent.protocol import Calibration
from reham.agent.session import create_session
from reham.execution.servo import ServoStep, run_servo
from reham.execution.steps import StepCommitGate, StepLedger, issue_step
from reham.execution.trace import TraceSession, TraceGeometry
from reham.execution.transit import TransitPolicy
from reham.perception.frames import Frame
from traceplan import synthetic as scene


class JointPort(StepCommitGate):
    def _wire(self, command):
        return command.q

    def _predict(self, command):
        return command.q

    def _send(self, command, phase):
        def advance():
            self.robot.position[:7] = command.q

        issue_step(self.robot, command.q, advance, phase)

    def command(self, q, phase, **guards):
        return self.commit_one(NS(q=q, grip=-1.), phase, **guards)

    def hold_one(self, phase, **guards):
        return self.command(self.robot.q()[:7], phase, **guards)


class AnalyticRig:
    """Three prismatic axes, a fixed wrist and a calibrated 80 mm gap."""
    grip_cmd = -1.
    max_steps = 240
    size = 96

    def __init__(self, hz):
        self.dt_s = 1 / hz
        self.steps = 0
        self.position = np.r_[.35, -.045, .32, np.zeros(4), .04, -.04]
        self.model = NS(limits=np.tile([-3., 3.], (9, 1)),
                        site_pose=lambda q: (np.tile(scene.R_DOWN, (len(q), 1, 1)), q[:, :3]),
                        solve_ik=lambda R, p, q, **kw: np.r_[p, np.zeros(4)][None])
        self.step_ledger, self.step_gate = StepLedger(), JointPort(self)
        self.posture = self.q()[:7]

    def q(self):
        return self.position.copy()

    def eef_pose(self):
        return scene.R_DOWN, self.q()[:3]

    @staticmethod
    def joint_vel():
        return np.zeros(9)

    @staticmethod
    def finger_opening():
        return .08

    def capture(self, name):
        # The registered cameras see the same material and have zero stereo baseline.
        rgb = np.full((96, 96, 3), 30, np.uint8)
        depth = np.ones(rgb.shape[:2])
        mask = np.zeros_like(depth, bool)
        mask[:8, :8] = True
        rgb[36:63, 39:57] = [175, 45, 20]
        depth[36:63, 39:57] = .8
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = scene.R_DOWN, [.35, 0., 1.]
        K = np.array([[200., 0., 48.], [0., 200., 48.], [0., 0., 1.]])
        return Frame(name, rgb, depth, K, T, mask, self.steps, self.q(), dt_s=self.dt_s)


class AnalyticTrace(TraceSession):
    def robot_geometry(self):
        hand = scene.default_hand()
        return TraceGeometry(scene.MARGINS, scene.LIMITS, scene.LIMITS, lambda *args: hand, None,
                             lambda *args: scene.trivial_arm_check,
                             lambda *args: lambda R, p, q=None: (True, np.r_[p, np.zeros(4)]),
                             lambda *args: scene.safety_terms(hand, None, 0.), RuntimeError)

    def _snapshot(self, tag):
        return self.h.snapshot

    def _execute_timed(self, req, resp, snap, grip, finger):
        # Perfect state feedback at the hardware boundary. The sweep, timing,
        # validity and selected original index have all been computed by TRACE.
        h = self.h
        for i, q in enumerate(resp.timed.q[1:]):
            assert h.rb.step_gate.command(q, "trajectory").ok
        return NS(status="done")


class RigMotion(TransitPolicy):
    trace_ladder = scene.MARGINS
    transit_failure = RuntimeError
    gripper_command = "open"
    _obstacle_stop = None

    def __init__(self, h, bridge):
        self.h, self.rb, self.bridge = h, h.rb, bridge
        pads = scene.default_hand().select("finger")
        self._contact_model = NS(
            points=NS(radius=pads.radii, group=np.full(len(pads.radii), 2)),
            points_world=lambda q, groups: (q[:3] + pads.centers @ scene.R_DOWN.T, None))
        h.motion = self

    def observe(self, *frames):
        self.frames = frames

    def _attach(self, name):
        assert self.h.held is None
        return True

    def _refresh(self):
        self.observe(*[self.h.capture(f.name) for f in self.frames])

    def clear_view_retract(self, *args):
        return None

    def settle_hold(self, ticks):
        return ticks, None

    def set_obstacles(self, boxes):
        self.boxes = boxes

    def _contact(self, candidate, R, p, name):
        assert candidate["skill"] == "wait"
        def propose(tick):
            q = self.rb.q()[:7]
            return ServoStep(NS(q=q, grip=-1.), q, lambda: None)
        return run_servo(self, self.rb.step_gate, candidate, name, propose)


def reply(status, *ops, meas=()):
    return dict(s=status, why="Check the marker", meas=list(meas), ops=list(ops), boxes=None)


SCRIPT = [
    reply("exec", "T @bad+0,0,.10 | T @part+0,0,.10 @obs",
          meas=["bad: external 1,1", "part: external 48,48"]),
    reply("exec", "C @part+0,0,.30"),
    reply("exec", "wait 1"),
    reply("done"), reply("done"),
]


def make_session(tmp_path, *, hz=20, views=2, script=SCRIPT):
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "replies.json"
    path.write_text(json.dumps(script))
    rb = AnalyticRig(hz)
    client = FrozenReplies(path, log_dir=tmp_path)
    events = []
    checker = NS(attached=None, pr=np.array([.002]), pg=np.array([0]),
                 world_points=lambda q, f: (np.tile([.18, 0., .30], (len(q), 1, 1)), None))
    h = NS(rb=rb, rm=rb.model, cm=None, ex=NS(_stop=lambda cm: dict(brake_state="stopped", brake_ticks=0)), checker=checker, snapshot=scene.box_scene(),
           id_map={}, objects={}, held=None, cur_stage=None, run_dir=tmp_path, astra=client, seg=None,
           scene=NS(lo=np.array([.05, -.45, -.02]), hi=np.array([.85, .45, .62])), _finger=lambda: .04,
           instruction="Observe the marker above the table.", finished=False, max_wall_s=None,
           timing={}, ledger=[], table_z=0., save_img=lambda *args: None, capture=rb.capture, elapsed=lambda: 0.,
           events=events, log=lambda kind, **fields: events.append((kind, fields)),
           _tick=lambda *args: None, carve_robot=lambda: None)
    h.tm = AnalyticTrace(h, device="cpu")
    cameras = views if isinstance(views, dict) else dict(
        list(dict(external="eye", wrist="palm", spare="duplicate").items())[:views])
    calibration = Calibration(np.eye(3), dict(nominal_open_inner_gap_m=.08), cameras, rb.dt_s)
    session = create_session(h, calibration, RigMotion)
    return session

def run_fixture(folder, *, policy=None, **options):
    session = make_session(folder, **options)
    h = session.h
    if policy is not None:
        assert h.policy == policy
    status = session.run([h.capture(name) for name in session.views])
    assert status == "finished", (status, h.ledger)
    ends = [fields["result"] for event, fields in h.events if event == "v3_segment_end"]
    assert len(ends) == 3, (ends, [row for row in h.events if row[0] == "v3_protocol_repair"])
    transit, refusal, wait = ends
    assert transit["candidate"] == 1 and transit["ok"] and transit["actions"] > 0
    assert transit["rejections"][0]["candidate"] == 0
    assert transit["anchor_bindings"][0]["anchor_id"] == "part"
    assert refusal["actions"] == 0 and refusal["reason"] == "target_exceeds_profile_envelope"
    assert wait["ok"] and wait["actions"] == 1
    assert len(h.rb.step_ledger.receipts) == h.rb.steps and h.rb.step_ledger.pending is None
    assert all(r.acknowledged and r.post_status == "ok" for r in h.rb.step_ledger.receipts)
    assert {r.candidate for r in h.rb.step_ledger.receipts if r.phase == "trajectory"} == {1}
    return session



@pytest.mark.parametrize("hz", [15, 20])
def test_static_analytic_session_replans_after_local_refusal(tmp_path, hz):
    session = run_fixture(tmp_path, hz=hz)
    assert session.h.astra.stats()["live_model_calls"] == 0
    assert session.h.ledger[1]["status"] == "interrupted"
    assert session.h.ledger[2]["status"] == "succeeded"
