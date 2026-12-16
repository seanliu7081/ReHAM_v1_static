import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("robolab")
from robolab.core.task.instruction import TrackedInstructionFields
from reham.benchmarks.robolab.eval_client import ReHAMInferenceClient, _host_outcome
from reham.benchmarks.robolab.eval_output import ensure_instruction_protocol
from reham.agent.llm import AstraError
from reham.execution.steps import StepCommitGate, StepLedger, issue_step


class EncoderGate(StepCommitGate):
    """A direct-position rig with injectable terminal guard failures."""

    def hold_one(self, phase):
        wire = self.robot.hold_action().astype(np.float32)
        def pre(predicted):
            if phase == "terminal_settle" and getattr(self.robot, "refuse", None) == "pre":
                return "blocked_before_hold", {}

        def post():
            if phase == "terminal_settle" and getattr(self.robot, "refuse", None) == "post":
                return "blocked_after_hold", {}

        return self.commit_one(wire, phase, q_pred=wire[:7], pre=pre, post=post)

    def _wire(self, cmd):
        return cmd

    def _send(self, cmd, phase):
        issue_step(self.robot, cmd, lambda: self.robot._publish(cmd), phase)


class TestClient(ReHAMInferenceClient):
    __test__ = False

    def __init__(self, policy):
        super().__init__(SimpleNamespace(model="test", effort="low", instruction_type=["specific"]))
        self.policy = policy
        self.calls = []
        self.device = "cpu"
        self.steps = 0
        self.encoders = np.zeros(8, dtype=np.float32)
        self.step_ledger = StepLedger()
        self.step_gate = EncoderGate(self)
        self.step_ledger.bind(self.step_gate)
        self.finished_policy = threading.Event()

    def _audit_calibration(self):
        return {}

    def q(self):
        return self.encoders.copy()

    def hold_action(self):
        return self.q()

    def eef_pose(self):
        return np.eye(3), self.q()[:3]

    def _run_policy(self):
        self.rb = self
        self.harness = SimpleNamespace(
            close=lambda: None, log=lambda *args, **kwargs: None, astra=SimpleNamespace(stats=lambda: {}),
            seg=SimpleNamespace(calls=0, seconds=0), tm=SimpleNamespace(summary=lambda: {}),
        )
        try:
            return self.policy(self)
        finally:
            self.finished_policy.set()

    def step(self):
        self.calls.append(("before", self.steps))
        action = np.ones(8, dtype=np.float32)
        self.step_gate.commit_one(action, "contact", q_pred=action[:7])
        self.calls.append(("after", self.steps))


class OfficialClientTests(unittest.TestCase):
    def prepare(self, policy):
        client = TestClient(policy)
        env = SimpleNamespace(num_envs=1, device="cpu", episode_length_buf=np.zeros(1, dtype=int),
                              all_terminated=False)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(client.close)
        client.bind_environment(env, object(), folder.name)
        instruction = TrackedInstructionFields({"specific": "Test instruction"})
        client.prepare_episode(0, instruction)
        self.assertEqual(instruction.instruction_fields_used, ["specific"])
        self.assertEqual(client.instruction, "Test instruction")
        self.assertEqual(client.calls, [])
        return client, env

    def test_policy_exit_holds_until_official_termination(self):
        for reason in ("finished", "blocked", "call_budget", "timeout", "model_error"):
            with self.subTest(reason=reason):
                def policy(client):
                    client.step()
                    return reason

                client, env = self.prepare(policy)
                for i in range(4):
                    action = client.infer(None, None)["action"]
                    np.testing.assert_equal(action, np.ones(8) if i == 0 else client.q())
                    if i == 0:
                        # Policy must still be parked while the owner has the action.
                        self.assertEqual(client.calls, [("before", 0)])
                    env.episode_length_buf[0] += 1
                    client.encoders = np.full(8, i + 1.5)
                env.all_terminated = True
                client.reset()
                self.assertEqual(client.calls, [("before", 0), ("after", 1)])
                self.assertEqual(client.episode_metadata()["reham_exit_reason"], reason)
                self.assertEqual(client.episode_metadata()["policy_active_steps"], 1)
                self.assertEqual(client.steps, 4)
                self.assertEqual(client.episode_metadata()["policy_steps"],
                                 dict(issued=1, executed=1, acknowledged=1, unresolved=0))
                self.assertEqual(client.episode_metadata()["host_hold_steps"],
                                 dict(issued=3, executed=3, acknowledged=2, unresolved=0))
                self.assertEqual(client.episode_metadata()["host_checked_steps"], 2)
                tail = client.step_ledger.receipts[1:]
                assert all(r.phase == "terminal_settle" and r.executed and r.predicted for r in tail)
                assert all(r.measured and r.post_status == "ok" for r in tail[:-1])
                assert tail[-1].interrupted and not tail[-1].acknowledged

    def test_terminal_refusal_ends_admissions_and_keeps_only_one_fixed_simulator_latch(self):
        for at in ("pre", "post"):
            def policy(client):
                client.refuse = at
                return "blocked"

            client, env = self.prepare(policy)
            if at == "post":
                client.infer(None, None)
                env.episode_length_buf[0] += 1
            for tick in range(3):
                action = client.infer(None, None)["action"]
                np.testing.assert_equal(action, np.zeros(8))
                action[0] = 99.  # Caller mutation cannot change the latch.
                env.episode_length_buf[0] += 1
                client.encoders[0] = (tick + 1) * .001
            env.all_terminated = True
            client.reset()
            meta = client.episode_metadata()
            gated = int(at == "post")
            self.assertEqual(client._issued, 3 + gated)
            self.assertEqual(meta["policy_active_steps"], 0)
            self.assertEqual(meta["host_checked_steps"], 0)
            self.assertEqual(meta["reham_exit_reason"], "blocked")
            self.assertEqual(meta["host_hold_steps"],
                             dict(issued=gated, executed=gated, acknowledged=gated, unresolved=0))
            audit = meta["host_settle_audit"]
            self.assertEqual(audit["gate_warning"]["executed"], bool(gated))
            self.assertEqual(audit["gate_warning"]["step"], gated)
            self.assertEqual(audit["host_only_steps"], 3)
            self.assertEqual(audit["host_only_command"], [0.] * 8)
            self.assertAlmostEqual(audit["peak_eef_displacement_m"], .003)
            self.assertAlmostEqual(audit["final_eef_displacement_m"], .003)
            json.dumps(meta, allow_nan=False)
            self.assertEqual(len((client.run_dir / "steps.jsonl").read_text().splitlines()), gated)

    def test_terminal_refusal_never_publishes_a_nonfinite_latch(self):
        def policy(client):
            client.refuse = "pre"
            client.encoders[0] = np.nan
            return "blocked"
        client, env = self.prepare(policy)
        with self.assertRaisesRegex(ValueError, "non-finite RoboLab terminal hold"):
            client.infer(None, None)
        self.assertEqual(client._issued, 0)

    def test_post_episode_recorder_evidence_keeps_only_host_interval(self):
        from robolab.core.task.status import StatusCode
        reports = [[dict(score=value)] for value in (0., .5, .25, .125)]
        events = [dict(step=i, code=int(StatusCode.GRIPPER_HIT_OBJECT)) for i in range(1, 5)]
        result = _host_outcome(reports, events + [dict(step=3, code=101)], 2)
        self.assertEqual(result, dict(progress_at_policy_end=.5, progress_at_freeze=.125,
                                      progress_change=-.375, events=events[2:]))
        self.assertIsNone(_host_outcome(reports, events, 0)["progress_change"])
        self.assertEqual(_host_outcome([None], None, 1), dict(progress_at_policy_end=None,
                         progress_at_freeze=None, progress_change=None, events=None))

    def test_termination_wakes_parked_policy(self):
        def policy(client):
            for _ in range(20):
                client.step()
            self.fail("continued policy execution past freeze")

        client, env = self.prepare(policy)
        for _ in range(3):
            client.infer(None, None)
            env.episode_length_buf[0] += 1
        env.all_terminated = True
        client.reset()
        self.assertTrue(client.finished_policy.is_set())
        self.assertEqual(client.episode_metadata()["reham_exit_reason"], "environment_terminated")
        self.assertEqual(client.episode_metadata()["policy_active_steps"], 3)
        self.assertEqual(client.steps, 3)
        self.assertEqual(client.calls[-1], ("before", 2))
        self.assertEqual(client.episode_metadata()["policy_steps"],
                         dict(issued=3, executed=3, acknowledged=2, unresolved=0))
        final = client.step_ledger.receipts[-1]
        stored = [json.loads(line) for line in (client.run_dir / "steps.jsonl").read_text().splitlines()]
        self.assertEqual(len(stored), 3)
        self.assertTrue(stored[-1]["executed"])
        self.assertFalse(stored[-1]["acknowledged"])
        self.assertTrue(stored[-1]["interrupted"])
        self.assertTrue(final.interrupted and final.executed and not final.acknowledged)

    def test_pending_action_cancelled_before_official_step(self):
        def policy(client):
            client.step()
            self.fail("the interrupted action must not be retried")

        client, env = self.prepare(policy)
        client.infer(None, None)
        env.all_terminated = True
        client.reset()
        self.assertEqual(client.step_ledger.summary(),
                         dict(issued=1, executed=0, acknowledged=0, unresolved=0))

    def test_transport_failure_does_not_publish_first_action(self):
        def policy(client):
            client.harness.model_error = AstraError("throttled", status=429)
            return "model_error"

        client, env = self.prepare(policy)
        with self.assertRaises(AstraError):
            client.infer(None, None)
        client.reset()
        self.assertTrue(AstraError("throttled", status=429).infrastructure)
        self.assertFalse(AstraError("invalid response", code="json").infrastructure)
        self.assertEqual(client.steps, 0)
        self.assertEqual(env.episode_length_buf[0], 0)

    def test_zero_motion_policy_finish_and_post_motion_transport_failure_hold(self):
        for active_steps in (0, 1):
            def policy(client):
                for _ in range(active_steps):
                    client.step()
                if active_steps:
                    client.harness.model_error = AstraError("network disconnected", code="network")
                    return "model_error"
                return "finished"

            client, env = self.prepare(policy)
            for _ in range(3):
                client.infer(None, None)
                env.episode_length_buf[0] += 1
            env.all_terminated = True
            client.reset()
            self.assertEqual(client.episode_metadata()["policy_active_steps"], active_steps)
            self.assertEqual(client.steps, 3)

    def test_cuda_oom_retries_unstarted_episode_and_holds_an_active_one(self):
        for active in (False, True):
            def policy(client):
                if active:
                    client.step()
                raise torch.OutOfMemoryError("model allocation")

            client, env = self.prepare(policy)
            if active:
                client.infer(None, None)
                env.episode_length_buf[0] += 1
                np.testing.assert_equal(client.infer(None, None)["action"], client.q())
                env.episode_length_buf[0] += 1
                env.all_terminated = True
                client.reset()
                self.assertEqual(client.episode_metadata()["reham_exit_reason"], "infrastructure_error")
            else:
                with self.assertRaises(torch.OutOfMemoryError):
                    client.infer(None, None)
                client.reset()
                self.assertEqual(env.episode_length_buf[0], 0)

    def test_resume_after_torn_final_result_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ensure_instruction_protocol(folder, "default")
            table = folder / "episode_results.jsonl"
            committed = b'{"instruction_type":"default","episode":0}\n'
            partial = committed + b'{"episode":1,'
            table.write_bytes(partial)
            ensure_instruction_protocol(folder, "default")
            self.assertEqual(table.read_bytes(), committed)
            backup = next((folder / ".incomplete").rglob(table.name))
            self.assertEqual(backup.read_bytes(), partial)

    def test_different_instruction_type_rejected_before_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ensure_instruction_protocol(folder, "specific")
            ensure_instruction_protocol(folder, "specific")
            with self.assertRaisesRegex(ValueError, "Different instruction"):
                ensure_instruction_protocol(folder, "vague")
