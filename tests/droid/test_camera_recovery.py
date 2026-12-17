"""CPU checks for same-step RTX recovery and the host/worker handoff."""
from contextlib import nullcontext
from types import SimpleNamespace
import threading

import numpy as np
import pytest
import torch

from reham.benchmarks.robolab.camera import CameraGuard, CameraUnavailable
from reham.robots.droid.droid_sim import DroidSimRobot, ROBOLAB_CAMERA_MAP


class Sensor:
    def __init__(self, sim):
        self.sim = sim
        self.frame = torch.tensor([3])
        self._is_outdated = torch.tensor([False])
        self.depth = torch.full((1, 80, 120, 1), float("inf"))
        self.data = SimpleNamespace(output={"distance_to_image_plane": SimpleNamespace(torch=self.depth),
                                           "rgb": torch.zeros((1, 80, 120, 3), dtype=torch.uint8)})

    def update(self, dt, force_recompute):
        assert dt == 0 and force_recompute
        if self._is_outdated.item():
            self.frame += 1
            if self.sim.render_generation >= self.sim.restore_at:
                self.depth.fill_(.65)
                self.data.output["rgb"].fill_(self.sim.render_generation)
            self._is_outdated.fill_(False)


def rig(restore_at=2):
    sim = SimpleNamespace(render_generation=0, restore_at=restore_at, get_physics_step_count=lambda: 88)
    def render():
        assert threading.current_thread() is threading.main_thread()
        sim.render_generation += 1

    sim.render = render
    cameras = {name: Sensor(sim) for name in ROBOLAB_CAMERA_MAP.values()}
    return SimpleNamespace(scene=cameras, sim=sim, episode_length_buf=np.array([0]), num_envs=1,
                           device="cpu", all_terminated=False)


def test_single_occluded_camera_and_upward_wrist_do_not_interrupt():
    guard = CameraGuard(rig())
    guard.cameras["external_left"].depth[:, :8].fill_(1.5)
    guard.cameras["external_right"].depth.fill_(0)
    guard.cameras["wrist"].depth.fill_(float("nan"))
    assert guard.check()
    guard.require()
    assert not guard.events and guard.env.sim.render_generation == 0


def test_retry_reads_three_new_frames_without_host_or_physics_steps():
    env = rig()
    env.episode_length_buf[0] = 11
    guard = CameraGuard(env)
    assert guard.check()
    assert guard._clock() == (11, 88)
    event, = guard.events
    assert event["attempts"] == 2 and event["recovered"]
    assert event["step"] == 11 and event["physics_step"] == 88
    assert all(n == 0 for n in event["before"].values())
    assert all(n == 1 for n in event["after"].values())
    assert all(c.frame.item() == 5 and c.data.output["rgb"].min().item() == 2 for c in env.scene.values())
    assert guard.check() and env.sim.render_generation == 2


def test_cuda_reclaims_unused_cache_once_per_loss_and_still_requires_fresh_frames(monkeypatch):
    from reham.benchmarks.robolab import camera

    env = rig(restore_at=99)
    env.device = "cuda:3"
    guard = CameraGuard(env)
    calls = []

    def select(device):
        assert device == torch.device("cuda:3")
        calls.append("select")
        return nullcontext()

    monkeypatch.setattr(camera, "gc", SimpleNamespace(collect=lambda: calls.append("collect")))
    monkeypatch.setattr(torch.cuda, "device", select)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: 600 if "empty" not in calls else 400)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: 400)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (200 if "empty" not in calls else 400, 800))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty"))
    for sensor in env.scene.values():
        sensor.depth.fill_(.6)
    assert guard.check() and not calls
    env.episode_length_buf[0] += 1
    assert guard.check() and guard.events[-1]["stale"] and not calls
    for sensor in env.scene.values():
        sensor.depth.fill_(float("inf"))
    assert not guard.check() and guard.events[-1]["attempts"] == 4
    assert calls == ["select", "collect", "empty"]
    assert guard.events[-1]["cuda_memory"] == {
        "before": dict(reserved_bytes=600, allocated_bytes=400, free_bytes=200),
        "after": dict(reserved_bytes=400, allocated_bytes=400, free_bytes=400),
    }


def test_no_stale_image_or_move_when_foreground_disappears():
    env = rig(restore_at=999)
    guard = CameraGuard(env)
    for cam in env.scene.values():
        cam.depth.fill_(.5)
    assert guard.check()
    for cam in env.scene.values():
        cam.depth.fill_(float("inf"))
        cam.depth[0, 0, 0] = .5  # sparse noise is insufficient
    assert not guard.check()
    assert len(guard.events) == 1 and not guard.events[0]["recovered"] and env.sim.render_generation == 4
    robot = DroidSimRobot.__new__(DroidSimRobot)
    robot.env = SimpleNamespace(require_rgbd=guard.require)
    with pytest.raises(CameraUnavailable):
        robot.capture()
    with pytest.raises(CameraUnavailable):
        robot.step_pre("trajectory", None, None)
    assert robot.step_pre("terminal_settle", None, None) is None


def test_cached_sensor_is_not_counted_as_fresh():
    env = rig(restore_at=1)
    stale = env.scene["wrist_cam"]
    stale.update = lambda *a, **kw: None
    guard = CameraGuard(env)
    assert not guard.check()
    assert "new frame" in guard.events[-1]["error"]


def test_deduplicated_render_cannot_fake_new_sensor_frames():
    env = rig(restore_at=0)
    env.sim.render = lambda: None
    guard = CameraGuard(env)
    assert not guard.check()
    assert "render generation" in guard.events[-1]["error"]
    assert all(camera.frame.item() == 3 for camera in env.scene.values())


def test_frozen_frame_counter_requires_a_new_exposure_even_if_depth_looks_good():
    env = rig(restore_at=1)
    guard = CameraGuard(env)
    for camera in env.scene.values():
        camera.depth.fill_(.5)
    assert guard.check() and not guard.events
    env.episode_length_buf[0] += 1
    assert guard.check()
    assert guard.events[0]["stale"] and guard.events[0]["recovered"]
    for camera in env.scene.values():
        camera.frame += 1
    env.episode_length_buf[0] += 1
    assert guard.check() and len(guard.events) == 1


def test_unexpected_physics_step_is_fatal():
    env = rig()
    env.sim.get_physics_step_count = lambda: env.sim.render_generation
    with pytest.raises(RuntimeError, match="changed the RoboLab or physics step"):
        CameraGuard(env).check()


@pytest.mark.parametrize("initial", [True, False])
def test_host_never_replays_a_move_after_failed_camera_recovery(tmp_path, initial):
    from robolab.core.task.instruction import TrackedInstructionFields
    from .test_official_client import TestClient

    env = rig(restore_at=999)
    if not initial:
        for camera in env.scene.values():
            camera.depth.fill_(.5)
    events = []

    def policy(client):
        client.harness.log = lambda name, **kw: events.append((name, kw))
        client.harness.seg.assets = None
        client.harness.finished = True
        client.dt_s = 1. / 15.
        client.step_gate.budget = SimpleNamespace(snapshot=lambda: {}, wall_left_s=None)
        client._require_rgbd = client._cameras.require
        client.step_pre = DroidSimRobot.step_pre.__get__(client)
        client.step_post = DroidSimRobot.step_post.__get__(client)
        client.step()
        pytest.fail("queued action survived the camera fault")

    client = TestClient(policy)
    client.bind_environment(env, object(), tmp_path)
    client.prepare_episode(0, TrackedInstructionFields({"specific": "test"}))
    try:
        if initial:
            with pytest.raises(CameraUnavailable):
                client.infer(None, None)
            assert client._issued == 0 and not client.calls
            return
        np.testing.assert_equal(client.infer(None, None)["action"], np.ones(8))
        env.episode_length_buf[0] += 1
        for camera in env.scene.values():
            camera.depth.fill_(float("inf"))
        for _ in range(2):
            np.testing.assert_equal(client.infer(None, None)["action"], np.zeros(8))
            env.episode_length_buf[0] += 1
        env.all_terminated = True
        client.reset()
        meta = client.episode_metadata()
        assert meta["reham_exit_reason"] == "infrastructure_error" and not meta["policy_finished"]
        assert meta["policy_active_steps"] == 1 and meta["host_post_policy_steps"] == 2
        assert meta["policy_steps"] == dict(issued=1, executed=1, acknowledged=1, unresolved=0)
        assert client.step_ledger.receipts[0].post_status == "no fresh workspace observation"
        assert meta["camera_refreshes"][0]["step"] == 1 and len(meta["camera_refreshes"]) == 1
        assert [name for name, _ in events].count("policy_end") == 1
    finally:
        client.close()
        assert client._cameras is None
