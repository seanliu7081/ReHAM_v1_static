"""Both drivers share contact attribution and the same conservative map update."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from reham.execution.observation import SceneHistory
from reham.execution.trace import TraceSession
from reham.execution.trajectory import ExecResult
from reham.robots.droid.tracemotion import TraceMotion as Joint
from reham.robots.panda.tracemotion import TraceMotion as Osc
from reham.world.scene import NearField, OCC, SceneMap


class Sweep:
    """The pad center is at the measured x. Only the last sample reaches a witness."""

    def __init__(self, rm):
        self.seen = []

    def excludes(self, points, poses):
        _, p = poses
        self.seen.append(p[:, 0, 0].copy())
        return np.any(np.abs(points[:, None, 0] - p[:, 0, 0]) < .001, axis=1)


def fixture(*, sweep=Sweep, mode="obstructed", status="contact"):
    h = SceneHistory()
    h.scene = scene = SceneMap([0., 0., 0.], [.30, .30, .30], res=.005)
    h.free_mem = np.ones(scene.shape, bool)
    h.held, h.objects = None, {}
    h.checker = NS(pg=np.array([2, 2]), attached=None, near=NearField(lambda: scene, h.objects))
    h.rm = rm = NS(points=NS(body=np.array([0, 0])), body_names=["pad"])
    # Independent jaw encoders. Do not silently average them at a contact.
    q = np.r_[.15, .12, .12, np.zeros(4), .022, -.032]
    timed = np.tile(q[:7], (3, 1))
    timed[:, 0] = [.12, .16, .20]

    def fk(Q):
        assert np.all(Q[:, 7:] == q[7:])
        return np.tile(np.eye(3), (len(Q), 1, 1, 1)), Q[:, None, :3]

    rm.fk = fk
    rm.points_world = lambda Q, fk: fk[1] + np.array([[-.02, 0., 0.], [.01, 0., 0.]])
    last = q.copy()
    last[0] = .163 if mode == "in_brake" else .151
    receipt = NS(phase="brake", step=9, acknowledged=mode != "unconfirmed", measured=last)
    h.rb = NS(steps=9, step_ledger=NS(receipts=[receipt]), q=lambda: last)
    h.cm, h.detector = None, NS(last={"err": .001, "thr": .002})
    h._drop_check = h._tick = h.log = h._rec = h.carve_robot = lambda *a, **k: None

    def run(*a, **kw):
        measured = np.stack([q, q])
        measured[0, 0] = .163 if mode == "in_flight" else .13
        if mode == "missing":
            measured = None
        return ExecResult(status, 2, dict(stop_q=q.tolist(), step=1, first_step=8, last_step=9,
                                          brake_ticks=1), measured)

    h.ex = NS(run_timed=run)
    tm = TraceSession.__new__(TraceSession)
    tm.h, tm.geometry = h, NS(measured_sweep=sweep)
    tm._robot_sweep = tm._last_touch = None
    tm.drive_guard = lambda *args: (None, None)
    tm.remaining_ms = lambda: 100.
    tm.defect = lambda *args: None
    tm.counts = {"executions": 0}
    req = NS(meta={"tag": "move"}, request_id="probe")
    resp = NS(timed=NS(q=timed), stats={})
    return tm, lambda: tm._execute_timed(req, resp, None, -1., .04)


def test_shared_contact_patch_uses_the_leading_face_and_original_trigger_step():
    assert Joint._contact_front is Osc._contact_front is TraceSession._contact_front
    tm, run = fixture()
    scene = tm.h.scene
    occupied = tuple(scene.index([.163, .13, .12]))
    scene.state[occupied], scene.label[occupied] = OCC, 8
    result = run()
    info = result.info
    assert result.status == "contact" and info["contact_group"] == "finger"
    assert info["contact_body"] == "pad" and info["contact_step"] == 8
    assert info["contact_localization"] == "blind_moving_surface_estimate"
    assert 0 < info["tactile_patch_points"] < 49 and len(scene.cloud)
    np.testing.assert_array_equal(tm._robot_sweep.seen[0], [.13, .15, .151])
    np.testing.assert_allclose(scene.cloud[:, 0], .163)
    assert scene.label[occupied] == 8
    assert not np.any(tm.h.free_mem[tuple(scene.index(scene.cloud).T)])
    assert not np.any(np.all(scene.index(scene.cloud) == occupied, axis=1))
    size = len(scene.cloud)
    again = run()
    assert again.info["contact_localization"] == "moving_surface_near_mapped_obstacle"
    assert len(scene.cloud) == size and not again.info["tactile_patch_points"]


@pytest.mark.parametrize("mode", ["in_flight", "in_brake", "missing", "unconfirmed", "no_sweep"])
def test_self_overlap_or_missing_measurement_never_creates_an_occupied_voxel(mode):
    tm, run = fixture(sweep=None if mode == "no_sweep" else Sweep, mode=mode)
    info = run().info
    assert info["contact_localization"].startswith("uncertain_")
    assert info["approx_contact_xyz_m"] is None and not info["tactile_patch_points"]
    assert tm._last_touch is None and not np.any(tm.h.scene.state == OCC)
    assert tm.h.free_mem.all() and not len(tm.h.scene.cloud)


def test_tracking_error_without_contact_evidence_does_not_add_a_surface():
    tm, run = fixture(status="tube_exit")
    assert "contact_localization" not in run().info
    assert tm._robot_sweep is None and not len(tm.h.scene.cloud)
    tm.h.detector.last["err"] = .003
    assert run().info["tactile_patch_points"] == 49
