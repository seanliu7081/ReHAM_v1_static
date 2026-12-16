"""Exercise the DROID controller, contact guard and observer on a CPU plant."""
import functools

from reham.execution.engine import execute_segment

import numpy as np
import pytest

from . import contact_plant
from reham.robots.droid import contact_leash, config
from reham.execution import contact_leash as approach
from reham.robots.droid.droid_model import DroidControllerModel, DroidRobotModel
from reham.geometry import rotvec_to_mat

P = config.P_CONTACT_LEASH


@functools.lru_cache(maxsize=None)
def _models():
    rm = DroidRobotModel()
    return rm, DroidControllerModel(rm)


@functools.lru_cache(maxsize=None)
def _scenarios():
    return contact_plant.scenarios(_models()[0])


@functools.lru_cache(maxsize=None)
def _run(name):
    rm, cm = _models()
    q0, goal, wall, sticky = _scenarios()[name]
    return contact_plant.run_segment(rm, cm, q0, goal, wall, sticky)


def _rows(segment):
    return [dict(zip(segment._ROW, row)) for row in segment.trace]


# ---------------------------------------------------------------- (a) stiffness


def test_k_force_is_the_rotation_free_stiffness():
    rm, cm = _models()
    J = rm.jacobian(rm.full_q(contact_plant.start_pose(rm, contact_plant.P_A)[None]))[0]
    u = np.array([0.3, -0.2, -0.93])
    u /= np.linalg.norm(u)
    # K = |[C6]_tt^-1 u| = kp |(J_t J_t^T + lam^2 I3)^-1 u|, C6 = (J J^T + lam^2 I6) / kp: the contact pushes on the hand
    # and leaves its rotation free (M0 round 2 Isaac presses: 0.66-1.09 x K at eight configurations).
    C6 = (J @ J.T + 0.025 ** 2 * np.eye(6)) / 400.0
    K = contact_leash.k_force(J, u)
    assert K == pytest.approx(np.linalg.norm(np.linalg.solve(C6[:3, :3], u)), rel=1e-12)
    # Rev 6's 6D lock (kept as k_force_6d): locking the rotation too can only stiffen the hand along u.
    K6 = np.linalg.inv(C6)[:3, :3]
    assert contact_leash.k_force_6d(J, u) == pytest.approx(np.linalg.norm(K6 @ u), rel=1e-12)
    assert u @ K6 @ u >= u @ np.linalg.inv(C6[:3, :3]) @ u - 1e-6
    Rw = rotvec_to_mat([0.3, -0.5, 0.8])
    J_rot = np.block([[Rw, np.zeros((3, 3))], [np.zeros((3, 3)), Rw]]) @ J
    assert contact_leash.k_force(J_rot, Rw @ u) == pytest.approx(K, rel=1e-9)  # frame-independent
    # The plan's kp, lam and tau_lead are the live controller's.
    assert (P.kp, P.lam) == (cm.kp_q, cm.lam) and P.tau_lead_s == pytest.approx(cm.tau_lead)
    L_free, L_contact = approach.leash_lengths(contact_leash.k_force(J, u), config.P_CONTACT_LEASH)
    # M0 round 2 constants (notes2/f2isaac.md): free lead 5-6 mm, contact leash <= v8's 5 mm base, 40 N / 22 N budgets
    assert (P.L_floor_m, P.L_cap_m, P.F_impact_N, P.L_contact_cap_m, P.F_steady_N) == (0.005, 0.006, 40.0, 0.005, 22.0)
    assert L_free == pytest.approx(min(0.006, max(0.005, 40.0 / K))) and L_contact == pytest.approx(min(0.005, 22.0 / K))


# TakeMugs integration run, segment at step 2571: a folded elbow (q4 near its lower limit) pushing along u. M0 round 2
# Isaac press there: 11,424 N/m = 0.90 x K (K_F 6D lock 99k at the contact q, 175k at this entry q).
FOLDED_Q = np.array([0.11, -0.68, -0.64, -3.03, -1.28, 3.43, 0.6])
FOLDED_U = np.array([0.874, 0.125, -0.47])


def test_free_leash_floor_at_a_folded_elbow():
    """Where 40 N / K < 5 mm the free leash is v8's 5 mm (never slower than v8, no harder than v8); Rev 6's K_F put it
    at 0.2 mm here (0.1 cm/s)."""
    rm, _ = _models()
    J = rm.jacobian(rm.full_q(FOLDED_Q[None]))[0]
    u = FOLDED_U / np.linalg.norm(FOLDED_U)
    K, K6 = contact_leash.k_force(J, u), contact_leash.k_force_6d(J, u)
    assert K6 > 8.0 * K and 40.0 / K < P.L_floor_m
    L_free, L_contact = approach.leash_lengths(contact_leash.k_force(J, u), config.P_CONTACT_LEASH)
    assert L_free == P.L_floor_m == 0.005 and 40.0 / K6 < 0.0003
    assert L_contact == pytest.approx(22.0 / K) and L_contact > 0.001


def test_wait_and_gripper_receipts_preserve_candidate_after_envelope_filter():
    rm, cm = _models()
    q0 = _scenarios()["A_free_30mm"][0]
    rb = contact_plant.make_robot(rm, contact_plant.WallPlant(rm, q0))
    motion = contact_plant.make_motion(rm, cm, rb)
    rb.step_queue = 3
    for skill, phase, expected, count in (("wait", "contact", "wait_elapsed", 5),
                                          ("set_gripper", "gripper", "stable_gap", 8)):
        rb.step_segment_id = skill
        candidate = dict(profile="contact", xyz_m=None, quaternion_wxyz=None,
                         skill=skill, gripper="open", max_steps=5 if skill == "wait" else 40)
        rejected = dict(candidate, skill="move_relative", xyz_m=[1., 0., 0.])
        start = rb.steps
        result = execute_segment(motion, dict(candidates=[rejected, candidate], object=None))
        assert result["ok"] and result["reason"] == expected and result["candidate"] == 1
        assert rb.steps - start == result["actions"] == count
        assert [(r.queue, r.segment, r.candidate, r.phase, r.acknowledged)
                for r in rb.step_ledger.receipts[start:]] == [(3, skill, 1, phase, True)] * count


def test_observer_mirror_matches_droid_sim():
    """contact_leash mirrors DroidSimRobot._update_torque_observers (EMA 0.25, 15 Hz, 20 rad/s^2 clip, DLS 0.20)."""
    rm, cm = _models()
    plant = contact_plant.WallPlant(rm, contact_plant.start_pose(rm, contact_plant.P_A))
    rb = contact_plant.make_robot(rm, plant)
    rng = np.random.default_rng(3)
    ema = np.zeros(7)
    for k in range(6):
        qd0 = rng.normal(0.0, 0.3, 7)
        qd1 = qd0 + rng.normal(0.0, 0.5 if k < 3 else 3.0, 7)  # later samples exceed the acceleration clip
        tau = rng.normal(0.0, 5.0, 7)
        plant.data.joint_vel[0, :7], plant.data.applied_torque[0, :7] = qd1, tau
        rb._update_torque_observers(qd0)
        ema = contact_leash.OBS_EMA_NEW * contact_leash.observer_raw(tau, qd0, qd1, rm._eff_inertia) \
            + (1.0 - contact_leash.OBS_EMA_NEW) * ema
        np.testing.assert_allclose(rb._tau_ext_ema, ema, rtol=1e-12, atol=1e-12)
        J = rm.jacobian(rb.q()[None])[0]
        np.testing.assert_allclose(rb.wrench()[0], contact_leash.observer_force(J, ema), rtol=1e-9, atol=1e-12)


def test_observer_bias_model_removes_the_free_motion_reading():
    """In free motion the observer reads ~40 N per m/s against the motion (torque sampled at 7/8 of the step);
    the controller model predicts it, so the f_corr diagnostic stays near zero. The touch test itself is kinematic:
    in this plant the hand makes the predicted progress (ratio 1), so free motion never counts as touch. Only led
    steps (command == L_free) decide; the settling steps at the end carry the decision."""
    run = _run("B_free_100mm")
    rows = _rows(run["f2"])
    assert max(r["f_bias_N"] for r in rows) > 0.5  # ~40 N per m/s at 2.5 cm/s
    assert max(r["f_corr_N"] for r in rows) < 0.15
    led = [r for r in rows if r["led"]]
    assert all(r["lead_m"] == pytest.approx(r["L_free_m"], rel=1e-6) for r in led)
    assert all(r["lead_m"] < r["L_free_m"] for r in rows if not r["led"])
    ratios = [r["ratio"] for r in rows if r["ratio"] is not None]
    assert len(ratios) >= len(led) - 2 and min(ratios) > 0.98 and max(ratios) < 1.02
    assert not any(r["touch"] for r in rows)


# ------------------------------------------------------- (b) contact_sim walls

# Peak / steady force of this plant under the M0 round 2 law (Rev 6 in the review's f2_sim_fnorm.txt: 18.7 / 4.7,
# 45.4 / 20.7, 32.5 / 19.8 N). The plant's sticky face locks the grip site's translation and leaves its rotation free,
# so K is its exact static stiffness: steady = K * L_contact = F_steady (+ the in-step ripple of a per-step maximum).
WALLS = {"A_wall_slide": (17.6, 5.5), "A_wall_stick": (42.5, 22.3), "B_wall_stick": (28.1, 19.4)}


@pytest.mark.parametrize("name", sorted(WALLS))
def test_contact_sim_rigid_wall_peak_and_steady_force(name):
    run = _run(name)
    print(f"{name}: peak {run['peak']:.1f} N, steady {run['steady']:.1f} N, {run['steps']} steps")
    assert (run["ok"], run["reason"]) == (False, "segment_stall")
    assert run["peak"] <= 50.0  # plan §3 M0 gate, here in the Python model
    assert run["steady"] <= 1.02 * P.F_steady_N
    peak, steady = WALLS[name]
    assert run["peak"] == pytest.approx(peak, abs=3.0) and run["steady"] == pytest.approx(steady, abs=1.0)
    assert run["accepted"] == []  # _contact never commits a payload-load sample


@pytest.mark.parametrize("name, v_ref", [("A_free_30mm", 23.9), ("B_free_100mm", 25.1)])
def test_free_approach_speed_matches_the_reference_law(name, v_ref):
    run = _run(name)
    assert (run["ok"], run["reason"]) == (True, "arrived")
    chord = np.linalg.norm(_scenarios()[name][1] - run["entry"])
    assert 1e3 * chord / (run["steps"] * contact_plant.DT) == pytest.approx(v_ref, abs=1.0)  # v8: 21 mm/s (5 mm lead)
    rows = _rows(run["f2"])
    assert all(r["mode"] == "free" and r["lead_m"] <= r["L_free_m"] + 1e-12 for r in rows)
    assert np.linalg.norm(run["end"] - _scenarios()[name][1]) <= 0.002


def test_free_setpoint_ramp_feed_forward_and_clamp():
    dt, goal, p = 1.0 / 15.0, np.array([0.1, 0.0, 0.0]), np.zeros(3)
    p_set, v_set, lead = approach.free_setpoint_step(p.copy(), np.zeros(3), goal, p, 0.011, dt)
    assert np.linalg.norm(v_set) == pytest.approx(P.v_free)  # far from the goal: v_free
    assert lead == pytest.approx(0.011)  # 5.3 mm setpoint + 16 mm feed-forward, clipped to L_free
    for _ in range(10):  # hand held still: the setpoint never leaves the leash
        p_set, v_set, lead = approach.free_setpoint_step(p_set, v_set, goal, p, 0.011, dt)
        assert np.linalg.norm(p_set - p) <= 0.011 + 1e-12 and lead <= 0.011 + 1e-12
    near = goal - [0.008, 0.0, 0.0]  # 8 mm left: sqrt(2 a_dec d) = 6.3 cm/s < v_free
    _, v_set, lead = approach.free_setpoint_step(near, np.zeros(3), goal, near, 0.011, dt)
    assert np.linalg.norm(v_set) == pytest.approx(np.sqrt(2 * P.a_dec * 0.008))
    assert lead == pytest.approx(min(0.011, np.linalg.norm(v_set) * (dt + P.tau_lead_s)))
    _, v_set, _ = approach.free_setpoint_step(goal, np.zeros(3), goal, near, 0.011, dt)
    assert not v_set.any()  # setpoint at the goal stops


# ------------------------------------------------------- (c) short moves


def test_short_moves_use_the_contact_leash_from_the_first_step():
    run = _run("A_short_6mm")
    rows = _rows(run["f2"])
    assert (run["ok"], run["reason"]) == (True, "arrived") and run["f2"].short
    assert rows and all(r["mode"] == "short" and not r["touch"] for r in rows)
    assert all(r["lead_m"] <= r["L_contact_m"] + 1e-12 for r in rows)
    assert rows[0]["lead_m"] == pytest.approx(rows[0]["L_contact_m"], rel=1e-6) and rows[0]["L_contact_m"] < 0.005
    longer = _rows(_run("A_free_30mm")["f2"])
    assert longer[0]["mode"] == "free" and longer[0]["lead_m"] > longer[0]["L_contact_m"] + 1e-3
    # Blocked 8 mm move (sticky face 4 mm below): it never tests touch, yet holds no more than F_steady.
    blocked = _run("A_short_8mm_wall")
    assert blocked["reason"] == "segment_stall" and blocked["steady"] <= P.F_steady_N
    assert all(r["mode"] == "short" for r in _rows(blocked["f2"]))


# ------------------------------------------------------- (d) touch and constrained


def test_touch_collapses_the_leash_on_the_same_step_and_constrains_after_two():
    rows = _rows(_run("A_wall_stick")["f2"])
    t = next(i for i, r in enumerate(rows) if r["touch"])
    assert t > 0 and all(r["mode"] == "free" for r in rows[:t])
    assert rows[t - 1]["lead_m"] > rows[t]["L_contact_m"] + 1e-3
    assert rows[t]["mode"] == "contact" and rows[t]["lead_m"] <= rows[t]["L_contact_m"] + 1e-9
    assert not rows[t]["constrained"] and rows[t + 1]["constrained"]
    assert all(r["touch"] and r["mode"] == "contact" for r in rows[t:])  # a held contact keeps touch every step


def test_touch_is_the_progress_test():
    """Touch: along the step's commanded direction the hand made <= touch_ratio of the controller-predicted progress,
    decided once >= touch_min_pred_m of predicted progress has accumulated on led steps (command == the leash); the
    decision is carried in between and through steps that command less than the leash (settling onto the goal).
    Sideways prediction errors and a force reading alone never touch."""
    rm, cm = _models()
    q = np.r_[contact_plant.start_pose(rm, contact_plant.P_A), 0.0, 0.0]
    J = rm.jacobian(q[None])[0]
    Jp = np.linalg.pinv(J[:3])
    u, side = np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0])

    def step(seg, pred_mm, moved_mm, force=0.0, pred_side_mm=0.0, settle=False):
        # one control step from q commanding along u (the full leash, or 40% of it when settling): the prediction
        # moves the grip site pred_mm along u (and pred_side_mm sideways), the hand moved moved_mm along u
        lead = seg.free_lead(np.zeros(3), 0.05 * u, 0.05 * u, 0.05, u)
        seg.commanded(np.zeros(3), (0.4 if settle else 1.0) * lead * u, False)
        seg.after_step(q[:7], q[:7] + Jp @ (1e-3 * (pred_mm * u + pred_side_mm * side)))
        q_now = q.copy()
        q_now[:7] += Jp @ (1e-3 * moved_mm * u)
        return seg.sense(q_now, np.zeros(9), J, np.array([0.0, 0.0, force]))

    seg = approach.ContactApproach(cm, np.zeros(3), 0.05, config.P_CONTACT_LEASH,
                                         contact_leash.contact_stiffness, contact_leash.ObserverBias(cm))
    assert seg.sense(q, np.zeros(9), J, np.array([0.0, 0.0, 60.0])) == 0  # no prediction yet; 60 N alone is not touch
    assert step(seg, 2.0, 1.9, force=60.0) == 0 and seg.ratio == pytest.approx(0.95, abs=0.02)
    assert step(seg, 2.0, 0.6) == 1 and seg.ratio == pytest.approx(0.3, abs=0.02)  # blocked: touch on this step
    assert step(seg, 0.2, 0.0) == 2 and step(seg, 0.2, 0.2) == 3  # < 0.5 mm predicted so far: touch carried
    assert step(seg, 0.2, 0.2) == 0 and seg.ratio == pytest.approx(0.4 / 0.6, abs=0.02)  # decided: moving again
    assert step(seg, 2.0, -0.5) == 1 and seg.ratio < 0.0  # pushed back counts as blocked
    assert step(seg, 1.0, 1.0, pred_side_mm=0.8) == 0  # a sideways prediction error is not a shortfall
    # settling (command shorter than the leash): a stalled hand neither decides nor accumulates
    assert step(seg, 2.0, 0.0, settle=True) == 0 and step(seg, 2.0, 0.0, settle=True) == 0
    assert seg.ratio == pytest.approx(1.0, abs=0.02) and seg.pred == pytest.approx(0.002, abs=1e-4)
    assert step(seg, 0.3, 0.3) == 0 and seg._pred_sum == pytest.approx(0.0003, abs=2e-5)  # only the led 0.3 mm
    rows = [dict(zip(seg._ROW, r)) for r in seg.trace]
    assert [r["led"] for r in rows] == [True] * 7 + [False, False, True]
    short = approach.ContactApproach(cm, np.zeros(3), 0.009, config.P_CONTACT_LEASH,
                                         contact_leash.contact_stiffness, contact_leash.ObserverBias(cm))
    short.sense(q, np.zeros(9), J, np.zeros(3))
    assert step(short, 2.0, 0.0) == 0 and short.ratio == pytest.approx(0.0, abs=0.02)  # chord < 10 mm never touches
