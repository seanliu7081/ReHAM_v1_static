"""v9 F0 close_motion_gate (plan §2.0; Rev 6.3 exit, notes3/rev6_3_design.md §1; Rev 6.5 probe fixes, M1_REPORT.md
decision 1): a close that starts from an open gripper returns stable_gap only once the fingers have moved; a pin
retreats the hand along -approach (fingertips a clearance above the support while the gripper closes). After a retreat
the exit needs an object stop confirmed by the probe rise (Rev 6.5: a window that rose probe_rise lag_steps steps before
its end, with a cumulative gap drop < probe_drop from its start; re-checked in both directions until the exit) or an
empty close; otherwise the close ends in segment_stall (unmoved, pinned at rise_cap, no_rise)."""

import numpy as np
import pytest

from reham.robots.droid import config
from reham.robots.droid.close_gate import TipAdvance
from reham.execution.close_gate import EMPTY_GAP_M, CloseMotionGate, gate_scope
from reham.robots.droid.droid_model import DroidRobotModel

TIP = TipAdvance.of()
OPEN = TIP.open_gap  # Robotiq 2F-85 pad gap, fully open (84.69 mm)
EMPTY = TIP.closed_gap  # closed on nothing (1.55 mm)
TOP_DOWN = np.diag([1.0, -1.0, -1.0])  # approach axis R[:, 2] points down
ENTRY = np.array([0.5, 0.0, 0.2])
P = config.P_CLOSE_GATE
_GRID = np.linspace(EMPTY, OPEN, 4001)
_SWEPT = np.array([TIP.swept(g) for g in _GRID])
_ADV = np.array([TIP.advance(g) for g in _GRID])


# ---------------------------------------------------------------- gripper model and scope

def test_tip_advance_is_the_robot_models_fingertip_curve():
    rm = DroidRobotModel()
    tip = TipAdvance.of(rm)
    assert tip.open_gap == pytest.approx(0.08469, abs=1e-5) and tip.closed_gap == pytest.approx(0.00155, abs=1e-5)
    assert tip.advance(tip.open_gap) == pytest.approx(0.0, abs=1e-9)
    assert tip.max_advance == pytest.approx(0.01368, abs=2e-5)  # peak near a 10 mm gap
    assert tip.advance(tip.closed_gap) == pytest.approx(0.01350, abs=2e-5)  # the tips draw back a little at the end
    assert tip.swept(tip.closed_gap) == pytest.approx(tip.max_advance)
    gaps = np.linspace(tip.closed_gap, tip.open_gap, 200)
    assert np.all(np.diff([tip.swept(g) for g in gaps]) <= 1e-12)  # swept advance never shrinks while closing
    # the fallback (robot asset) and the harness model agree
    assert TIP.advance(0.05) == pytest.approx(tip.advance(0.05)) and TIP.open_gap == pytest.approx(tip.open_gap)


def test_gate_scope_closes_the_re_close_loophole():
    assert gate_scope("open", 0.040, TIP) == "open_command"  # v8's open->close test, whatever the gap
    assert gate_scope("close", OPEN, TIP) == "open_fingers"  # command already "close", fingers still open
    assert gate_scope("close", OPEN - P.dg_move_m + 1e-6, TIP) == "open_fingers"
    assert gate_scope("close", OPEN - P.dg_move_m - 1e-6, TIP) is None
    assert gate_scope("close", 0.0823, TIP, failed_gap=0.0823) == "after_f0_fail"  # previous F0 failure, not closed
    assert gate_scope("close", 0.0823 - P.dg_move_m - 1e-6, TIP, failed_gap=0.0823) is None  # closed since
    assert gate_scope("close", 0.040, TIP) is None and gate_scope("close", EMPTY, TIP) is None  # holding / empty


def _riding_drop(g0, theta_deg, d):
    """Quasi-static gap drop of tips riding a support that rises inward at theta_deg while the hand rises d (spec §1:
    adv(g) - adv(g0) + tan(theta) (g0 - g) / 2 = d, on the asset's advance curve), or None once the tips would pass the
    advance peak (then nothing holds the fingers)."""
    g = _GRID[_GRID <= g0][::-1]
    lhs = (_ADV[_GRID <= g0][::-1] - TIP.advance(g0)) + np.tan(np.radians(theta_deg)) * (g0 - g) / 2
    k = int(np.argmax(lhs >= d)) if (lhs >= d).any() else None
    if k is None or k == 0:
        return None
    f = (d - lhs[k - 1]) / (lhs[k] - lhs[k - 1])  # linear between the grid points
    return g0 - (g[k - 1] + f * (g[k] - g[k - 1]))


def test_probe_drop_threshold_sits_below_the_60deg_riding_drop_at_every_gap():
    """Constant derivation (Rev 6.3 §1): riding tips on a support up to 60 deg let the gap drop more than probe_drop over
    probe_rise at any gap a probe can start from (<= dg_move below fully open); steeper supports act as walls (the
    documented limit). Exact quasi-static values on the asset's curve (notes3/f0probe.md: the minimum is 1.57 mm at
    83.2 mm; the spec's table gives 1.70 mm at 84.6 mm and 1.60 mm at 80 mm)."""
    gaps = np.linspace(OPEN - P.dg_move_m, 0.020, 60)
    d60 = [_riding_drop(g, 60.0, P.probe_rise_m) for g in gaps]
    assert min(d60) > P.probe_drop_m and min(d60) == pytest.approx(0.00157, abs=3e-5)
    assert _riding_drop(0.080, 60.0, P.probe_rise_m) == pytest.approx(0.00161, abs=2e-5)
    for theta in (0.0, 20.0, 30.0, 45.0):
        assert all(d is None or d > P.probe_drop_m for d in (_riding_drop(g, theta, P.probe_rise_m) for g in gaps))
    assert max(_riding_drop(g, 70.0, P.probe_rise_m) for g in gaps) < P.probe_drop_m  # a wall: out of scope


# ---------------------------------------------------------------- pure gate

def test_gate_free_fingers_never_retreat():
    gate = CloseMotionGate(OPEN, ENTRY, TOP_DOWN[:, 2], TIP)
    events = [gate.update(n, OPEN if n == 0 else 0.040, ENTRY) for n in range(30)]
    assert events == [()] * 30 and gate.moved and not gate.retreating and not gate.failed and not gate.probing
    assert gate.exit_blocked(30, 0.040, ENTRY) == (False, None)
    assert gate.tip_height(0.040, ENTRY) == pytest.approx(-TIP.advance(0.040))


def test_gate_unmoved_fingers_retreat_at_n_detect_then_fail_after_n_relief():
    gate = CloseMotionGate(OPEN, ENTRY, TOP_DOWN[:, 2], TIP)
    events = {n: e for n in range(40) if (e := gate.update(n, OPEN, ENTRY))}
    assert events == {P.n_detect: ("backoff",), P.n_detect + P.n_relief: ("fail",)}
    assert gate.cause == "unmoved" and gate.fail_cause == "unmoved" and not gate.moved and not gate.probing


def test_gate_retreat_target_tracks_the_fingertip_advance_ahead_of_the_gap():
    gate = CloseMotionGate(OPEN, ENTRY, TOP_DOWN[:, 2], TIP)
    for n in range(P.n_detect + 1):
        gate.update(n, OPEN, ENTRY + [0.0, 0.0, 0.0004])  # stall relaxation: the hand rose 0.4 mm (h_tip +0.4 mm)
    assert gate.retreating and gate.h_sup == pytest.approx(0.0004)
    assert gate.rise == pytest.approx(gate.h_sup + P.clearance_m)
    np.testing.assert_allclose(gate.target(), ENTRY - gate.rise * TOP_DOWN[:, 2])
    # fingers closing 4 mm per step: the target leads by lag_steps steps of that rate
    gate.update(P.n_detect + 1, 0.080, ENTRY)
    gate.update(P.n_detect + 2, 0.076, ENTRY)
    ahead = 0.076 - P.lag_steps * 0.004
    assert gate.rise == pytest.approx(gate.h_sup + P.clearance_m + TIP.swept(ahead))
    # bounded by the full advance plus the clearance
    gate.update(P.n_detect + 3, EMPTY, ENTRY)
    assert gate.rise == pytest.approx(gate.h_sup + P.clearance_m + TIP.max_advance)
    assert gate.rise < P.rise_cap_m and not gate.probing  # closed empty: exit allowed, no probe
    assert gate.exit_kind == "empty" and gate.exit_blocked(P.n_detect + 3, EMPTY, ENTRY) == (False, None)


def test_gate_tips_at_entry_height_after_a_small_drop_retreat():
    # the fingers dropped 1.7 mm (moved) and stopped with the tips 0.7 mm past their entry height: pinned
    gate = CloseMotionGate(OPEN, ENTRY, TOP_DOWN[:, 2], TIP)
    g = OPEN - 0.0017
    events = {n: e for n in range(P.n_detect + 1) if (e := gate.update(n, OPEN if n == 0 else g, ENTRY))}
    assert events == {P.n_detect: ("backoff",)} and gate.cause == "tips_at_entry_height" and gate.moved
    assert gate.h_sup == pytest.approx(-TIP.advance(g)) and -0.5 * P.clearance_m <= gate.h_sup < 0
    # moved and stopped: the probe starts at the next step and blocks the exit until it confirms
    assert gate.update(P.n_detect + 1, g, ENTRY) == ("probe",) and gate.probe_at == P.n_detect + 1
    assert gate.exit_blocked(P.n_detect + 1, g, ENTRY) == (True, None)


def test_gate_slow_creep_reports_relieved_and_probe_in_one_step():
    # an unmoved pin that then creeps 0.15 mm per step: the dg_move drop is reached with the last 5 gaps already flat,
    # so one update reports both events (update() returns a tuple)
    gate = CloseMotionGate(OPEN, ENTRY, TOP_DOWN[:, 2], TIP)
    trace = [OPEN] * (P.n_detect + 1) + [OPEN - 0.00015 * k for k in range(1, 12)]
    events = {n: e for n, g in enumerate(trace) if (e := gate.update(n, g, ENTRY))}
    n_drop = P.n_detect + 10  # cumulative drop 1.5 mm
    assert events == {P.n_detect: ("backoff",), n_drop: ("relieved", "probe")}
    assert gate.moved and gate.probe_at == n_drop


# ---------------------------------------------------------------- probe (pure gate, synthetic traces)
STEP = 0.0005 * (1 + 1e-9)  # 0.5 mm of measured rise per probe step (4 steps span probe_rise exactly)
PIN = [(OPEN, 0.0)] * (P.n_detect + 1)  # unmoved to n_detect: backoff at n = n_detect


def _stop(gap, rise=0.002, steps=5):
    """Fingers closed to `gap` after the backoff and stopped (5 flat readings) with the hand `rise` up: probe mode
    starts on the 5th reading."""
    return [(gap, rise)] * steps


def _run(trace, entry_gap=OPEN):
    """Feed a pure gate (top down at ENTRY) one (gap, rise) per step. Returns the gate, {n: events} and per-step state."""
    gate = CloseMotionGate(entry_gap, ENTRY, TOP_DOWN[:, 2], TIP, scope="open_command")
    events, states = {}, []
    for n, (gap, rise) in enumerate(trace):
        if ev := gate.update(n, gap, ENTRY + [0.0, 0.0, rise]):
            events[n] = ev
        states.append({"n": n, "probing": gate.probing, "confirmed": gate.confirmed, "rise": gate.probe_rise,
                       "drop": gate.probe_drop, "exit": gate.exit_kind, "target": gate.rise, "gap": gap, "r": rise,
                       "r_model": gate.r_model})
        if gate.failed:
            break
    return gate, events, states


def _full_windows(states):
    """Rejected qualifying windows (Rev 6.5: probe_rise is the window's rise up to its lag point)."""
    return [s for s in states if s["probing"] and not s["confirmed"] and s["exit"] is None and s["rise"] is not None
            and s["rise"] >= P.probe_rise_m]


def _rev63_window(states, i, probe_at):
    """Rev 6.3 reference on the same (gap, rise) trace: the shortest trailing window [k, i] from the probe start with
    >= probe_rise of measured rise, and its drop = window max minus the latest gap; None without such a window."""
    s = states[probe_at:i + 1]
    k = next((j for j in range(len(s) - 1, -1, -1) if s[-1]["r"] - s[j]["r"] >= P.probe_rise_m), None)
    return None if k is None else (probe_at + k, max(x["gap"] for x in s[k:]) - s[-1]["gap"])


def _rev63_first_confirm(states, probe_at):
    """Step at which Rev 6.3 would first confirm on the same trace (valid while the trace is the one Rev 6.3 sees: up
    to its own confirmation)."""
    return next((i for i in range(probe_at, len(states))
                 if (w := _rev63_window(states, i, probe_at)) is not None and w[1] < P.probe_drop_m), None)


@pytest.mark.parametrize("theta", [0.0, 20.0, 40.0, 60.0], ids=["flat", "20deg", "40deg", "60deg"])
@pytest.mark.parametrize("g_stop", [0.0830, 0.080, 0.060, 0.040, 0.030, 0.020])
def test_riding_traces_are_flagged_by_the_probe(theta, g_stop):
    """Tips stopped on a support (flat or rising inward at 20/40/60 deg) after the retreat. While the hand probes, the
    gap follows the spec's model (riding); no window confirms, every full window drops >= probe_drop, and the fingers
    end closed empty when the tips pass the advance peak."""
    probe = []
    for k in range(1, 15):
        d = _riding_drop(g_stop, theta, k * STEP)
        probe.append((EMPTY if d is None else g_stop - d, 0.002 + k * STEP))
    gate, events, states = _run(PIN + _stop(g_stop) + probe)
    assert events[P.n_detect + 1] == ("relieved",) and events[P.n_detect + 5] == ("probe",)
    assert not any(s["confirmed"] for s in states) and not gate.failed
    windows = _full_windows(states)
    assert all(s["drop"] >= P.probe_drop_m for s in windows)
    assert windows or gate.exit_kind == "empty"  # flat at <= 40 mm: the tips pass the advance peak within 2 mm
    if probe[-1][0] == EMPTY:
        assert gate.exit_kind == "empty" and gate.exit_blocked(len(states), EMPTY, ENTRY) == (False, None)
    else:
        assert gate.exit_kind is None and gate.exit_blocked(len(states), probe[-1][0], ENTRY) == (True, None)


def test_object_stop_with_a_flat_gap_is_confirmed_and_freezes_the_target():
    """Fingers stopped by an object: the gap stays within 0.3 mm (jitter) while the hand probes; confirmed at the first
    window that rose probe_rise lag_steps steps before its end (Rev 6.5 (a): 4 probe steps of rise, then lag_steps more;
    Rev 6.3 confirmed at the 4th), the target freezes at the measured rise and the exit is allowed."""
    jitter = [0.0, 0.0003, -0.0002, 0.0001, 0.0003, 0.0]
    probe = [(0.040 + jitter[k % 6], 0.002 + k * STEP) for k in range(1, 10)]
    gate, events, states = _run(PIN + _stop(0.040) + probe)
    probe_at, lag = P.n_detect + 5, P.lag_steps
    assert _rev63_first_confirm(states, probe_at) == probe_at + 4  # the Rev 6.3 window on the same trace
    first = next(s for s in states if s["confirmed"])
    assert first["n"] == probe_at + 4 + lag and first["rise"] == pytest.approx(4 * STEP)
    assert first["drop"] == pytest.approx(0.0002) and first["exit"] == "object_stop"
    assert gate.rise == pytest.approx(0.002 + (4 + lag) * STEP)  # frozen at the confirmation's measured rise
    assert gate.exit_blocked(len(states), 0.040, ENTRY + [0, 0, gate.rise]) == (False, None)
    d = gate.describe()
    assert d["confirmed"] and d["exit_kind"] == "object_stop" and d["probe_at"] == probe_at
    assert d["probe_rise_mm"] == pytest.approx(2.0, abs=0.01) and d["probe_drop_mm"] < 1.5 and d["scope"] == "open_command"
    assert d["probe_window_n"] == [probe_at, probe_at + 4 + lag]
    assert d["probe_rise_full_mm"] == pytest.approx(1e3 * (4 + lag) * STEP, abs=0.01)
    assert d["confirm_gap_mm"] == pytest.approx(40.0 + 1e3 * jitter[(4 + lag) % 6], abs=0.01)
    assert d["withdrawals"] == 0 and d["withdrawn_dir"] is None and d["withdrawn_gap_mm"] is None
    # until the window has run lag_steps past its 2 mm the exit stays blocked and the target is
    # max(r_model, r + retreat_lead); a window with its 2 mm at the latest reading reports < probe_rise
    for before in states[probe_at:probe_at + 4 + lag]:
        assert not before["confirmed"] and before["exit"] is None and before["rise"] < P.probe_rise_m
        assert before["target"] == pytest.approx(max(before["r_model"], before["r"] + P.retreat_lead_m))


@pytest.mark.parametrize("rate, confirmed", [(0.44, False), (0.42, True)])
def test_slip_that_drops_probe_drop_over_probe_rise_is_not_confirmed(rate, confirmed):
    """A grasp that slips while the hand rises (gap drop per mm of rise = rate). Rev 6.5: the window runs lag_steps
    steps (1.5 mm of rise here) past its 2 mm and its drop is cumulative, so the slip is judged over 3.5 mm of rise:
    1.54 mm is not an object stop, 1.47 mm is. (Rev 6.3 judged 2 mm: it confirmed slips up to 0.75 mm per mm.)"""
    probe = [(0.040 - rate * k * STEP, 0.002 + k * STEP) for k in range(1, 10)]
    gate, events, states = _run(PIN + _stop(0.040) + probe)
    assert any(s["confirmed"] for s in states) is confirmed
    assert _rev63_first_confirm(states, P.n_detect + 5) == P.n_detect + 5 + 4  # Rev 6.3: both rates confirmed
    windows = _full_windows(states)
    span = (4 + P.lag_steps) * STEP
    if not confirmed:
        assert len(windows) == 9 - 4 - P.lag_steps + 1
        assert all(s["drop"] == pytest.approx(rate * span, abs=1e-6) and s["drop"] >= P.probe_drop_m for s in windows)
    else:
        assert not windows and gate.probe_drop == pytest.approx(rate * span, abs=1e-6)
        assert gate.probe_drop < P.probe_drop_m and gate.confirmed


def test_confirmation_is_withdrawn_when_the_gap_drops_before_the_exit():
    """Confirmed, then (hand frozen) the gap drops probe_drop below its confirmed value: withdrawn as in Rev 6.3 (now
    with a "withdrawn" event, direction "close"); the probe resumes rising and must confirm again over a new 2 mm of
    rise, plus lag_steps (Rev 6.5 (a)), with windows starting at the withdrawal."""
    lag = P.lag_steps
    r_conf = 0.002 + (4 + lag) * STEP
    probe = [(0.040, 0.002 + k * STEP) for k in range(1, 5 + lag)]    # confirmed at the (4 + lag)th step
    slip = [(0.0392, r_conf), (0.0384, r_conf)]                          # 1.6 mm below the confirmed gap
    again = [(0.0384, r_conf + k * STEP) for k in range(1, 6 + lag)]
    gate, events, states = _run(PIN + _stop(0.040) + probe + slip + again)
    n_conf = P.n_detect + 5 + 4 + lag
    assert states[n_conf]["confirmed"] and states[n_conf + 1]["confirmed"] and n_conf + 1 not in events
    resumed = states[n_conf + 2]
    assert not resumed["confirmed"] and resumed["exit"] is None and events[n_conf + 2] == ("withdrawn",)
    assert resumed["target"] == pytest.approx(max(resumed["r_model"], r_conf + P.retreat_lead_m))
    assert resumed["rise"] == 0.0 and resumed["drop"] == 0.0  # the new probe's windows start at the withdrawal
    reconf = next(s for s in states[n_conf + 2:] if s["confirmed"])
    assert reconf["n"] == n_conf + 2 + 4 + lag and gate.confirmed and not gate.failed
    d = gate.describe()
    assert (d["withdrawals"], d["withdrawn_dir"], d["withdrawn_gap_mm"]) == (1, "close", 40.0)
    assert d["probe_window_n"] == [n_conf + 2, n_conf + 2 + 4 + lag] and d["confirm_gap_mm"] == 38.4


# ---------------------------------------------------------------- Rev 6.5 probe fixes (a) lag, (b) cumulative, (c) re-check
def _mm_trace(gaps_mm, rises_mm):
    return [(1e-3 * g, 1e-3 * r) for g, r in zip(gaps_mm, rises_mm)]


def test_jugs_like_lagged_drop_is_no_longer_confirmed():
    """M1 Jugs 1143 shape (diag_f0/replay_jugs_1143.txt n15-n18, then the hand keeps rising): the gap falls 0.69 and
    0.65 mm over the first 2.09 mm of probe rise, which Rev 6.3 confirmed (window max - now 1.34 mm); the fingers trail
    the hand by lag_steps, and one step later the drop from the window start is 1.88 mm. Rev 6.5 (a) waits lag_steps
    past the 2 mm: the first qualifying window, [p, p + 5], drops 2.43 mm and is rejected, and so is every later one."""
    stop = _stop(0.06203, rise=0.01032)
    probe = _mm_trace([61.34, 60.69, 60.15, 59.83, 59.60, 59.30, 59.00, 58.70, 58.40, 58.10],
                      [11.23, 12.41, 13.01, 13.61, 14.21, 14.81, 15.41, 16.01, 16.61, 17.21])
    gate, events, states = _run(PIN + stop + probe)
    p = P.n_detect + 5
    assert events[p] == ("probe",)
    k63, drop63 = _rev63_window(states, p + 2, p)
    assert (k63, round(1e3 * drop63, 2)) == (p, 1.34) and _rev63_first_confirm(states, p) == p + 2
    assert not states[p + 2]["confirmed"] and states[p + 2]["rise"] == 0.0  # its 2 mm is at the latest reading
    assert 1e3 * (0.06203 - states[p + 3]["gap"]) == pytest.approx(1.88)  # one step after Rev 6.3's confirmation
    first = _full_windows(states)[0]
    assert first["n"] == p + 2 + P.lag_steps and first["rise"] == pytest.approx(0.00209)
    assert first["drop"] == pytest.approx(0.00243) and gate.describe()["probe_window_n"] == [p + 3, p + 10]
    assert not any(s["confirmed"] for s in states) and not gate.failed and gate.exit_kind is None
    assert all(s["drop"] >= P.probe_drop_m for s in _full_windows(states))


# TakeMugs 1841 shape (diag_f0/replay_takemugs_1841.txt n23-n37): probe start at 35.59 mm, a 1.79 mm fall in the first
# step, a 0.59 mm rebound at p + 4, then (hand parked after the confirmation) the gap rises to 37.3 mm.
TM_GAPS = [33.80, 33.70, 32.98, 33.57, 34.27, 35.07, 35.56, 35.96, 36.25, 36.73, 36.89, 37.05, 37.12]
TM_RISES = [16.16, 17.11, 17.88, 18.46, 18.90, 19.25, 19.50, 19.51, 19.52, 19.53, 19.54, 19.55, 19.56]


def test_takemugs_like_fall_before_the_window_and_rebound():
    """Rev 6.3 confirmed at p + 4 on window [p + 1, p + 4] (rise 2.30 mm, max - now 0.23 mm): the 1.79 mm fall sat one
    step before the window and the 0.59 mm rebound was credited. Rev 6.5: no window qualifies before p + 6 (a); the first
    one, [p, p + 6], contains the fall and is rejected on its cumulative drop (b) 2.61 mm, though its max - now (0.52 mm)
    would have passed; the next, [p + 1, p + 7], drops 0.82 mm from its start and is confirmed, 3 steps after Rev 6.3."""
    stop = _stop(0.03559, rise=0.01514)
    gate, events, states = _run(PIN + stop + _mm_trace(TM_GAPS[:7], TM_RISES[:7]))
    p = P.n_detect + 5
    k63, drop63 = _rev63_window(states, p + 4, p)
    assert (k63, round(1e3 * drop63, 2)) == (p + 1, 0.23) and _rev63_first_confirm(states, p) == p + 4
    assert not any(s["confirmed"] for s in states[:p + 7]) and all(s["rise"] < P.probe_rise_m for s in states[p:p + 6])
    (rejected,) = _full_windows(states)
    assert rejected["n"] == p + 6 and rejected["drop"] == pytest.approx(0.00261) and rejected["rise"] == pytest.approx(0.00274)
    # the Rev 6.3 statistic (window max - latest gap) of the same window [p, p + 6]
    assert max(s["gap"] for s in states[p:p + 7]) - states[p + 6]["gap"] == pytest.approx(0.00052)
    conf = states[p + 7]
    assert conf["confirmed"] and conf["drop"] == pytest.approx(0.00082) and conf["rise"] == pytest.approx(0.00230)
    assert gate.describe()["probe_window_n"] == [p + 1, p + 7] and gate.rise == pytest.approx(0.01950)


def test_gap_opening_after_the_confirmation_is_withdrawn_then_pinned_at_the_cap():
    """(c) The TakeMugs-like close of the previous test, confirmed at p + 7 (gap 35.56 mm, target frozen at 19.50 mm).
    With the hand parked the gap rises: 37.05 mm (+1.49) keeps the confirmation, 37.12 mm (+1.56) withdraws it
    (Rev 6.3 never re-checked an opening). The probe resumes from that step with the target clamped at rise_cap; the
    hand cannot rise another probe_rise there, so the close fails pinned n_relief clamped steps later."""
    after = _mm_trace([37.20, 37.25] + [37.28] * 12, [19.80, 19.95] + [20.0] * 12)
    gate, events, states = _run(PIN + _stop(0.03559, rise=0.01514) + _mm_trace(TM_GAPS, TM_RISES) + after)
    p = P.n_detect + 5
    w = p + 13
    assert all(s["confirmed"] and s["exit"] == "object_stop" for s in states[p + 7:w])
    assert states[w - 1]["gap"] - states[p + 7]["gap"] == pytest.approx(0.00149)
    assert events[w] == ("withdrawn",) and not states[w]["confirmed"] and states[w]["exit"] is None
    assert (gate.withdrawals, gate.withdrawn_dir, gate.withdrawn_gap) == (1, "open", pytest.approx(0.03556))
    assert states[w]["target"] == pytest.approx(P.rise_cap_m)  # unfrozen: max(r_model, r + lead) clamped at the cap
    assert gate.failed and gate.fail_cause == "pinned" and max(events) == w + P.n_relief - 1
    assert events[max(events)] == ("fail",) and not any(s["confirmed"] for s in states[w:])
    # Rev 6.3 had confirmed at p + 4 at 33.57 mm and withdrew only on a fall to <= 32.07 mm: none follows
    assert min(s["gap"] for s in states[p + 4:]) > 0.03357 - P.probe_drop_m


@pytest.mark.parametrize("change, withdrawn", [(0.0014, False), (0.0015, True)])
def test_re_check_after_the_confirmation_in_both_directions(change, withdrawn):
    """(c) A clean object stop, confirmed; then, with the hand parked, the gap moves by `change` up, or down (Rev 6.3's
    withdrawal, unchanged): >= probe_drop either way withdraws, and the gate reports the direction."""
    lag = P.lag_steps
    probe = [(0.040, 0.002 + k * STEP) for k in range(1, 5 + lag)]
    r_conf = probe[-1][1]
    for sign, direction in ((+1, "open"), (-1, "close")):
        g = 0.040 + change if sign > 0 else 0.040 - change
        gate, events, states = _run(PIN + _stop(0.040) + probe + [(0.040 + sign * 0.0005, r_conf), (g, r_conf)])
        n = len(states) - 1
        assert states[n - 2]["confirmed"] and states[n - 1]["confirmed"]
        assert states[n]["confirmed"] is not withdrawn and (events.get(n) == ("withdrawn",)) is withdrawn
        assert (gate.withdrawals, gate.withdrawn_dir) == ((1, direction) if withdrawn else (0, None))


def test_closed_empty_allows_the_exit_at_once():
    """Riding tips slide off the support: the fingers close to the stop; the exit is allowed at once (no probe window
    needed) and the probe target freezes."""
    probe = [(0.080 - 0.003 * k, 0.002 + k * STEP) for k in range(1, 3)] + [(EMPTY, 0.002 + 3 * STEP)] * 3
    gate, events, states = _run(PIN + _stop(0.080) + probe)
    assert not any(s["confirmed"] for s in states) and gate.exit_kind == "empty"
    assert gate.exit_blocked(len(states), EMPTY, ENTRY) == (False, None)
    assert gate.rise == pytest.approx(0.002 + 3 * STEP) and not gate.failed
    assert EMPTY_GAP_M == 0.002


def test_cap_fails_pinned():
    """The probe never confirms (riding at 1.6 mm per 2 mm) and the hand reaches rise_cap: n_relief steps with the target
    clamped there end in fail('pinned'); the target never exceeds the cap."""
    trace, r = [], 0.002
    for _ in range(40):
        r = min(P.rise_cap_m, r + 0.0015)
        trace.append((0.080 - 0.8 * (r - 0.002), r))  # riding: the gap follows the rise, and stops with it
    gate, events, states = _run(PIN + _stop(0.080) + trace)
    assert gate.failed and gate.fail_cause == "pinned" and not any(s["confirmed"] for s in states)
    assert max(s["target"] for s in states) <= P.rise_cap_m + 1e-12
    clamped_from = next(s["n"] for s in states if s["probing"] and s["target"] == pytest.approx(P.rise_cap_m))
    assert max(events) == clamped_from + P.n_relief - 1 and events[max(events)] == ("fail",)


@pytest.mark.parametrize("per_step", [0.0, 0.00019])
def test_hand_held_down_fails_no_rise(per_step):
    """In probe mode the hand rises < probe_rise over n_relief steps (held down or blocked): fail('no_rise')."""
    probe = [(0.060 - 0.002 * k * (per_step > 0), 0.002 + k * per_step) for k in range(1, 20)]
    gate, events, states = _run(PIN + _stop(0.060) + probe)
    probe_at = P.n_detect + 5
    assert gate.failed and gate.fail_cause == "no_rise" and max(events) == probe_at + P.n_relief
    assert not any(s["confirmed"] for s in states)


def test_c5_like_trace_confirms_an_object_stop_below_the_old_bar():
    """Bagels C5 (smoke_diag/f0_bagels §9, shape only): pinned unmoved (h_sup 0.84 mm), the retreat frees the fingers,
    they close freely past the support (tips 6-12 mm below the entry height) onto the ring at ~30 mm and stop; the
    loaded hand rises slowly. Rev 6.2 needed h_tip >= h_sup + c/2 and failed 'pinned'; Rev 6.3 confirms the object
    stop with the tips still below that bar."""
    h_sup = 0.00084
    pin = [(OPEN, h_sup * n / P.n_detect) for n in range(P.n_detect + 1)]
    gaps = [0.0836, 0.0780, 0.0604, 0.0413, 0.0381, 0.0320, 0.0305] + [0.02995] * 14
    rises = [0.0016, 0.0031, 0.0046, 0.0061, 0.0076, 0.0080] + [0.0080 + 0.00037 * k for k in range(1, 16)]
    gate, events, states = _run(pin + list(zip(gaps, rises)))
    assert events[P.n_detect] == ("backoff",) and gate.cause == "unmoved" and gate.h_sup == pytest.approx(h_sup)
    assert ("probe",) in events.values() and not gate.failed and gate.confirmed and gate.exit_kind == "object_stop"
    conf = next(s for s in states if s["confirmed"])
    assert conf["drop"] < P.probe_drop_m and conf["rise"] >= P.probe_rise_m
    h_tip = gate.tip_height(0.02995, ENTRY + [0.0, 0.0, rises[conf["n"] - len(pin)]])
    assert h_tip < gate.h_sup + 0.5 * P.clearance_m  # Rev 6.2's release bar was not reached
