"""One certified trajectory follower, settling and checked brake for native drives."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .motion import path_distance
from .steps import HARD_LIMIT_MARGIN, ArmReview, hardware_fault

BRAKE_ACCEL = 4.0
STOP_SPEED = .05  # rad/s


@dataclass
class ExecResult:
    status: str                 # done | contact | tracking | dropped | stopped
    steps: int = 0
    info: dict = field(default_factory=dict)
    measured_q: np.ndarray | None = field(default=None, repr=False)  # encoder poses up to the trigger, internal only


class TimedExecutor:
    # Some drives report an instantaneous substep rate even when successive
    # encoder positions are stationary under load. Disabled without calibration.
    loaded_settle_speed = None

    def __init__(self, robot, rm, log=None):
        self.robot = robot
        self.on_trajectory = None
        self.rm = rm
        self.log = log or (lambda *a, **k: None)

    def run_timed(self, timed, cm, grip=None, finger=0.04, guard=None, detector=None, drop_check=None, settle=True,
                  max_extra=40, settle_tol=0.015, window=1):
        """Compile and check the terminal sample, every intervening interval and any settling tick."""
        from scipy.spatial.transform import Rotation

        rb = self.robot
        if self.on_trajectory is not None:
            self.on_trajectory(rb, timed)
        gate = self._gate(cm)
        t, P, Q, tube = timed.t, timed.p, timed.q, timed.tube
        last = len(t) - 1
        F0 = None if getattr(rb, "sensorless", False) else rb.wrench()[0]
        first = rb.steps + 1
        info = {"first_step": first, "ratio_max": 0.0, "err_max": 0.0}
        grip = getattr(rb, "grip_cmd", -1.) if grip is None else grip
        measured = [np.array(rb.q(), copy=True)]

        def finish(status):
            info.update(last_step=rb.steps, duration=float(t[-1]))
            if hardware_fault(rb) is None:
                info["final_err"] = round(float(np.linalg.norm(rb.eef_pose()[1] - P[-1])), 4)
            return ExecResult(status, rb.steps - first + 1, info, np.asarray(measured))

        def tick(phase, k, k1, command):
            def checked(q, predicted):
                # Only the StepGuard that just accepted this exact sample can
                # authorize its individual F9 departure joints. Brakes never inherit it.
                if getattr(guard, "pin", None) is not None:
                    joints = guard.f9_preview_waived if predicted else guard.f9_waived
                    if joints:
                        return ArmReview.checked(rb, phase, q, predicted=predicted, joints=joints)

            settling = phase == "settle"
            path = P[max(k1 - window, 0):k1 + window + 1]

            def pre(predicted):
                if predicted_path is not None:
                    if hit := self._review_rollout(guard, k, predicted_path, velocity):
                        return "guard_stop", hit
                if guard is not None:
                    preview = getattr(guard, "preview", None)
                    index = k
                    if settling and preview is not None:
                        # A correction can leave the last certified tube, even
                        # when both endpoints are inside. In that case use the
                        # physical zone floors without plan-window relief and
                        # review each native substep before sending the command.
                        rollout = predicted_path if predicted_path is not None else predicted[None]
                        _, sites = self.rm.site_pose(self.rm.full_q(rollout))
                        if (np.linalg.norm(rb.eef_pose()[1] - P[-1]) > tube[-1]
                                or np.any(np.linalg.norm(sites - P[-1], axis=1) > tube[-1])):
                            index = None
                            info["settle_geometry_checks"] = info.get("settle_geometry_checks", 0) + 1
                            for q in rollout[:-1]:
                                hit = preview(np.r_[q, rb.q()[7:]], index)
                                if hit is not None:
                                    return "guard_stop", hit
                                issue = gate._arm_check(phase, q, predicted=True, review=checked(q, True))
                                if issue is not None:
                                    return issue
                    sweep = getattr(guard, "preview_fingers", None)
                    if sweep is not None:
                        if hit := sweep(rb.q(), predicted, grip, index, path=predicted_path):
                            return "guard_stop", hit
                    if preview is not None:
                        hit = preview(np.r_[predicted, rb.q()[7:]], index)
                    elif getattr(guard, "index_aware", False) or not hasattr(cm, "command_trace"):
                        # A measurement-only detector must never consume a fictitious reading.
                        hit = None
                    else:
                        hit = guard.check(predicted)
                    if hit is not None:
                        return "guard_stop", hit
                    if preview is not None:
                        return checked(predicted, True)

            def post():
                measured.append(np.array(rb.q(), copy=True))
                review = getattr(guard, "check_open_hold", None)
                missed = review(measured[-1]) if review is not None else None
                if missed:
                    carry = missed.get("reason") == "carry_hold_prediction_missed"
                    info["carry_hold_missed" if carry else "open_hold_missed"] = True
                index = k
                if settling:
                    err = float(np.linalg.norm(rb.eef_pose()[1] - P[-1]))
                    info["settle_err_max"] = max(info.get("settle_err_max", 0.), err)
                    if err > tube[-1]:
                        index = None
                else:
                    err = path_distance(rb.eef_pose()[1], path)
                    info["ratio_max"] = max(info["ratio_max"], err / tube[k1])
                    info["err_max"] = max(info["err_max"], err)
                    info["tracking_err"] = round(err, 4)
                    if err > tube[k1]:
                        if detector is not None:
                            detector(rb, None if F0 is None else rb.wrench()[0], F0, rb.steps - first + 1)
                        return "tube_exit", {"tracking_err": err}
                if guard is not None:
                    hit = guard.check(rb.q(), index) if getattr(guard, "index_aware", False) else guard.check(rb.q())
                    if hit is not None:
                        return "guard_stop", hit
                if detector is not None:
                    F = None if F0 is None else rb.wrench()[0]
                    if detector(rb, F, F0, rb.steps - first + 1):
                        return "contact", {"force": [] if F is None else (F - F0).tolist()}
                if drop_check is not None:
                    try:
                        if drop_check(rb):
                            return "dropped", {}
                    except self.stage_failure as exc:
                        return exc.reason, exc.info
                if missed:
                    return "guard_stop", missed
                return checked(measured[-1], False)

            predicted_path, velocity = self._trajectory_preview(cm, command)
            result = gate.commit_one(command, phase, q_pred=None if predicted_path is None else predicted_path[-1],
                                     pre=pre, post=post)
            if result.ok:
                return None
            info.update(step=k1, tube=round(float(tube[k1]), 4))
            info.update(result.detail)
            info["stop_q"] = measured[-1].tolist()
            info.update(self._stop(cm, guard))
            return finish(result.reason)

        if last:
            dt = t[1] - t[0]
            rot = Rotation.from_matrix(timed.R)
            rel = (rot[1:] * rot[:-1].inv()).as_rotvec()
            Rm = Rotation.from_rotvec(.5 * rel) * rot[:-1]
            Pm = .5 * (P[1:] + P[:-1])
            V = np.c_[np.diff(P, axis=0), rel] / dt
            Qp = np.r_[Q[:1], Q, Q[-1:]]
            accel = np.diff(Qp, n=2, axis=0) / dt**2
            for k in range(last):
                qdd = .5 * (accel[k] + accel[k + 1])
                command = self._waypoint(gate, cm, grip, Q[k], Q[k + 1], dt, qdd, Rm[k].as_matrix(), Pm[k], V[k])
                failed = tick("trajectory", k, k+1, command)
                if failed is not None:
                    return failed
            failed = tick("trajectory", last, last, self._goal(gate, timed.R[-1], P[-1], Q[-1], grip))
            if failed is not None:
                return failed
        if settle:
            stable = 0
            # Check the measured result after the final allowed correction as well.
            for extra in range(max_extra + 1):
                e = np.linalg.norm(rb.eef_pose()[1] - P[-1])
                speed = float(np.abs(rb.joint_vel()[:7]).max())
                slow = speed < STOP_SPEED
                stable = stable + 1 if e < settle_tol and slow else 0
                if (e < .004 and slow) or stable >= 3:
                    break
                if (self.loaded_settle_speed is not None and grip > 0 and extra >= 3
                        and speed < self.loaded_settle_speed and e < settle_tol
                        and self._steady_endpoint(measured, timed, settle_tol)):
                    info.update(settle_basis="encoder_window", settle_speed_rad_s=speed)
                    break
                if extra == max_extra:
                    info["settled"] = False
                    info.update(self._stop(cm, guard))
                    return finish("settle_timeout")
                failed = tick("settle", last, last, self._goal(gate, timed.R[-1], P[-1], Q[-1], grip))
                if failed is not None:
                    return failed
            info["settled"] = True
        return finish("done")

    def _steady_endpoint(self, measured, timed, tolerance):
        """Require a quiet arm and a near-target grip site over three checked intervals."""
        from reham.geometry import rot_err

        recent = np.asarray(measured[-4:])
        if not np.max(np.ptp(recent[:, :7], axis=0)) < .004:
            return False
        R, p = self.rm.site_pose(recent)
        return (np.linalg.norm(np.ptp(p, axis=0)) < .0015
                and np.linalg.norm(p - timed.p[-1], axis=1).max() < min(tolerance, .010)
                and all(np.linalg.norm(rot_err(timed.R[-1], r)) < .06 for r in R))

    @staticmethod
    def _joint_gaps(Q, limits):
        return np.minimum(Q - limits[:, 0], limits[:, 1] - Q)

    @staticmethod
    def _stop_reserve(q, v, limits):
        low = q - limits[:, 0] - np.minimum(v, 0.)**2 / (2 * BRAKE_ACCEL)
        high = limits[:, 1] - q - np.maximum(v, 0.)**2 / (2 * BRAKE_ACCEL)
        return np.minimum(low, high)

    def _review_rollout(self, guard, k, path, velocity):
        """Review all native substeps, even when one joint starts pinned.

        Each departure waiver requires the guard's exact position, measured
        drive and self-distance proof for that sample. Previewing intermediate
        samples never consumes a grace tick or changes measured pin state.
        """
        if not np.isfinite(path).all() or not np.isfinite(velocity).all():
            return {"group": "joint_limit", "reason": "invalid_rollout"}
        limits = self.rm.limits[:7]
        gap = self._joint_gaps(path, limits)
        reserve = self._stop_reserve(path[-1], velocity[-1], limits)
        floor = np.full(7, HARD_LIMIT_MARGIN)
        for i in np.flatnonzero((gap < HARD_LIMIT_MARGIN).any(axis=1)):
            blocked = gap[i] < HARD_LIMIT_MARGIN
            if getattr(guard, "pin", None) is not None:
                hit = guard.preview(np.r_[path[i], self.robot.q()[7:]], k)
                if hit is not None:
                    return hit
                approved = list(guard.f9_preview_waived)
                if i == len(path) - 1:
                    floor[approved] = guard.f9_floor[approved]
                hard = getattr(self.robot, "hard_limits", None)
                for j in approved:
                    blocked[j] = hard is not None and not (hard[j, 0] <= path[i, j] <= hard[j, 1])
            if blocked.any():
                return {"group": "joint_limit", "min_gap_rad": float(gap[i, blocked].min())}
        if (reserve < floor).any():
            return {"group": "joint_limit", "reason": "braking_distance"}

    def _stop(self, cm=None, guard=None):
        """Hold the interrupted pose. Never advance the host on a refused hold.

        Reuse the native actuator rollout for the fixed measured target. In
        lockstep, a refusal leaves the simulator at the last acknowledged
        observation for the next decision. Only report a stop at measured rest.
        """
        rb = self.robot
        start = rb.steps

        def report(state, **details):
            return dict(brake_state=state, brake_ticks=rb.steps - start, **details)

        if fault := hardware_fault(rb):
            return report(fault)
        cm = cm if cm is not None else self._controller()
        gate = self._gate(cm)
        limits = self.rm.limits[:7]
        q_hold = rb.q()[:7].copy()
        R, p = (np.array(v, copy=True) for v in rb.eef_pose())
        grip = getattr(rb, "grip_cmd", -1.)
        reference = guard.brake_reference(rb.q()) if hasattr(guard, "brake_reference") else None

        def scene_issue(q):
            if guard is None:
                return None
            if reference is not None:
                hit = guard.check(q, brake_reference=reference)
            elif getattr(guard, "index_aware", False):
                hit = guard.check(q, None)
            else:
                hit = guard.check(q)
            if hit is not None:
                return "guard_stop", hit

        def pre(predicted):
            if path is not None:
                if hit := self._review_rollout(None, None, path, velocity):
                    return "guard_stop", hit
                for sample in path[1:-1]:
                    if issue := gate._arm_check("brake", sample, predicted=True) or scene_issue(sample):
                        return issue
            if issue := scene_issue(predicted):
                return issue
            if hasattr(guard, "preview_fingers"):
                hit = guard.preview_fingers(q, predicted, grip, path=path, brake_reference=reference)
                if hit:
                    return "guard_stop", hit
            elif guard is None and hasattr(gate.motion, "_contact_checker") and hasattr(rb, "finger_bounds"):
                from .finger import check_sweep, static_fingers
                checker = gate.motion._contact_checker()
                if checker is None:
                    return "guard_stop", {"group": "finger", "reason": "missing_scene_clearance"}

                def check(volume, dt):
                    return static_fingers(checker, *volume[1:])

                if hit := check_sweep(self.rm, rb, q, predicted, grip, cm.dt, check):
                    return "guard_stop", hit

        # At rest a new command is unnecessary, especially for a zero-tick
        # refusal. Otherwise check every tick through convergence.
        while True:
            q, v = rb.q(), rb.joint_vel()[:7]
            speed = float(np.max(np.abs(v)))
            if speed < STOP_SPEED and self._stop_reserve(q[:7], v, limits).min() >= HARD_LIMIT_MARGIN:
                gate.mark_stopped()
                return report("stopped", stop_speed_rad_s=speed)
            if rb.steps - start == 10:
                return report("interrupted", hold_reason="settle_timeout", stop_speed_rad_s=speed)
            cmd = self._goal(gate, R, p, q_hold, grip)
            path, velocity = self._trajectory_preview(cm, cmd)
            tick = gate.commit_one(cmd, "brake", q_pred=None if path is None else path[-1],
                                   pre=pre, post=lambda: scene_issue(rb.q()),
                                   wait_session=start if guard is None else None)
            if not tick.ok:
                return report(hardware_fault(rb) or "interrupted", hold_reason=tick.reason, hold_detail=tick.detail)
