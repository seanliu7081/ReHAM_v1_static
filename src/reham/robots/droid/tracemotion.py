"""Joint-drive geometry, contact evidence and execution diagnostics."""
from __future__ import annotations

import numpy as np
from reham.execution.self_guard import _m5, switch_log, switch_safe

from reham.execution.trace import TraceGeometry, TraceSession
from . import config
from reham.execution.trace_arm import make_arm_check, make_ik_check
from reham.execution.trace_body import hand_spheres, payload_spheres
from .exceptions import EpisodeStopped, StageFailure
from .levels import LADDER, LIMITS, LIMITS_HOLDING, safety_terms
from .self_clearance import trace_limits
from .tactile import MeasuredRobotSweep


F7_TRANSIT_CAP_M = .02


def _robot_steps(h):
    """Control steps the executor's robot has taken (run_timed counts the same), or None for a robot without a count."""
    robot = getattr(getattr(h, "ex", None), "robot", None)
    if robot is None:
        robot = getattr(h, "rb", None)
    steps = getattr(robot, "steps", None)
    return None if steps is None else int(steps)


class TraceMotion(TraceSession):
    @staticmethod
    def robot_geometry():
        return TraceGeometry(LADDER, trace_limits(LIMITS), trace_limits(LIMITS_HOLDING),
                             hand_spheres, payload_spheres, make_arm_check, make_ik_check,
                             safety_terms, StageFailure, measured_sweep=MeasuredRobotSweep)

    def record_flight(self, req, resp, finger, result, error):
        switch_safe(self.h, self._f7_transit_log, req, resp, finger, result, error)

    def _f7_transit_log(self, req, resp, finger, result, exc):
        """v9 F7 (PLAN 1.6, F7_DESIGN 2.5): v9_f7_transit for every executed transit, including the ones that raised
        (status "raised:<reason or type>"): d12 minimum and end of the certified path (resp.timed.q with the transit's
        finger), the measured end (rb.q()) and the minimum over the encoder poses up to a stop (result.measured_q). All
        four capped at F7_TRANSIT_CAP_M. Robot model and joint encoders only."""
        from .self_escape import guard_of
        h = self.h
        sg = guard_of(h)
        T = getattr(resp, "timed", None)
        planned_min = planned_end = measured_min = None
        if T is not None and len(T.q):
            d, _ = sg.distance_many(h.rm.full_q(np.asarray(T.q, dtype=float), finger), cap=F7_TRANSIT_CAP_M)
            planned_min, planned_end = float(d.min()), float(d[-1])
        measured_end = float(sg.distance(h.rb.q(), cap=F7_TRANSIT_CAP_M).d)
        mq = getattr(result, "measured_q", None)
        if mq is not None and len(mq):
            dm, _ = sg.distance_many(np.asarray(mq, dtype=float), cap=F7_TRANSIT_CAP_M)
            measured_min = float(dm.min())
        if exc is None:
            status = str(result.status)
        else:
            status = "raised:" + str(getattr(exc, "reason", None) or type(exc).__name__)
        switch_log(h, "v9_f7_transit", decision="info", request_id=getattr(req, "request_id", None), status=status,
                   planned_min_d=_m5(planned_min), planned_end_d=_m5(planned_end), measured_end_d=_m5(measured_end),
                   measured_min_d=_m5(measured_min))

    def record_interruption(self, req, guard, first, error):
        if isinstance(error, (StageFailure, EpisodeStopped)):
            if first is not None:
                self._log_unreturned(req, first, error)
            self.record_execution(req, guard, first, "episode_end" if isinstance(error, EpisodeStopped)
                                  else error.reason)

    def record_execution(self, req, guard, first, status):
        if getattr(guard, "align", None) is not None:
                switch_safe(self.h, self._log_f8, req, guard, first, status)

    def record_plan(self, req, resp, snap, arm, ik):
        switch_safe(self.h, self._f7_trace_log, req, resp, snap, arm, ik)
        switch_safe(self.h, self._f8_plan_log, req, resp, arm)

    def _f7_trace_log(self, req, resp, snap, arm, ik):
        """v9 F7 self_collision_escape (PLAN step 1 events; F7_DESIGN 2.5, 2.7), after the trace_result log:
        - v9_f7_trace when the request's arm checks refused a path by the self term, used the start relief, started
          with d12 < zone_m, had an IK answer reordered (req.meta["f7_ik"]), or was rerouted. `rerouted`: certified
          after a changed IK answer or a refusal on this snapshot. certified_min_d / certified_end_d: d12 of the certified rollout (capped at
          trace_cap_m), from the request's last arm call (TRACE returns on the first certificate). f7_s: the
          F7 self-term time of the request (s, SI per PLAN 1.7; timing-dependent, dropped by byte comparisons).
        - v9_f7_relieved (kind trace_start) when the request certified on a rollout that used the start relief
          (v8_would_stop false: v8's arm check has no self term).
        Robot model and the request's own answers only (no simulator state)."""
        st = getattr(arm, "f7_stats", None)
        if st is None:
            return
        h, P7 = self.h, config.P_SELF_COLLISION_ESCAPE
        n_ik = len(req.meta.get("f7_ik") or ())
        seen = getattr(self, "_f7_pass", None)
        if seen is None or seen["snap"] is not snap:     # a new pass of move() plans on a new snapshot
            seen = self._f7_pass = {"snap": snap, "changed": 0}
        prior = seen["changed"]
        seen["changed"] += st["refused"] + n_ik
        certified = resp.result == "certified"
        last = st["last"] if certified and st["last"] is not None and st["last"]["ok"] else None
        rerouted = bool(certified and (st["refused"] or n_ik or prior))
        ms = st["ms"] + (getattr(ik, "f7_stats", None) or {}).get("ms", 0.0)
        if st["refused"] or st["relieved"] or st["start_d"] < P7.zone_m or n_ik or rerouted:
            decision = "escalated" if rerouted else "stopped" if st["refused"] and not certified else "info"
            switch_log(h, "v9_f7_trace", decision=decision, id=req.request_id, request_id=req.request_id,
                       mode=req.mode, result=resp.result, start_d=_m5(st["start_d"]),
                       start_fine=_m5(st["start_fine"]), calls=st["calls"], refused=st["refused"],
                       relieved=st["relieved"], ik_reordered=n_ik, prior_changed=prior, rerouted=rerouted,
                       certified_min_d=_m5(last["min_d"]) if last else None,
                       certified_end_d=_m5(last["end_d"]) if last else None, f7_s=round(1e-3 * ms, 4))
        if last is not None and last["relief_samples"]:
            switch_log(h, "v9_f7_relieved", decision="relieved", kind="trace_start", id=req.request_id,
                       request_id=req.request_id, v8_would_stop=False, start_d=_m5(st["start_d"]),
                       f_now=_m5(st["start_fine"]), fine_min=_m5(last["fine_min"]),
                       fine_best=_m5(last["fine_best"]), relief_samples=last["relief_samples"],
                       fine_samples=last["fine_samples"], relief_rad=None, relief_scale=None, cap_scale=None,
                       dropped_by=None, null_norm=None, expected_gain=None, clear_relieved=None,
                       clear_unrelieved=None)

    def _log_f8(self, req, guard, first, status):
        """v9 F8 zone_guard_align (PLAN step 2 events, 1.7): StepGuard's buffered records of one certified execution,
        logged after its exec_timed (also when run_timed raised): v9_f8_relief (decision relieved, v8_would_stop true)
        and v9_f8_zone_stop (stopped) per record, joined by at_step = first_step + k (the harness step whose measured
        state was checked: HDF5 row at_step - 1), then v9_f8_zone_summary (info) when the execution had an in-zone
        step. m rounded to 1e-5. Robot model, the certified plan and the snapshot's observed geometry only."""
        h = self.h
        while guard.f8_events:
            r = guard.f8_events.pop(0)
            kind = r["kind"]
            fields = {"request_id": req.request_id, "first_step": first,
                      "at_step": None if first is None else first + r["k"], "k": r["k"], "k1": r["k1"],
                      "check": r["check"], "zone": r["zone"], "clearance": _m5(r["clearance"]),
                      "need_v8": _m5(r["need_v8"]), "need": _m5(r["need"]), "zone_need": _m5(r["zone_need"]),
                      "plan_clearance": _m5(r["plan_clearance"]), "plan_index": r["plan_index"],
                      "bound": bool(r["bound"]), "anchor_c": _m5(r["anchor_c"]),
                      "anchor_clamped": bool(r["anchor_clamped"]), "plan_ahead": bool(r["plan_ahead"])}
            if kind == "zone_stop":
                switch_log(h, "v9_f8_zone_stop", decision="stopped", **fields, allowance=_m5(r["allowance"]))
            else:
                switch_log(h, "v9_f8_relief", decision="relieved", v8_would_stop=True, **fields)
        st = guard.f8_stats
        if st["zone_steps"] > 0:
            switch_log(h, "v9_f8_zone_summary", decision="info", request_id=req.request_id, first_step=first,
                       status=status, zone_steps=st["zone_steps"], relieved_steps=st["relieved_steps"],
                       bound_binds=st["bound_binds"], min_margin_f8_m=_m5(st["min_margin_f8_m"]),
                       min_margin_v8_m=_m5(st["min_margin_v8_m"]), max_deficit_m=_m5(st["max_deficit_m"]))

    def _f8_plan_log(self, req, resp, arm):
        """v9 F8 (PLAN step 2 events), after trace_result: v9_f8_look_rule (relabelled) when the held-entity exclusion
        changed look_rule's answer (resp.stats["look_rule_f8"]); v9_f8_arm_end_floor (relieved, v8_would_stop true)
        when >= 1 arm-check call of the request passed only thanks to F8.3 (calls = relieved calls, v8_at_t = v8's
        refusal per relieved call, out_of_map_kept = samples D21 kept on v8's rule over the request's calls)."""
        h = self.h
        lr = (resp.stats or {}).get("look_rule_f8")
        if lr:
            switch_log(h, "v9_f8_look_rule", decision="relabelled", id=req.request_id, mode=req.mode,
                       held=lr["held"], v8_entity=lr["v8_entity"], v8_term=lr["v8_term"], entity=lr["entity"],
                       result=lr["result"])
        st = getattr(arm, "f8_stats", None)
        if st and st["relieved"]:
            switch_log(h, "v9_f8_arm_end_floor", decision="relieved", v8_would_stop=True, id=req.request_id,
                       mode=req.mode, calls=st["relieved"], result=resp.result,
                       v8_at_t=[round(float(x), 6) for x in st["v8_at_t"]], out_of_map_kept=st["out_of_map_kept"])

    def _log_unreturned(self, req, first, exc):
        """v9 logging: exec_timed for a path that run_timed did not return from, so the step accounting sees its steps.
        A StageFailure from the drop check (grip_lost, gap_rise) logs its reason as the status; the episode end logs
        "episode_end" and counts the action in flight (the environment executed it before it stopped). v8 logs
        nothing for either, and nothing else changes: the exception propagates as before."""
        h = self.h
        last = _robot_steps(h)
        stopped = isinstance(exc, EpisodeStopped)
        if stopped and last is not None:
            last += 1
        info = {"first_step": first, "last_step": last}
        if not stopped:
            info.update(exc.info)
        extra = {"step": last} if stopped and last is not None else {}
        h.log("exec_timed", **extra, request_id=req.request_id, status="episode_end" if stopped else exc.reason,
              steps=None if last is None else last - first + 1, first_step=first, last_step=last, info=info,
              returned=False)
