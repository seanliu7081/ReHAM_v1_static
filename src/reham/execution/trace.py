"""Request construction, bounded search, launch validation and retry for one episode."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import math
import time
from typing import Callable

import numpy as np

from reham.agent.policy import MAX_TRACE_BUDGET_MS as MAX_BUDGET_MS
from reham.world.snapshot import build_snapshot, entity_of
from traceplan.clearance import DEFAULT_TRACKING
from traceplan.contract import TraceRequest, TraceResponse, contact_exempt
from .finger import encoder_slides
from .levels import KNOWN_SPACE, ZONE, can_relax, compile_terms, relax
from .motion import load_identity
from .trace_body import open_hand_spheres
from .guard import StepGuard
from .steps import action_steps_left
from .trace_seeds import add_seeds
from .tactile import contact_front


TRACE = {"q_tol": .02, "seed_budget_s": 2., "seeds": 2,
         "posture_retry": 2, "start_slack": .8, "max_replans": 1}
JOINT_SLACK = .10


WARMUP = {"scene": "S2", "budget_ms": 5000.0}
_warmed = set()


def warm_kernels(device, *, controller=None):
    """Compile independent scene and calibrated chain kernels with synthetic inputs."""
    from .trace_rollout import warm_rollout
    start = time.perf_counter()
    if controller is None:
        warm_rollout()
    else:
        rm = controller.rm
        q = rm.limits[:7].mean(1)
        path = np.tile(q, (2,1))
        full = rm.full_q(path)
        R, p = rm.site_pose(full)
        rm.jacobian(full)
        controller.rollout(q, R, p, path)
    middle = time.perf_counter()
    near = None
    if str(device).startswith("cuda"):
        from reham.world.gpu_esdf import near_backend
        from traceplan.scene import warm_gpu_geometry
        import torch
        if near_backend() is not None:
            from reham.world.gpu_near import warm_near
            near = warm_near
        warm_gpu_geometry(device, near)
        torch.cuda.synchronize(device)
    return {"kinematics_ms": round(1000. * (middle - start), 2),
            "geometry_ms": round(1000. * (time.perf_counter() - middle), 2), "gpu_near": near is not None}


def warm_trace(device, log=None, svc_cfg=None, *, controller=None):
    """Prime the blocking-obstacle search once per process and device with a private, synthetic request."""
    key = str(device)
    if key in _warmed:
        return None
    _warmed.add(key)
    t = time.perf_counter()
    kernels = {}
    try:
        if controller is not None or key.startswith("cuda"):
            kernels = warm_kernels(device, controller=controller)
        from traceplan import synthetic
        from traceplan.service import TraceService
        sc = synthetic.standard_scenes()[WARMUP["scene"]]
        req = synthetic.make_request(sc, request_id="warmup", seed=0, budget_ms=WARMUP["budget_ms"], mode="trace",
                                     meta={"pose_search": {k: TRACE[k] for k in ("seeds", "posture_retry", "start_slack")}})
        resp = TraceService({**(svc_cfg or {}), "device": key}).plan(req, sc["snap"], synthetic.trivial_arm_check)
        rec = {"device": key, "result": resp.result, "stage": resp.stats.get("stage")}
    except Exception as exc:  # noqa: BLE001 -- the warmup is an optimisation; the episode must not depend on it
        rec = {"device": key, "result": "error", "error": repr(exc)[:300]}
    rec.update(kernels)
    rec["ms"] = round(1e3 * (time.perf_counter() - t), 1)
    if log is not None:
        log("trace_warmup", **rec)
    return rec


def _stage_index(term_id):
    return int(term_id.split("_")[0][4:])


def _vectors(*values):
    def key(value):
        if value is None:
            return None
        arr = np.asarray(value, dtype=np.float64)
        return arr.shape, arr.tobytes()
    return tuple(map(key, values))


def unique_goals(goals):
    """Deduplicate exactly coincident targets before IK, retaining the first wire index."""
    distinct, seen = [], set()
    for i, rotation, position in goals:
        key = _vectors(rotation, position)
        if key not in seen:
            seen.add(key)
            distinct.append((i, rotation, position))
    return distinct


def rejected_goals(req, resp):
    """Map certified endpoint tests back to their DSL goal, keeping other IK seeds eligible."""
    drops = {row["end"]: row for row in resp.stats.get("ends_dropped", ())}
    if not drops:
        return {}
    groups = {}
    for i, end in enumerate(req.ends):
        index = getattr(end, "v3_index", None)
        if index is not None:
            groups.setdefault(index, []).append(i)
    rejected = {}
    for index, ends in groups.items():
        if any(i not in drops for i in ends):
            continue
        reasons = {}
        for i in ends:
            d = drops[i]
            key = d["why"], d.get("group")
            if key not in reasons or d.get("clearance", 0.) < reasons[key].get("clearance_m", 0.):
                row = dict(reason=d["why"])
                if "group" in d:
                    row.update(group=d["group"], clearance_m=d.get("clearance"))
                if "look_at" in d:
                    row.update(look_at=d["look_at"])
                reasons[key] = row
        summary, *others = reasons.values()
        if others:
            summary["other_causes"] = others
        rejected[index] = summary
    return rejected


def unique_ends(ends):
    """Different postures, standoffs, bindings and seed paths remain eligible."""
    distinct, seen = [], set()
    for end in ends:
        key = (end.entity, end.window, str(end.standoff),
               _vectors(end.R, end.p, end.q, end.approach, end.q_path, end.p_path, end.R_path))
        if key not in seen:
            seen.add(key)
            distinct.append(end)
    return distinct


@dataclass(frozen=True)
class TraceGeometry:
    """Hardware inputs. Search, retry and certificate policy stay with TraceSession."""
    ladder: dict
    limits: dict
    loaded_limits: dict
    hand_spheres: Callable
    payload_spheres: Callable
    make_arm_check: Callable
    make_ik_check: Callable
    safety_terms: Callable
    failure: type[Exception]
    entity: Callable = entity_of
    measured_sweep: Callable | None = None


class TraceSession:
    """Static TRACE requests share the same measured launch and host deadline."""
    def __init__(self, h, mode="trace", device="cuda:0", budget_ms=MAX_BUDGET_MS, log_dir=None, cfg=TRACE):
        self.h, self.mode = h, mode
        self.cfg = {**TRACE, **cfg}
        self.budget_ms = min(float(budget_ms), MAX_BUDGET_MS)
        if not math.isfinite(self.budget_ms) or self.budget_ms <= 0:
            raise ValueError("TRACE requires a positive finite budget")
        self.log_dir = log_dir
        self._svc = None
        self.n, self.fast = 0, 0
        self._deadline = math.inf
        self._ik_cache, self._hands = {}, {}
        self._last_touch = self._robot_sweep = self.true_scene_hook = None
        self.last_standoff = self.last_end = self.last_executed = None
        self.wall_ms = []
        self.counts = {"results": Counter(), "reactions": Counter(), "stops": Counter(), "executions": 0}
        self.geometry = self.robot_geometry()
        self.svc_cfg = dict(device=device, gpu_trace=str(device).startswith("cuda"),
                            zone_acceptance=True, contact_companions=True,
                            clip_standoff=True,
                            allow_flat_harness_terms=True, cache_exact_queries=True,
                            dump_replay=bool(getattr(h, "trace_dump_snapshots", False)))
        self.configure_geometry()

    def configure_geometry(self):
        checker = getattr(self.h, "checker", None)
        device = self.svc_cfg["device"]
        if str(device).startswith("cuda") and getattr(checker, "near", None) is not None:
            from reham.world.gpu_esdf import accelerate_geometry
            accelerate_geometry(checker, device)

    @property
    def svc(self):
        if self._svc is None:
            from traceplan.service import TraceService
            self._svc = TraceService(self.svc_cfg, log_dir=self.log_dir)
        return self._svc

    def _set_deadline(self):
        h = self.h
        self._deadline = time.monotonic() + self.budget_ms / 1000.
        if getattr(h, "max_wall_s", None):
            self._deadline = min(self._deadline, time.monotonic() + h.max_wall_s - h.elapsed())
        if getattr(h, "deadline", None) is not None:
            self._deadline = min(self._deadline, h.deadline)

    def begin_search(self):
        """Each TRACE call has its own cap. Every phase also honors the host deadline."""
        self._set_deadline()
        return self.remaining_ms() > 0.

    def remaining_ms(self):
        if self._physical_remaining() <= 0:
            return 0.
        return max(0., min(self.budget_ms, 1000. * (self._deadline - time.monotonic())))

    def _physical_remaining(self):
        rb = self.h.rb
        remaining = math.inf
        usable = action_steps_left(rb, reserve=getattr(self.h, "terminal_observation_steps", 0))
        if usable is not None:
            period = getattr(rb, "dt_s", self.geometry.limits["dt"])
            remaining = min(remaining, usable * period)
        return remaining

    def _snapshot(self, tag):
        h = self.h
        revision = getattr(getattr(h, "motion", None), "box_revision", None)
        snap = build_snapshot(h, version_key=revision)
        boxes = getattr(h.checker, "boxes", ())
        if not boxes:
            return snap
        previous = getattr(self, "_box_snapshot", None)
        if previous is not None and previous[0] is snap:
            return previous[1]
        occ, labels = snap.occ.copy(), snap.labels.copy()
        for lo, hi in boxes:
            a = np.maximum(h.scene.index(lo), 0)
            b = np.minimum(h.scene.index(hi) + 1, snap.shape)
            if np.all(a < b):
                region = tuple(slice(i, j) for i, j in zip(a, b))
                occ[region], labels[region] = True, 0
        merged = replace(snap, occ=occ, labels=labels, unknown=snap.unknown & ~occ)
        self._box_snapshot = (snap, merged)
        return merged

    def _time_s(self):
        rb = self.h.rb
        return float(getattr(rb, "steps", 0)) * float(getattr(rb, "dt_s", self.geometry.limits["dt"]))

    def request(self, snap, ends, tag, finger, entity, approach, slow, mode, keep_ends=None, extra_meta=None, *, grip=None):
        h, g = self.h, self.geometry
        self.n += 1
        holding = g.entity(h, h.held) if h.held is not None else None
        load = load_identity(h.checker.attached)
        carrying = holding is not None or load is not None
        phase = "carry" if carrying else "move"
        limits = g.loaded_limits if carrying else g.limits
        if hasattr(h.rb, "dt_s"):
            limits = dict(limits, dt=float(h.rb.dt_s))
        st = h.cur_stage
        terms = compile_terms((st.get("terms") or []) if st else [], h, phase, holding, approach, entity)
        terms += [relax(t, limits) if slow and t.level == "strict" else t
                  for t in g.safety_terms(h, phase, g.ladder, ZONE, holding)]
        q = np.asarray(h.rb.q(), float)
        slides = encoder_slides(q)
        # A retry can follow a physical wait. Use the current gap for scalar
        # IK hints and the actual two encoders for the hand and arm certificate.
        finger = float((q[7] - q[8]) * .5)
        key = (id(h.rm), *q[7:9])
        if key not in self._hands:
            self._hands[key] = g.hand_spheres(h.rm, slides)
        bodies = self._hands[key]
        if carrying:
            bodies = bodies + g.payload_spheres(h.checker.attached)
        # A sustained-open forecast is conditional on subsequent acknowledgements.
        # Keep the nominal geometry for the original endpoint and brake floors.
        predict = getattr(h.rb, "open_hold", None)
        hold = None
        if predict is not None and not carrying and approach is not None:
            hold = predict(h.rb.grip_cmd if grip is None else grip, q, forecast=True)
        measured = bodies
        if hold is not None:
            bodies = open_hand_spheres(h.rm, bodies, hold)
        R, p = h.rb.eef_pose()
        meta = dict(tag=tag, stage=st["id"] if st else None, phase=phase,
                    pose_search={k: self.cfg[k] for k in ("seeds", "posture_retry", "start_slack")},
                    look_exclude_held=True, observation_s=self._time_s(), finger_slides_m=q[7:9].tolist())
        if keep_ends:
            meta["keep_ends"] = int(keep_ends)
        meta.update(extra_meta or {})
        req = TraceRequest(f"{self.n:04d}_{tag}", snap.version, self.n, self.remaining_ms(),
                           R, p, q[:7].copy(), float(finger), holding, ends, terms, bodies,
                           g.ladder, limits, mode=mode, zone=ZONE, meta=meta)
        if hold is not None:
            req._open_hold = hold
            req._nominal_hand = measured
            meta["open_hold_bounds_m"] = np.asarray(hold.bounds).tolist()
        req._launch_domain = load
        return req

    def plan(self, req, snap, finger):
        h, g = self.h, self.geometry
        h.log("trace_request", id=req.request_id, tag=req.meta["tag"], n_ends=len(req.ends),
              open_hold_bounds_m=req.meta.get("open_hold_bounds_m"),
              mode=req.mode, scene_version=req.scene_version, n_terms=len(req.terms), budget_ms=req.budget_ms)
        slides = encoder_slides(np.r_[req.start_q, req.meta["finger_slides_m"]])
        arm, ik = g.make_arm_check(h, g.ladder, ZONE, slides), g.make_ik_check(h, finger)
        calls = req.meta.setdefault("callbacks", [])
        req.meta["f7_ik"] = getattr(ik, "f7_reorders", [])
        # No rounded keys. Even one altered joint, observation or attachment ends reuse.
        domain = (id(snap), snap.version, req._launch_domain, req.meta["observation_s"], float(finger),
                  tuple(req.meta["finger_slides_m"]),
                  _vectors(req.start_q, req.start_R, req.start_p))
        if getattr(self, "_ik_domain", None) != domain:
            self._ik_domain, self._ik_cache = domain, {}

        def arm_rec(R, p, s, q_ref):
            out = arm(R, p, s, q_ref)
            calls.append(("arm", np.asarray(p, np.float32), out))
            return out

        def ik_rec(R, p, q_seed=None):
            key = _vectors(R, p, q_seed)
            if key not in self._ik_cache:
                ok, q = ik(R, p, q_seed)
                self._ik_cache[key] = (ok, None if q is None else np.array(q, float))
            ok, q = self._ik_cache[key]
            out = ok, None if q is None else q.copy()
            calls.append(("ik", np.asarray(p, float), out))
            return out

        t = time.time()
        svc = self.svc
        req.budget_ms = min(req.budget_ms, self.remaining_ms())
        if req.budget_ms > 0:
            resp = svc.plan(req, snap, arm_rec, ik_rec)
        else:
            resp = self._timeout(req)
        ms = 1e3 * (time.time() - t)
        h._tick("plan", t)
        if self.remaining_ms() <= 0:
            resp = self._timeout(req, resp.stats)
        st = resp.stats
        self.counts["results"][resp.result] += 1
        self.wall_ms.append(ms)
        self.fast += resp.result == "certified" and st.get("stage") == "fast_path"
        h.log("trace_result", id=req.request_id, result=resp.result, stage=st.get("stage"), solve_ms=st.get("solve_ms"),
              evals=st.get("evals"), diagnose_ms=st.get("diagnose_ms"), diagnose_evals=st.get("diagnose_evals"),
              diagnose_probes=st.get("diagnose_probes"), budget_exhausted=st.get("budget_exhausted"),
              wall_ms=round(ms, 1), tube_mm=(resp.valid_while or {}).get("tube_mm"), standoff=resp.standoff,
              end_index=resp.end_index, quote=resp.quote, look_at=resp.look_at, findings=resp.findings,
              closed_by_contact=st.get("closed_by_contact"), ends_dropped=st.get("ends_dropped") or None,
              arm=st.get("arm"), end_unseen=st.get("end_unseen"))
        self.record_plan(req, resp, snap, arm, ik)
        return resp

    def record_plan(self, req, resp, snap, arm, ik):
        if self.true_scene_hook is not None:
            self.true_scene_hook(req.request_id)

    @staticmethod
    def _timeout(req, stats=None):
        # Retain measured costs, never a stale cause or advice to relax.
        counters = ("solve_ms", "evals", "certify_ms", "diagnose_ms", "diagnose_evals", "diagnose_probes")
        costs = {key: stats[key] for key in counters if stats and key in stats}
        return TraceResponse(req.request_id, "no_path", stats=dict(stage="budget", budget_exhausted=True, **costs))

    def _flow(self, snap, ends, tag, finger, entity, approach, slow, keep_ends, seed_goal, goal_near, single, grip=None):
        self._ik_cache.clear()
        self._set_deadline()
        args = snap, ends, tag, finger, entity, approach, slow
        req = self.request(*args, "straight", keep_ends, grip=grip)
        finger = req.finger
        resp = self.plan(req, snap, finger)
        terminal = ((resp.look_at or {}).get("axis") == "lateral" if resp.result == "not_certifiable" else False)
        if (not single and resp.result in ("conflict", "no_path", "not_certifiable") and not terminal
                and resp.stats.get("stage") != "terminal" and self.begin_search()):
            # Both original controllers budget the optional CP-5 proposal separately.
            add_seeds(self, ends, finger, seed_goal, goal_near)
            if not self.begin_search():
                return req, self._timeout(req)
            retry = self.request(*args, self.mode, keep_ends, grip=grip)
            if (retry._launch_domain == req._launch_domain and retry.meta["observation_s"] == req.meta["observation_s"]
                    and retry.meta["finger_slides_m"] == req.meta["finger_slides_m"]
                    and retry.meta.get("open_hold_bounds_m") == req.meta.get("open_hold_bounds_m")
                    and np.array_equal(retry.start_q, req.start_q) and self._snapshot(tag) is snap):
                retry.meta["straight_failed"] = list(resp.stats.get("straight_failed") or [])
            else:
                self.clear_seeds(ends)
                return req, TraceResponse(req.request_id, "no_path", stats={"stage": "evidence_changed"})
            req, resp = retry, self.plan(retry, snap, finger)
        return req, resp

    def move(self, ends, tag, grip=None, finger=.04, entity=None, approach=None, seed_goal=None, goal_near=False,
             retreat=False, keep_ends=None, single_request=False):
        """Only retry at an unchanged launch. Never replay a partially issued segment."""
        h = self.h
        self.last_end = self.last_standoff = self.last_executed = None
        self.end_rejections = {}
        self._set_deadline()
        ends = unique_ends(ends)
        slow, retries = False, 0
        while self.remaining_ms() > 0:
            h.carve_robot()
            snap = self._snapshot(tag)
            req, resp = self._flow(snap, ends, tag, finger, entity, approach, slow, keep_ends,
                                   seed_goal, goal_near, single_request, grip)
            self.end_rejections = rejected_goals(req, resp)
            r = resp.result
            if r == "certified":
                finger = req.finger
                if not self.valid(req, resp, snap):
                    self.react(req, "void_certificate")
                    if retries < self.cfg["max_replans"] and not single_request and self.remaining_ms() > 0:
                        retries += 1
                        self.clear_seeds(ends)
                        continue
                    h.last_move = {"tag": tag, "status": "void_certificate", "request": req.request_id}
                    return None
                end = req.ends[resp.end_index] if resp.end_index is not None and req.ends else None
                self.last_end, self.last_standoff = end, getattr(resp, "standoff", None)
                result = self.execute(req, resp, snap, grip, finger)
                self.last_executed = (req, resp, end)
                return result
            if single_request:
                break
            if r == "program_error":
                self.drop(req, resp.findings)
                self.react(req, "drop_terms", findings=resp.findings)
                continue
            if r == "conflict":
                terms = {t.id: t for t in req.terms}
                if resp.quote and all(can_relax(q, terms[q["term"]]) for q in resp.quote):
                    slow |= self.relax(resp.quote, terms)
                    self.react(req, "relax", quote=resp.quote)
                    continue
                if not retreat:
                    self.react(req, "repair", quote=resp.quote)
                    raise self.geometry.failure("trace_conflict", quote=resp.quote, segment=tag,
                                                terms=[{k: q.get(k) for k in ("term", "prim", "level", "relax_to")}
                                                       for q in resp.quote or ()])
            why = self.why(resp)
            if (not slow and not retreat and why.get("kind") == "path_blocked"
                    and why.get("thing") == "unobserved space"):
                slow = True
                self.react(req, "relax", why=why)
                continue
            break
        else:
            h.last_move = {"tag": tag, "status": "no_path", "why": {"kind": "budget_exhausted"}}
            return None
        why = self.why(resp)
        self.react(req, "fallback" if retreat else "next_candidate", result=r, why=why)
        h.last_move = {"tag": tag, "status": "no_path", "planner": "trace", "result": r,
                       "request": req.request_id, "why": why}
        return None

    @staticmethod
    def _contact_entity(req, resp, snap):
        """The entity whose clearance the certified end waived for the fingers (TRACE's end test), or None: the guard
        then holds the fingers to everything else by their own end floors, as the certificate does. A request
        without ends (TRACE's own end solve) has no contact end."""
        ends, i = getattr(req, "ends", None), getattr(resp, "end_index", None)
        if not ends or i is None:
            return None
        holding = getattr(req, "holding", None)
        return contact_exempt(snap, ends[i].entity, ends[i].approach is not None, (holding,) if holding else ())


    def record_execution(self, req, guard, first, status):
        if getattr(guard, "align", None) is not None:
            self.h.log("trace_zone_guard", request_id=req.request_id, **guard.f8_stats)

    def record_interruption(self, req, guard, first, error):
        pass

    def record_flight(self, req, resp, finger, result, error):
        """Optional diagnostics based on native encoders and calibrated geometry."""

    def execute(self, req, resp, snap, grip, finger):
        """Keep the selected wire candidate on all commands and propagate any measured stop."""
        end = req.ends[resp.end_index] if resp.end_index is not None and req.ends else None
        index = getattr(end, "v3_index", None)
        if index is not None:
            indices = getattr(self.h.rb, "step_candidate_indices", None)
            self.h.rb.step_candidate_index = indices[index] if indices is not None else index
        try:
            result = self._execute_timed(req, resp, snap, grip, finger)
        except BaseException as error:
            self.record_flight(req, resp, finger, None, error)
            raise
        self.record_flight(req, resp, finger, result, None)
        if result.status != "done":
            raise self.geometry.failure(result.status, request=req.request_id, detail=result.info)
        return result

    def drive_guard(self, snap, req, timed, contact):
        """Use the same certificate floors on every drive.

        A joint may only get breakaway grace when native drive effort is
        observable and a self-clearance measurement can veto that step.
        """
        h = self.h
        motion = h.motion
        offset = motion._contact_drive().measured_joint_offset(h.rb)
        pin = motion.pin_calibration if offset is not None else None
        guard = StepGuard(h, snap, req, timed, self.geometry.ladder, ZONE, contact=contact,
                          pin=pin, self_check=motion._contact_guard())
        hold = (guard.f9_P0, pin.pinned_rad) if pin is not None else None
        return guard, h.detector.guard("contact", hold_pinned=hold)

    def _contact_front(self, timed, stop, finger, measured_q):
        if self._robot_sweep is None and self.geometry.measured_sweep is not None:
            self._robot_sweep = self.geometry.measured_sweep(self.h.rm)
        return contact_front(self.h, timed, stop, finger, measured_q, self._robot_sweep, self._last_touch)

    def _execute_timed(self, req, resp, snap, grip, finger):
        h, T, tag = self.h, resp.timed, req.meta["tag"]
        guard, detector = self.drive_guard(snap, req, T, self._contact_entity(req, resp, snap))
        h._rec("on_plan", T.q, finger, tag, "trace")
        t = time.time()
        if self.remaining_ms() <= 0:
            raise self.geometry.failure("certificate_deadline", request=req.request_id)
        steps = getattr(h.rb, "steps", None)
        first = None if steps is None else steps + 1
        try:
            res = h.ex.run_timed(T, cm=h.cm, grip=grip, finger=finger, guard=guard,
                                 detector=detector, drop_check=h._drop_check if h.held is not None else None)
        except BaseException as error:
            self.record_interruption(req, guard, first, error)
            raise
        h._tick("execute", t)
        self.counts["executions"] += 1
        h.last_move = {"tag": tag, "status": res.status, "planner": f"trace:{resp.stats.get('stage')}",
                       "request": req.request_id}
        patch = None
        signal = h.detector.last or {}
        if res.status == "contact" or (res.status == "tube_exit" and signal.get("err", 0.) > signal.get("thr", np.inf)):
            observation, patch = self._contact_front(T, res.info, finger, getattr(res, "measured_q", None))
            observation.update(contact_detector=dict(signal), force_n=np.round(res.info.get("force", []), 1).tolist())
            res.info.update(observation)
            h.last_move.update(observation)
        if res.status != "done" and hasattr(guard, "f9_feedback"):
            res.info.update(guard.f9_feedback())    # v9 F9 (PLAN 1.6): before exec_timed, so the log and agent see it
        h.log("exec_timed", request_id=req.request_id, status=res.status, steps=res.steps,
              first_step=res.info["first_step"], last_step=res.info["last_step"], info=res.info)
        self.record_execution(req, guard, res.info["first_step"], res.status)
        if res.status not in ("done", "dropped"):
            self.defect(req, resp, res)            # before carving: the map version tells whether the scene moved
        measured = getattr(res, "measured_q", None)
        if res.status == "done" and measured is not None and len(measured):
            h.carve_robot(measured)
        else:
            h.carve_robot()
        if patch is not None and len(patch):
            h.scene.add_surface(patch)
            h._forget_free(patch)
            h.scene.finalize()
            self._last_touch = np.asarray(res.info["approx_contact_xyz_m"])
            h.log("contact_marked", request_id=req.request_id, at=res.info["approx_contact_xyz_m"],
                  body=res.info["contact_body"], source=res.info["contact_localization"], points=len(patch))
        h._rec("on_map", "move:" + tag)
        return res

    def defect(self, req, resp, res):
        """Preserve explicit in-flight invalidation even when the scene version did not change."""
        h, i = self.h, res.info
        expl = "scene_changed" if self._snapshot(req.meta["tag"]).version != resp.valid_while["scene_version"] else \
            "tracking_left_tube" if i["ratio_max"] > 1.0 else "geometry_disagreement"
        if res.status == "settle_timeout":
            expl = "settle_not_converged"
        self.counts["stops"][res.status] += 1
        h.log("guard_defect", request_id=req.request_id, path_index=i.get("step"), kind=res.status,
              group=i.get("group"), clearance=i.get("clearance"), tracking_err=i.get("tracking_err"),
              tube=i.get("tube"), scene_version=resp.valid_while["scene_version"], explanation=expl,
              detector=h.detector.last, contact_body=i.get("contact_body"), contact_group=i.get("contact_group"),
              approx_contact_xyz_m=i.get("approx_contact_xyz_m"), contact_localization=i.get("contact_localization"))

    def why(self, resp):
        """Typed reason of a refusal, in the terms the sequencer and System 1 can act on: which body, what it meets
        (named object, unsegmented surface, unobserved space, table) and by how much; or which joint of the arm."""
        h, st = self.h, resp.stats or {}
        name = lambda at: (h.nearest_obstacle(np.asarray(at, float)[None]) or {}).get("object") if at is not None \
            else None
        if resp.look_at:
            return dict(kind="insufficient_observation", look_at=resp.look_at, stage=st.get("stage"))
        if st.get("stage") == "terminal":
            d = (st.get("ends_dropped") or [{}])[0]
            if d.get("why") == "no_posture":
                return {"kind": "no_arm_posture", "where": "at the end pose", "n_ends": len(st.get("ends_dropped"))}
            return {"kind": "end_blocked", "body": d.get("group"), "thing": name(d.get("at")),
                    "overlap_mm": round(-1e3 * float(d.get("clearance", 0.0)), 1),
                    "n_ends": len(st.get("ends_dropped") or [])}
        arm = st.get("arm")
        rows = [r for r in (resp.report or []) if r.get("role") != "prefer" and r.get("max_violation", 0) > 1.0]
        if rows:
            r = max(rows, key=lambda r: r["max_violation"])
            unseen = r.get("level") in KNOWN_SPACE
            out = {"kind": "path_blocked", "term": r["term"], "at_t": round(float(r.get("at_t", 0.0)), 2),
                   "short_mm": round(1e3 * (float(r.get("r_max", 0.0)) - float(r.get("sigma", 0.0))), 1),
                   "thing": "unobserved space" if unseen else name(r.get("at")), "at": r.get("at")}
            if arm:
                out["arm"] = {k: arm.get(k) for k in ("reason", "at_t", "detail")}
            return out
        if arm:
            return {"kind": "arm", "reason": arm.get("reason"), "at_t": arm.get("at_t"), "detail": arm.get("detail")}
        return {"kind": "no_path", "stage": st.get("stage"), "budget_exhausted": st.get("budget_exhausted")}

    def valid(self, req, resp, snap):
        """Certificate validity (DESIGN §3.7): the same held entity, start q within q_tol, and the same snapshot
        version, or no occupancy / unknown change inside the swept tube."""
        h = self.h
        if self.remaining_ms() <= 0:
            return self._invalid(req, "budget_or_horizon", physical_s=self._physical_remaining(),
                                 deadline_s=self._deadline - time.monotonic())
        if req._launch_domain != load_identity(h.checker.attached):
            return self._invalid(req, "payload_changed")
        now_s = self._time_s()
        times = np.asarray(resp.timed.t, float)
        dt = req.limits["dt"]
        # The driver emits one command per interval and a final goal command.
        if (not len(times) or not np.isfinite(times).all() or dt <= 0. or not math.isfinite(dt)
                or not np.allclose(times, np.arange(len(times)) * dt, rtol=0., atol=1.e-9)
                or not math.isfinite(now_s) or now_s < req.meta["observation_s"] - 1e-9
                or len(times) * dt > self._physical_remaining() + 1.e-9):
            return self._invalid(req, "uncovered_time_grid", required_s=len(times) * dt,
                                 remaining_s=self._physical_remaining())
        vw = resp.valid_while
        holding = self.geometry.entity(h, h.held) if h.held is not None else None
        q = np.asarray(h.rb.q(), float)
        if vw["holding"] != holding or np.abs(np.asarray(vw["start_q"]) - q[:7]).max() > self.cfg["q_tol"]:
            return self._invalid(req, "start_or_load")
        # Small settling motions are reviewed against the actual native
        # fingers before every tick. A larger drift requires a new hand model.
        if (q[7:9].shape != (2,) or not np.isfinite(q[7:9]).all()
                or np.max(np.abs(q[7:9] - req.meta["finger_slides_m"])) > DEFAULT_TRACKING.tracking_allowance_m):
            return self._invalid(req, "finger_geometry_changed")
        now = self._snapshot(req.meta["tag"])
        if snap.meta.get("exact_revision") != now.meta.get("exact_revision"):
            # Coarse grids alone cannot prove a near-contact margin after a surface moved.
            return self._invalid(req, "exact_geometry_changed")
        if vw["scene_version"] == now.version:
            return True
        from traceplan.scene import changed_inside
        T, b = resp.timed, req.bodies
        X = (T.p[:, None, :] + np.einsum("kij,sj->ksi", T.R, b.centers)).reshape(-1, 3)
        if changed_inside(snap, now, X, float(T.tube.max() + b.radii.max())):
            return self._invalid(req, "hand_occupancy")
        # Arm geometry is not in the hand's sphere set. Recheck changes along
        # every certified joint sample, including a newly occupied elbow path.
        if (snap.table_z != now.table_z or not np.array_equal(snap.meta.get("table_xy"), now.meta.get("table_xy"))
                or not np.array_equal(snap.labels, now.labels) or not np.array_equal(snap.shadow, now.shadow)):
            return self._invalid(req, "support_or_labels")
        if np.array_equal(snap.occ, now.occ) and np.array_equal(snap.unknown, now.unknown):
            return True
        radius = float(T.tube.max() + np.max(h.checker.pr, initial=0.) + self.geometry.ladder["guard"]["arm"])
        for start in range(0, len(T.q), 16):
            arm, _ = h.checker.world_points(T.q[start:start + 16], req.finger)
            if changed_inside(snap, now, arm, radius):
                return self._invalid(req, "arm_occupancy")
        return True

    def _invalid(self, req, reason, **details):
        self.h.log("trace_invalidated", id=req.request_id, reason=reason, **details)
        return False

    def react(self, req, reaction, **kw):
        self.counts["reactions"][reaction] += 1
        self.h.log("trace_reaction", id=req.request_id, reaction=reaction, **kw)

    def relax(self, quote, terms):
        """Switch the quoted terms to the levels the plan allowed in advance; True when unknown space becomes slow."""
        slow, st = False, self.h.cur_stage
        for q in quote:
            t = terms[q["term"]]
            if t.src == "language":
                src = st["terms"][_stage_index(t.id)]
                src["level"], src["relax_to"] = t.relax_to, None
            else:
                slow = True
        return slow

    def drop(self, req, findings):
        """Interface repair: the language terms the program tests rejected leave the stage (reported at the next
        REPAIR). A finding on a harness term is a bug and raises."""
        terms = {t.id: t for t in req.terms}
        bad = {f["term"] for f in findings}
        if any(terms[b].src != "language" for b in bad):
            raise RuntimeError(f"TRACE program tests rejected harness terms: {findings}")
        st = self.h.cur_stage
        gone = [st["terms"][_stage_index(b)] for b in bad]
        st["terms"] = [t for t in st["terms"] if not any(t is g for g in gone)]
        self.h.dropped_terms += [{"stage": st["id"], **{k: g[k] for k in ("prim", "of", "level", "role")},
                                  "findings": [f for f in findings if f["term"] in bad]} for g in gone]

    @staticmethod
    def clear_seeds(ends):
        for e in ends:
            e.q_path = e.p_path = e.R_path = None
        return False

    def summary(self):
        ms = np.array(self.wall_ms) if self.wall_ms else np.zeros(1)
        return {"mode": self.mode, "requests": self.n, "results": dict(self.counts["results"]),
                "reactions": dict(self.counts["reactions"]), "executions": self.counts["executions"],
                "fast_path_share": round(self.fast / max(self.n, 1), 3),
                "solve_ms_p50": round(float(np.percentile(ms, 50)), 1),
                "solve_ms_p95": round(float(np.percentile(ms, 95)), 1),
                "guard_stops": dict(self.counts["stops"])}
