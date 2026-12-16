"""Robotiq finger calibration and sampled mesh preparation for the common self guard."""
import weakref

from .droid_model import DroidSelfCollisionCheck


def finger_target(rm, command: str) -> float:
    """Commanded effective finger coordinate f_eff: `rm.f_eff_from_theta(0.0)` for "open",
    `rm.f_eff_from_theta(rm.theta_max)` for "close"."""
    if command == "open":
        return float(rm.f_eff_from_theta(0.0))
    if command == "close":
        return float(rm.f_eff_from_theta(rm.theta_max))
    raise ValueError(f"finger_target: unknown gripper command {command!r}")


def warm_guard(sg: DroidSelfCollisionCheck, spacing: float) -> DroidSelfCollisionCheck:
    """DECISIONS D34: build the guard's one-time caches now (the harness calls this where it constructs its guard
    with F7 on) instead of inside the first TRACE self term or D26 line search: the pair arrays, the 12 mm KD trees
    and cull clusters, and the fine samples at `spacing` of every guarded body. Each cache entry depends only on its
    body (and the spacing), so every distance afterwards is the same as with lazily built caches."""
    sg._sd_cache_get()
    for b in sorted({int(x) for pair in sg.pairs for x in pair}):
        sg._sd_tree(b)
        sg._cull_body(b)
        sg._fine_body(b, spacing)
    return sg


_GUARDS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def guard_of(h) -> DroidSelfCollisionCheck:
    """The harness's self-collision guard: `h.motion.self_guard` when present, else one guard per `h.rm`, cached in
    a module-level WeakKeyDictionary (no attribute is set on rm). The cached guard reaches rm through a weak proxy, so
    the cache entry dies with rm (a strong reference from the value would keep its own key alive)."""
    motion = getattr(h, "motion", None)
    guard = getattr(motion, "self_guard", None) if motion is not None else None
    if guard is not None:
        return guard
    rm = h.rm
    try:
        guard = _GUARDS.get(rm)
    except TypeError:                      # not weak-referenceable / not hashable: build an uncached guard
        return DroidSelfCollisionCheck(rm)
    if guard is None:
        guard = DroidSelfCollisionCheck(rm)
        guard.rm = weakref.proxy(rm)
        _GUARDS[rm] = guard
    return guard
