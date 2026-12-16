"""Entry points and evaluator-only contact, scoring and terminal hold policies."""
from contextlib import contextmanager

@contextmanager
def load_stock(base, suite, task, init):
    """A stock LIBERO task as libero10_collision.load_episode gives a benchmark episode, (env, obs, manifest):
    the simulator settings of the benchmark (runtime.make_env, seed 7), the suite's saved initial state, then ten
    hold steps."""
    import numpy as np
    import torch
    from libero10_collision.runtime import HOLD, make_env
    states = torch.load(base / "init_files" / suite / f"{task}.pruned_init", weights_only=False)
    env = make_env(base / "bddl_files" / suite / f"{task}.bddl", seed=7)
    try:
        obs = env.set_init_state(np.asarray(states[init]))
        for _ in range(10):
            obs, _, _, _ = env.step(HOLD)
        yield env, obs, {"language": env.language_instruction, "suite": suite, "init": init,
                         "goal": env.env.parsed_problem["goal_state"]}
    finally:
        env.close()


class ContactLog:
    """Evaluator-side contact log with SceneCollisionMonitor's calls: robot contacts
    deeper than 1 mm, contacts between things that did not touch at the start, and their onsets by control step."""

    def __init__(self, env):
        import mujoco
        import numpy as np
        m, self.d = env.sim.model._model, env.sim.data._data
        self.names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "" for g in range(m.ngeom)]
        self.robot = np.array([n.startswith(("robot0_", "gripper0_", "mount0_")) for n in self.names])
        self.initial = {tuple(sorted((self.names[c.geom1], self.names[c.geom2])))
                        for c in map(self.d.contact.__getitem__, range(self.d.ncon))}
        self.contacts, self.obj_contacts, self.onsets, self.active = {}, {}, [], set()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def sample(self, step):
        names, robot, now = self.names, self.robot, set()
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            r1, r2 = robot[c.geom1], robot[c.geom2]
            if not r1 and not r2:
                key = tuple(sorted((names[c.geom1], names[c.geom2])))
                if key not in self.initial and key[0] != key[1] and c.dist < 0:
                    k = "|".join(key)
                    self.obj_contacts[k] = max(self.obj_contacts.get(k, 0.0), -float(c.dist))
                    now.add(("object", k))
                continue
            if r1 == r2 or c.dist > -0.001:
                continue
            mine, other = (names[c.geom1], names[c.geom2]) if r1 else (names[c.geom2], names[c.geom1])
            self.contacts[f"{mine}|{other}"] = max(self.contacts.get(f"{mine}|{other}", 0.0), -float(c.dist))
            now.add(("robot", f"{mine}|{other}"))
        self.onsets.extend({"step": step, "kind": k, "pair": p} for k, p in sorted(now - self.active))
        self.active = now

    def result(self, raw_goal_success=None):
        return {"onsets": self.onsets, "robot_max_depth": self.contacts, "object_max_depth": self.obj_contacts}


def episode_for(args, root):
    if args.suite is None:
        from libero10_collision import load_episode
        return load_episode(args.task, args.episode)
    from libero10_collision.runtime import setup
    setup()
    return load_stock(args.suite_root or root / "suites", args.suite, args.task, args.init)


def monitor_for(env, suite):
    if suite is None:
        from libero10_collision import SceneCollisionMonitor
        return SceneCollisionMonitor(env)
    return ContactLog(env)


def settle(h, status):
    """Count only endpoint-checked host observation steps, after policy decisions have stopped."""
    from reham.robots.panda.step_gate import terminal_settle
    rb = h.rb
    rb.step_segment_id = rb.step_candidate_index = None
    rb.step_phase = "terminal_settle"
    return terminal_settle(h, status)
