"""Branching from one simulator state: a LIBERO-PRO environment inside this process, with a complete snapshot and restore.
Why not the subprocess environment of the evaluation: a snapshot must read and write three things that cannot be reached in a subprocess:
  1) the full MuJoCo integration state (including the solver warm start and ctrl);
  2) the positions of the fixtures in the model (the goal and spatial scenes place them at random on every reset; they are not in qpos);
  3) Python state outside the simulator (accumulated gripper command, controller targets, ...).
The environment class, its arguments and the reset are those of RPent's make_env (it inherits LiberoEnv and only replaces the
subprocess vector environment by an object with the same interface in this process).
"""
import copy, os, sys
import numpy as np


def setup(gpu):
    """Fix rendering to one physical GPU. Must be called before robosuite and torch are imported."""
    for v in ("CUDA_VISIBLE_DEVICES", "MUJOCO_EGL_DEVICE_ID"): os.environ.pop(v, None)
    if os.environ["RPENT_ROOT"] not in sys.path: sys.path.insert(0, os.environ["RPENT_ROOT"])
    import robots.libero.env_server  # noqa: F401  must be imported before mujoco (it sets MUJOCO_GL); same order as evaluate_policy.py
    from rpent.utils.egl import configure_egl_device
    configure_egl_device(gpu)
    if os.environ.get("MUJOCO_EGL_DEVICE_ID") is None: raise SystemExit("EGL_PIN_FAILED")
    os.environ.setdefault("ROBOT_PLATFORM", "LIBERO")


class One:
    """Stand-in for a vector environment with a single environment in this process. Only the methods used by LiberoEnv; same return format as the subprocess version."""
    def __init__(self, fn): self.e = fn(); self.cls = type(self.e); self.workers = [self]
    def seed(self, seed=None): return [self.e.seed(seed)]
    def reset(self, id=None, **kw): return np.array([self.e.reset()], dtype=object)
    def set_init_state(self, init_state, id=None): return np.array([self.e.set_init_state(init_state[0])], dtype=object)
    def get_sim_state(self, id=None): return [self.e.get_sim_state()]
    def step(self, actions, id=None):
        o, r, d, info = self.e.step(np.asarray(actions)[0]); return np.array([o], dtype=object), np.array([r]), np.array([bool(d)]), [info]
    def reconfigure_env_fns(self, params, id=None):
        p = dict(params[0]); seed = p.pop("seed"); self.e.close(); self.e = self.cls(**p); self.e.seed(seed)
    def close(self): self.e.close()


def make_inproc(task, seed, suite):
    from robots.libero.env_server import build_env_cfg
    from rlinf.envs.libero.libero_env import LiberoEnv
    from rlinf.envs.libero.utils import benchmark as bm

    class InprocLiberoEnv(LiberoEnv):
        def _init_env(self): self.env = One(self.get_env_fns()[0])

    s = bm.get_benchmark(suite)(); first = sum(len(s.get_task_init_states(t)) for t in range(task)); trials = len(s.get_task_init_states(task))
    cfg = build_env_cfg(task_suite_name=suite, specific_reset_id=first + (seed % trials), seed=seed, max_episode_steps=10000)   # same as make_env
    return InprocLiberoEnv(cfg=cfg, num_envs=1, seed_offset=0, total_num_processes=1, worker_info=None)


def _plain(v, depth=0):
    if isinstance(v, (bool, int, float, str, type(None), np.floating, np.integer, np.bool_)): return True
    if isinstance(v, np.ndarray): return v.size <= 8192 and v.dtype.kind in "fiub"
    if depth < 3 and isinstance(v, (list, tuple)) and len(v) <= 256: return all(_plain(x, depth + 1) for x in v)
    if depth < 3 and isinstance(v, dict) and len(v) <= 256: return all(isinstance(k, (str, int)) and _plain(x, depth + 1) for k, x in v.items())
    return False


def _walk(root):
    """All Python objects of the simulation: environment, wrappers, robots, controllers, grippers, objects, observables."""
    seen = {}; stack = [(root, 0)]
    while stack and len(seen) < 8000:
        o, dpt = stack.pop()
        if id(o) in seen or o is None or isinstance(o, type): continue
        mod = type(o).__module__ or ""
        if not (mod.startswith(("robosuite", "libero", "rlinf", "gym")) or isinstance(o, One) or type(o).__name__ == "InprocLiberoEnv"): continue
        try: d = vars(o)
        except TypeError: continue
        seen[id(o)] = o
        if dpt >= 7: continue
        for v in d.values():
            if isinstance(v, (list, tuple)): stack += [(x, dpt + 1) for x in v[:400]]
            elif isinstance(v, dict): stack += [(x, dpt + 1) for x in list(v.values())[:400]]
            else: stack.append((v, dpt + 1))
    return list(seen.values())


# Rendering and simulator wrapper objects hold no episode state. Writing their attributes back mixes up the camera images of a second environment in the same process, so they are not saved.
SKIP_TYPES = {"EGLGLContext", "MjRenderContextOffscreen", "MjSim", "MjSimState", "MjData", "MjModel"} | set(filter(None, os.environ.get("BR_SKIP_TYPES", "").split(",")))


def raw(env): return env.env.e.env          # robosuite / BDDL environment


def mj(env):
    import mujoco
    rs = raw(env); return mujoco, rs.sim.model._model, rs.sim.data._data


def mj_state(env):
    mujoco, m, d = mj(env); spec = mujoco.mjtState.mjSTATE_INTEGRATION
    st = np.zeros(mujoco.mj_stateSize(m, spec)); mujoco.mj_getState(m, d, st, spec); return st


def snapshot(env):
    """Complete snapshot: MuJoCo integration state (with solver warm start and ctrl), a copy of MjData (for the accelerations), body poses in the model, Python state, and the raw observation at that moment."""
    mujoco, m, d = mj(env)
    return {"data": copy.copy(d), "mj": mj_state(env), "body_pos": m.body_pos.copy(), "body_quat": m.body_quat.copy(),
            "py": [(o, {k: copy.deepcopy(v) for k, v in vars(o).items() if _plain(v) or (type(o).__name__ == "Observable" and isinstance(v, np.ndarray))})
                   for o in _walk(env) if type(o).__name__ not in SKIP_TYPES],   # images cached by the observables are saved whatever their size
            "raw_obs": copy.deepcopy(list(env.current_raw_obs))}


def restore(env, s):
    """Go back to a snapshot and return the observation the policy saw at that moment (the saved raw observation; nothing is rendered again). Only valid within the same episode, because a reset builds new objects."""
    mujoco, m, d = mj(env)
    m.body_pos[:] = s["body_pos"]; m.body_quat[:] = s["body_quat"]
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    mujoco.mj_setState(m, d, s["mj"], spec); mujoco.mj_forward(m, d)      # recompute every derived quantity from the state
    mujoco.mj_setState(m, d, s["mj"], spec)                              # mj_forward changes the solver warm start, so write the saved values again
    for k in ("qacc", "qacc_smooth", "act_dot"):                        # the Python binding has no mj_copyData: copy back the accelerations that carry over to the next step
        getattr(d, k)[:] = getattr(s["data"], k)
    for o, kv in s["py"]:
        for k, v in kv.items():
            try: setattr(o, k, copy.deepcopy(v))
            except Exception: pass
    env.current_raw_obs = copy.deepcopy(s["raw_obs"])
    return env._wrap_obs(env.current_raw_obs)


def rerender(env):
    """Render the observation again from the current state. Only for checking that the images after a restore equal the saved ones; it changes the timing of the observables, so restore once more afterwards."""
    c = env.env.e; c._post_process(); c._update_observables(force=True)
    return env._wrap_obs([c.env._get_observations()])
