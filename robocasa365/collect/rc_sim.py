"""Snapshot / restore of the in-process RoboCasa365 simulation, policy state, proprioceptive observation and scripted interventions (used by gen_branches_rc and closed_loop_rc).
Runs in the simulator environment only (numpy / mujoco / robosuite / robocasa); builds no model and uses no GPU itself (the rendering GPU is given by MUJOCO_EGL_DEVICE_ID).

snapshot / restore - branches must start again from the same state, so everything that influences the later trajectory is stored:
  1) MuJoCo state: mj_getState(mjSTATE_INTEGRATION) = time, qpos, qvel, act, qacc_warmstart, ctrl, external forces, mocap, eq_active, userdata, plugin state.
     Restore: setState -> mj_forward (derived quantities agree with qpos) -> setState again (mj_forward overwrites qacc_warmstart, which must be put back; robosuite uses
     step1/step2 of lite_physics, and step1 recomputes the position-dependent quantities). SUP_RC_SNAP=copydata copies the whole mjData instead (mj_copyData; needs much memory).
  2) Python state: attributes with plain values (numbers, strings, numpy arrays, random generators and containers of these) of the robosuite / robocasa objects, e.g.
     env.timestep / cur_time / rng, current_action of the gripper (actions of the Panda gripper accumulate), controller targets, observable caches, state of the fixtures
     (such as microwave._turned_on), counters in update_state of composite tasks. The attributes are followed from the gym wrapper on (depth <= 6, robosuite / robocasa classes only,
     without MjSim and renderers) and stored with deepcopy; restore copies them again, so a snapshot can be restored many times; plain attributes that appeared later are deleted.
  2b) Fields of MjModel that change at run time (e.g. geom_rgba or visibility of water and indicator lights) are not part of mjData: they are copied (except large static fields such as
     meshes and textures) and written back where they changed. Without them the physics is identical after a restore, but the images differ from the first step on.
  3) Policy side (PolicyState): queue of planned actions, queues of past observations (3 images + 14-dim state, length (4-1)*2+1=7), last observation.
     Random stream: the server seeds the policy noise with sup_seed of the request (xr_server.py), seed = crc32(stream name) + 7919 x number of the call.
     Stream names: "<id>/trunk" for the trunk, "<id>/<checkpoint step>/<intervention>/<ci>/<j>" for branches.
Determinism assumes: same process, same MuJoCo version, single-threaded physics, same GPU type and input shapes for the policy. GPU rendering is not bit-reproducible.
"""
import collections, copy, zlib

import numpy as np

STEP_M = 0.05            # largest displacement for end-effector action 1.0 (output_max=0.05 m in default_pandaomron.json, input frame: base)
STALL_CM = 1.5           # stall: net displacement of end effector (relative to the base) and of the base both < 1.5 cm in the last 48 steps
STALL_WIN = 48
CAMERA_KEYS = ("video.robot0_agentview_left", "video.robot0_agentview_right", "video.robot0_eye_in_hand")
_SKIP_MOD = ("robosuite.utils.binding_utils", "robosuite.renderers", "robosuite.utils.mjcf_utils", "mujoco")
_PLAIN = (bool, int, float, complex, str, bytes, type(None), np.ndarray, np.generic, np.random.Generator, np.random.RandomState, np.random.BitGenerator)


def stream_seed(stream, n_call):
    return (zlib.crc32(stream.encode()) + 7919 * int(n_call)) % (2 ** 31 - 1)


# ================================================================ snapshot / restore
def _is_plain(v, d=0):
    if isinstance(v, _PLAIN): return not (isinstance(v, np.ndarray) and v.dtype == object)
    if d >= 4: return False
    if isinstance(v, (list, tuple, set, frozenset, collections.deque)): return len(v) <= 100000 and all(_is_plain(x, d + 1) for x in v)
    if isinstance(v, dict): return all(isinstance(k, (str, int, float, tuple, bool)) and _is_plain(x, d + 1) for k, x in v.items())
    return False


def _ours(o):
    m = type(o).__module__ or ""
    return m.startswith(("robosuite", "robocasa")) and not m.startswith(_SKIP_MOD) and hasattr(o, "__dict__")


def stateful_objects(genv, depth=6):
    """Follow the attributes (also elements of dicts / lists) from the gym wrapper on and collect the robosuite / robocasa objects (no duplicates, depth <= depth). The controllers are at level 4 (wrapper -> env -> robot -> composite_controller -> part_controllers), so depth must be at least 4."""
    seen = {}; frontier = [genv]
    for _ in range(depth + 1):
        nxt = []
        for o in frontier:
            if id(o) in seen: continue
            seen[id(o)] = o
            for v in list(vars(o).values()):
                vs = list(v.values()) if isinstance(v, dict) else (list(v) if isinstance(v, (list, tuple)) else [v])
                for x in vs[:2000]:
                    if _ours(x) and id(x) not in seen: nxt.append(x)
        frontier = nxt
    return list(seen.values())


def _mj(env):
    import mujoco
    return mujoco, env.sim.model._model, env.sim.data._data


SNAP_MODE = __import__("os").environ.get("SUP_RC_SNAP", "state")   # state (default) / copydata (copy of the whole mjData, much memory)


_MODEL_FIELDS = {}
_MODEL_SKIP = ("mesh_", "tex_", "skin_", "hfield_", "flex_", "name_", "names", "paths", "text_", "tuple_", "plugin", "bvh_", "oct_")


def model_fields(m):
    """Array fields of MjModel that may change at run time (update_state of fixtures changes visibility / colours, e.g. water or lights; these are not in mjData:
    the physics is the same but the rendering is not). Large static fields (meshes, textures, names) are skipped. Cached by id(m)."""
    k = id(m)
    if k not in _MODEL_FIELDS:
        out = []
        for nm in dir(m):
            if nm.startswith("_") or nm.startswith(_MODEL_SKIP): continue
            try: v = getattr(m, nm)
            except Exception: continue  # noqa: BLE001
            if isinstance(v, np.ndarray) and v.dtype != object and 0 < v.size <= 2_000_000: out.append(nm)
        _MODEL_FIELDS[k] = out
    return _MODEL_FIELDS[k]


class Snapshot:
    __slots__ = ("phys", "data", "py", "model", "n_objs", "nbytes")


def snapshot(genv, objs=None):
    """Full snapshot: MuJoCo integration state + plain Python attributes. objs can be the cached result of stateful_objects (the set of objects of an env does not change)."""
    mujoco, m, d = _mj(genv.env); spec = mujoco.mjtState.mjSTATE_INTEGRATION
    st = np.empty(mujoco.mj_stateSize(m, spec)); mujoco.mj_getState(m, d, st, spec); dc = None
    if SNAP_MODE == "copydata": dc = mujoco.MjData(m); mujoco.mj_copyData(dc, m, d)
    objs = objs if objs is not None else stateful_objects(genv); py = []; nb = st.nbytes + (int(getattr(dc, "narena", 0)) if dc is not None else 0)
    for o in objs:
        attrs = {k: copy.deepcopy(v) for k, v in vars(o).items() if _is_plain(v)}
        nb += sum(v.nbytes for v in attrs.values() if isinstance(v, np.ndarray))
        py.append((o, attrs))
    mf = {nm: np.array(getattr(m, nm), copy=True) for nm in model_fields(m)}; nb += sum(v.nbytes for v in mf.values())
    s = Snapshot(); s.phys = st; s.data = dc; s.py = py; s.model = mf; s.n_objs = len(objs); s.nbytes = nb
    return s


def restore(genv, snap):
    mujoco, m, d = _mj(genv.env); spec = mujoco.mjtState.mjSTATE_INTEGRATION
    for o, attrs in snap.py:
        cur = vars(o)
        for k in [k for k, v in cur.items() if k not in attrs and _is_plain(v)]: delattr(o, k)
        for k, v in attrs.items(): setattr(o, k, copy.deepcopy(v))
    for nm, v in snap.model.items():   # write back only the model fields that changed
        cur = getattr(m, nm)
        if not np.array_equal(cur, v): np.copyto(cur, v)
    if snap.data is not None: mujoco.mj_copyData(d, m, snap.data); return
    # mj_forward overwrites qacc_warmstart with the current qacc (robosuite uses step1/step2 of lite_physics and has no full forward before a step),
    # so setState is called once more after the forward pass (which makes derived quantities agree with qpos) to put back the integration state exactly.
    mujoco.mj_setState(m, d, snap.phys, spec); mujoco.mj_forward(m, d); mujoco.mj_setState(m, d, snap.phys, spec)


def phys_digest(genv):
    """Digest of the physical state (crc32 of qpos / qvel / time), for determinism tests."""
    _, _, d = _mj(genv.env)
    return zlib.crc32(np.ascontiguousarray(d.qpos).tobytes() + np.ascontiguousarray(d.qvel).tobytes() + np.float64(d.time).tobytes())


# ================================================================ policy state
class PolicyState:
    """Client state of the loop in the policy's evaluation script (entry.evaluate_task): observation history and planned actions. copy() gives a copy that can advance on its own (the arrays are never changed in place)."""

    def __init__(self, obs=None, obs_history=4, obs_interval=2, to_state=None):
        self.h, self.iv = obs_history, obs_interval; self.qlen = (obs_history - 1) * obs_interval + 1
        self.to_state = to_state; self.img = {k: collections.deque(maxlen=self.qlen) for k in CAMERA_KEYS}
        self.st = collections.deque(maxlen=self.qlen); self.plan = collections.deque(); self.last = None
        if obs is not None: self.push(obs)

    def push(self, obs):
        for k in CAMERA_KEYS: self.img[k].append(np.ascontiguousarray(obs[k], dtype=np.uint8))
        self.st.append(self.to_state(obs)); self.last = obs

    def copy(self):
        c = PolicyState.__new__(PolicyState); c.h, c.iv, c.qlen, c.to_state = self.h, self.iv, self.qlen, self.to_state
        c.img = {k: collections.deque(v, maxlen=self.qlen) for k, v in self.img.items()}; c.st = collections.deque(self.st, maxlen=self.qlen)
        c.plan = collections.deque(self.plan); c.last = self.last; return c

    def history(self, sample_history):
        return sample_history(self.st, self.h, self.iv), {k: sample_history(q, self.h, self.iv) for k, q in self.img.items()}


def proprio(obs):
    """Proprioception (part of the policy observation): end-effector position relative to the base, gripper qpos, base position."""
    return (np.asarray(obs["state.end_effector_position_relative"], dtype=np.float64).reshape(-1)[:3],
            np.asarray(obs["state.gripper_qpos"], dtype=np.float64).reshape(-1),
            np.asarray(obs["state.base_position"], dtype=np.float64).reshape(-1)[:3])


class Tracker:
    """Progress statistics from proprioception and the policy's own gripper commands only: displacement of end effector / base, open-close switches, policy calls. Has copy()."""

    def __init__(self, obs):
        e, g, b = proprio(obs); self.eef = [e]; self.base = [b]; self.width = float(np.sum(np.abs(g)))
        self.n_calls = 0; self.n_switch = 0; self.gcmd = 0.0

    def copy(self):
        c = Tracker.__new__(Tracker); c.eef = list(self.eef); c.base = list(self.base); c.width = self.width
        c.n_calls, c.n_switch, c.gcmd = self.n_calls, self.n_switch, self.gcmd; return c

    def on_step(self, act, obs, scripted=False):
        e, g, b = proprio(obs); self.eef.append(e); self.base.append(b); self.width = float(np.sum(np.abs(g)))
        if not scripted:
            closed = float(act[6]) >= 0.5
            if closed != (self.gcmd >= 0.5): self.n_switch += 1
            self.gcmd = float(act[6])
        else:
            self.gcmd = float(act[6])

    def move_cm(self, seq, k):
        if len(seq) < 2: return 0.0
        return round(100 * float(np.linalg.norm(seq[-1] - seq[max(0, len(seq) - 1 - k)])), 2)

    def stalled(self, steps, last_ck):
        return (steps >= STALL_WIN and steps - last_ck >= STALL_WIN and self.move_cm(self.eef, STALL_WIN) < STALL_CM
                and self.move_cm(self.base, STALL_WIN) < STALL_CM)

    def observe(self, step, cap):
        """Observation used in the prompt (no simulator state)."""
        return {"progress": {"step": int(step), "cap": int(cap), "n_vla_calls": self.n_calls, "eef_move_cm_48": self.move_cm(self.eef, 48),
                             "eef_move_cm_96": self.move_cm(self.eef, 96), "base_move_cm_96": self.move_cm(self.base, 96), "n_gripper_switch": self.n_switch},
                "gripper": {"closed": bool(self.gcmd >= 0.5), "width": round(self.width, 4)},
                "eef": [round(float(v), 4) for v in self.eef[-1]], "base": [round(float(v), 4) for v in self.base[-1]]}


def oracle(genv):
    """Simulator state for labels only (never in a prompt): success, body positions of the objects (only for the near-identical-state check of decision-flip pairs)."""
    env = genv.env; out = {"success": None, "obj_pos": {}}
    try: out["success"] = bool(env._check_success())
    except Exception: pass  # noqa: BLE001
    try:
        for nm in sorted(getattr(env, "objects", {}) or {}):
            bid = env.obj_body_id[nm] if hasattr(env, "obj_body_id") else env.sim.model.body_name2id(env.objects[nm].root_body)
            out["obj_pos"][nm] = [round(float(v), 4) for v in env.sim.data.body_xpos[bid]]
    except Exception as e:  # noqa: BLE001
        out["obj_pos_error"] = repr(e)[:120]
    return out


# ================================================================ execution
class Runner:
    """One step of the gym wrapper (convert_action of the benchmark -> env.step) plus the update of PolicyState / Tracker. step returns (obs, success, done)."""

    def __init__(self, genv, convert_action):
        self.genv = genv; self.convert = convert_action

    def step(self, act, ps, tr, scripted=False):
        a = np.asarray(act, dtype=np.float32)
        obs, _, done, trunc, info = self.genv.step(self.convert(a))
        ps.push(obs); tr.on_step(a, obs, scripted)
        return obs, bool(info.get("success", False)) or False, bool(done or trunc)

    def go(self, ps, tr, steps, end, target, budget, tol=0.015):
        """P control of the end effector (relative to the base) to target, gripper open, base fixed; stops when it no longer gets closer. Returns (steps, ok)."""
        hs = []; ok = False
        for _ in range(budget):
            if ok or steps >= end: break
            err = np.asarray(target, dtype=np.float64) - proprio(ps.last)[0]; dd = float(np.linalg.norm(err))
            if dd < tol: break
            hs.append(dd)
            if len(hs) > 14 and hs[-15] - dd < 0.003: break
            a = np.zeros(12, dtype=np.float32); a[:3] = np.clip(err / STEP_M, -1, 1)   # a[6]=0 -> open; a[11]=0 -> arm mode (base fixed)
            _, s_ok, _ = self.step(a, ps, tr, scripted=True); steps += 1; ok = ok or s_ok
        return steps, ok

    def release(self, ps, tr, steps, end, n=6):
        ok = False
        for _ in range(n):
            if ok or steps >= end: break
            _, s_ok, _ = self.step(np.zeros(12, dtype=np.float32), ps, tr, scripted=True); steps += 1; ok = ok or s_ok
        return steps, ok

    def retry(self, ps, tr, steps, end, home):
        """Open the gripper, raise to at least the start height, move back to the end-effector position (relative to the base) of the episode start (proprioception only). Clears the planned actions. Returns (steps, ok)."""
        ps.plan.clear(); steps, ok = self.release(ps, tr, steps, end)
        if not ok:
            up = proprio(ps.last)[0].copy(); up[2] = max(up[2], home[2]); steps, ok = self.go(ps, tr, steps, end, up, 40)
        if not ok: steps, ok = self.go(ps, tr, steps, end, home, 60)
        return steps, ok
