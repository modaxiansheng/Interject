"""Common simulator side of RoboTwin 2.0 (only imported in the RoboTwin environment: sapien / numpy / the official evaluation module). Used by the branch generator and
the closed loop, so that both build the environment, run the expert check, make the instruction, execute chunks, run interventions and read the supervisor observation with the same code.

Everything of the official scripts/eval_policy_xpolicylab.py is imported, not changed: load_task_args / class_decorator / build_instruction /
robotwin_obs_to_xpolicylab / xpolicylab_action_to_robotwin / normalize_action_chunk / prepare_policy_case / reset_policy / notify_trial_end.

Two differences from the official episode loop (both can be switched off):
  1. render="chunk" (default): after each step inside a chunk the official loop calls get_obs() (full ray-traced rendering of three cameras) and update_obs, but the policy
     server keeps only the last observation and the loop calls get_obs again before the next get_action, so these 49 renderings change no action. Here the steps
     inside a chunk call only _update_render() (the first call in get_obs: it updates the poses of the render bodies and, with random lights, uses the same number of
     numpy random numbers); no picture is taken and no update_obs is sent.
     render="full" is the official order, line by line (used to check that the actions of both ways are bit-identical).
  2. Policy noise: this project's policy server (policy_server_sup.py) sets the torch random state from (noise key, index) before every get_action, so the same state
     with the same noise key gives the same action chunk; the plain arm and the supervisor arm use the same rule (the official code has one continuous noise stream).

Save / restore: SAPIEN 3 has no scene snapshot that keeps contact caches, solver warm start and renderer state. A checkpoint is restored by "rebuild with the same seed +
replay the trunk actions" (replay_to): setup_demo(seed), then the executed joint actions chunk by chunk (take_action: TOPP + physics steps, the same calls in the same order);
between the steps inside a chunk _update_render() keeps the use of random numbers equal. Cost = physics + TOPP time up to the checkpoint (no inference).
"""
import hashlib
import os
import sys
import time

import numpy as np

RT = os.environ.get("RT_ROOT") or os.getcwd()
for _p in (RT, os.path.join(RT, "scripts")):
    if _p not in sys.path: sys.path.insert(0, _p)
import eval_policy_xpolicylab as EP  # noqa: E402  official module, used as it is
from envs.utils.action import Action, ArmTag  # noqa: E402
from envs.utils.actor_utils import Actor  # noqa: E402
from envs.utils.create_actor import UnStableError  # noqa: E402

import rt_common as RC  # noqa: E402

POLICY_NAME = "LingBot_VLA_rep"
CKPT_NAME = "lingbot-vla-4b-posttrain-robotwin"
FREQ = 30
# step budget of a scripted intervention (retry / pregrasp): by default the physics steps are converted to policy steps and charged (SUPRT_PRIM_CHARGE=phys):
#   charged steps = ceil(physics steps of the intervention / mean physics steps per policy action in this episode), at least 1;
#   SUPRT_PRIM_CHARGE=<N> gives the older rule (always N steps). Every intervention records phys_steps / charged_steps / phys_per_policy_step.
PRIM_CHARGE = os.environ.get("SUPRT_PRIM_CHARGE", "phys")
PHYS_PER_STEP_FALLBACK = float(os.environ.get("SUPRT_PHYS_PER_STEP", "0"))   # ratio used when the episode has no policy step yet (0 = 1 physics step counts as 1 step, conservative)
PRE_DIS = 0.10


# ================================================================ policy client (talks to policy_server_sup.py)
class Policy:
    """One client = one session of the server (unique evaluation_id); the task name of a session is fixed, so every trunk / every closed-loop task makes its own client."""

    def __init__(self, port, tag):
        self.port = int(port); self.tag = tag
        self.usr = {"protocol": "ws", "host": "127.0.0.1", "port": self.port,
                    "evaluation_id": "suprt-%s-%d-%d" % (tag, os.getpid(), int(time.time() * 1000)), "trial_id": "suprt-%s" % tag,
                    "action_case_id": "suprt-%s-case" % tag}
        self.c = EP.build_policy_client(self.usr); self.n_infer = 0; self.t_infer = 0.0; self.key = None; self.idx = 0

    def begin(self, task, seed, instr, key, idx0=0):
        EP.prepare_policy_case(self.c, task, seed, instr, "joint"); EP.reset_policy(self.c); self.set_noise(key, idx0)

    def set_noise(self, key, idx0):
        r = self.c.call(func_name="sup_set_noise", obs={"key": str(key), "idx": int(idx0)})
        if not (isinstance(r, dict) and r.get("key") == str(key) and int(r.get("idx", -1)) == int(idx0)):
            raise RuntimeError("the policy server does not know sup_set_noise (not policy_server_sup.py?) answer=%r" % (r,))
        self.key = str(key); self.idx = int(idx0)

    def act(self, obs, instr, env):
        t = time.time()
        self.c.call(func_name="update_obs", obs=EP.robotwin_obs_to_xpolicylab(obs, instruction=instr, env_idx=0, frequency=FREQ, task_env=env))
        chunk = EP.normalize_action_chunk(self.c.call(func_name="get_action"))
        self.n_infer += 1; self.idx += 1; self.t_infer += time.time() - t
        if len(chunk) == 0: raise RuntimeError("Policy returned an empty action chunk.")
        return chunk

    def update(self, obs, instr, env):   # only used with render=full (same as update_obs inside a chunk in the official loop)
        self.c.call(func_name="update_obs", obs=EP.robotwin_obs_to_xpolicylab(obs, instruction=instr, env_idx=0, frequency=FREQ, task_env=env))

    def end(self, task, seed, ok):
        EP.notify_trial_end(self.c, task, seed, ok)

    def close(self):
        try: EP.close_policy_client(self.c)
        except Exception: pass  # noqa: BLE001


# ================================================================ environment
class RTEnv:
    def __init__(self, task, cfg_name, test_num=100):
        usr = {"task_name": task, "task_config": cfg_name, "policy_name": POLICY_NAME, "ckpt_name": CKPT_NAME, "seed": 0}
        self.task = task; self.cfg_name = cfg_name; self.test_num = test_num
        self.args, _ = EP.load_task_args(usr)
        self.itype = EP.resolve_eval_instruction(usr, self.args); self.args["eval_instruction"] = self.itype
        self.args["eval_video_log"] = False; self.args["eval_mode"] = True; self.args["render_freq"] = 0
        self.env = EP.class_decorator(task); self.n_close = 0; self.clear_every = int(self.args.get("clear_cache_freq", 5))
        self.t_setup = 0.0; self.n_setup = 0

    def expert_check(self, seed):
        """Same as the expert check of the official loop: returns (ok, episode_info, reason)."""
        env = self.env
        try:
            env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **self.args); info = env.play_once(); env.close_env()
        except UnStableError:
            EP.safe_close_env(env); return False, None, "unstable"
        except Exception as e:  # noqa: BLE001
            EP.safe_close_env(env); return False, None, "expert_error: %s" % repr(e)[:200]
        if not (env.plan_success and env.check_success()): return False, info, "expert_failed"
        return True, info, None

    def instruction(self, info, seed):
        return EP.build_instruction(self.args, info or {"info": {}}, self.itype, self.test_num, seed)

    def setup(self, seed, now_id=0):
        t = time.time()
        self.env.setup_demo(now_ep_num=now_id, seed=seed, is_test=True, **self.args)
        self.t_setup += time.time() - t; self.n_setup += 1
        install_phys_counter(self.env)

    def close(self):
        self.n_close += 1
        try: self.env.close_env(clear_cache=(self.n_close % self.clear_every == 0))
        except Exception: EP.safe_close_env(self.env, clear_cache=True)  # noqa: BLE001

    @property
    def cap(self): return int(self.env.step_lim)

    @property
    def steps(self): return int(self.env.take_action_cnt)

    def done(self): return EP.is_episode_end(self.env)


class _StepCounter:
    """Wraps scene.step and counts physics steps (only counts; order and results of the calls do not change)."""

    def __init__(self, fn): self.fn = fn; self.n = 0

    def __call__(self, *a, **k):
        self.n += 1
        return self.fn(*a, **k)


def install_phys_counter(env):
    """Attached after every setup_demo (the scene is new). If the instance does not allow it, env._sup_phys=None and a scripted intervention is charged a fixed number of steps."""
    sc = env.scene
    cur = getattr(sc, "step", None)
    if isinstance(cur, _StepCounter): env._sup_phys = cur; return cur
    try:
        c = _StepCounter(cur); sc.step = c
        if sc.step is not c: raise AttributeError("not settable")
        env._sup_phys = c
    except Exception:  # noqa: BLE001
        env._sup_phys = None
    env._sup_policy_phys = 0; env._sup_policy_steps = 0
    return env._sup_phys


def phys_count(env):
    c = getattr(env, "_sup_phys", None)
    return None if c is None else int(c.n)


def _take(env, flat):
    """One step of a policy action (take_action); also adds up the physics steps of policy steps, used to convert the steps of a scripted intervention."""
    p0 = phys_count(env); c0 = int(env.take_action_cnt)
    env.take_action(flat, action_type="qpos")
    if p0 is not None and int(env.take_action_cnt) > c0:
        env._sup_policy_phys = getattr(env, "_sup_policy_phys", 0) + phys_count(env) - p0
        env._sup_policy_steps = getattr(env, "_sup_policy_steps", 0) + int(env.take_action_cnt) - c0


def proprio(env):
    """Proprioceptive part of the policy observation (same as the joint_action / endpose fields of get_obs), without rendering."""
    L = env.robot.get_left_arm_jointState(); R = env.robot.get_right_arm_jointState()
    return {"joint_action": {"left_arm": L[:-1], "left_gripper": L[-1], "right_arm": R[:-1], "right_gripper": R[-1], "vector": np.array(L + R)},
            "endpose": {"left_endpose": env.get_arm_pose("left"), "left_gripper": env.robot.get_left_gripper_val(),
                        "right_endpose": env.get_arm_pose("right"), "right_gripper": env.robot.get_right_gripper_val()}}


STATIC_NAMES = {"wall", "table", "ground", "floor"}


def scene_objects(env):
    """Objects that can be a pregrasp target: Actors of the task definition (attributes of the task class) with annotated contact points (for the executor; the supervisor sees only names).
    Not included: clutter (cluttered_*, distractors of the rand config that the task does not define) and wall / table / ground (create_box gives every box contact points, so the wall was once in the menu). Returns {key: Actor}."""
    out = {}
    for k, v in sorted(vars(env).items()):
        if k.startswith("cluttered") or k.startswith("_") or k in STATIC_NAMES: continue
        items = [(k, v)] if isinstance(v, Actor) else [("%s%d" % (k, i), x) for i, x in enumerate(v)] if isinstance(v, (list, tuple)) else []
        for kk, a in items:
            if not isinstance(a, Actor): continue
            try: n = len((a.config or {}).get("contact_points_pose") or [])
            except Exception: n = 0  # noqa: BLE001
            if n <= 0: continue   # static task objects (block of beat_block_hammer, bell of click_bell) are kept: moving above / in front of them is still useful
            try: nm = str(a.get_name()).lower()
            except Exception: nm = ""  # noqa: BLE001
            if nm in STATIC_NAMES: continue
            out[kk] = a
    return out


GENERIC_MODEL_NAMES = {"box", "cube", "cuboid", "cylinder", "sphere", "actor", "obj", "object", ""}


def object_names(objs):
    """Display name: model name without the number in front (020_hammer -> hammer); if the model has a generic shape name such as box / cylinder, the attribute name in the task class is used
    (the block of beat_block_hammer is a box and is shown as block); equal names get #k. Uses names only, no pose."""
    import re
    disp = {}
    for k, a in objs.items():
        try: nm = a.get_name()
        except Exception: nm = k  # noqa: BLE001
        nm = re.sub(r"^\d+_", "", str(nm))
        if nm.lower() in GENERIC_MODEL_NAMES: nm = k
        disp[k] = RC.obj_display(nm) if nm else RC.obj_display(k)
    cnt = {}
    for k in disp: cnt[disp[k]] = cnt.get(disp[k], 0) + 1
    seen = {}
    for k in disp:
        if cnt[disp[k]] > 1:
            seen[disp[k]] = seen.get(disp[k], 0) + 1; disp[k] = "%s #%d" % (disp[k], seen[disp[k]])
    return disp


def object_side(a):
    """RoboTwin's own convention (play_once of the tasks): left arm for an object with x < 0, otherwise right arm.
    Only the pregrasp executor uses it to choose the arm (like the grasp pose it is a privilege of the executor: perfect perception + planner); it never enters the supervisor observation, the menu or a training sample."""
    return "left" if float(a.get_pose().p[0]) < 0 else "right"


def all_actors(env):
    """For the state check: all Actors that are attributes of the task class (static objects and clutter of the rand config included), with or without grasp annotation."""
    out = {}
    for k, v in sorted(vars(env).items()):
        items = [(k, v)] if isinstance(v, Actor) else [("%s%d" % (k, i), x) for i, x in enumerate(v)] if isinstance(v, (list, tuple)) else []
        for kk, a in items:
            if isinstance(a, Actor): out[kk] = a
    return out


def fingerprint(env, objs=None):
    """Fingerprint of the state for checks (joints + poses of all Actors = privileged; only used to test whether the replayed state equals the trunk, never part of a prompt)."""
    p = proprio(env); parts = [np.asarray(p["joint_action"]["vector"], dtype=np.float64)]
    objs = objs if objs is not None else all_actors(env)
    for k in sorted(objs):
        ps = objs[k].get_pose(); parts += [np.asarray(ps.p, dtype=np.float64), np.asarray(ps.q, dtype=np.float64)]
    v = np.concatenate(parts)
    return {"sha": hashlib.sha256(v.tobytes()).hexdigest()[:16], "vec": v, "n_actors": len(objs)}


# ================================================================ execution chunk by chunk
def new_state(instr):
    return {"instr": instr, "cur_instr": instr, "revert_at": None, "chunks": [], "n_calls": 0, "bounds": [], "toggles": {"left": 0, "right": 0},
            "last_grip": None, "n_render": 0, "t_policy": 0.0, "t_sim": 0.0, "events": []}


def _note_grip(st, flat):
    g = {"left": float(flat[6]), "right": float(flat[13])}
    if st["last_grip"] is not None:
        for s in g:
            if (g[s] > 0.5) != (st["last_grip"][s] > 0.5): st["toggles"][s] += 1
    st["last_grip"] = g


def _boundary(env, st):
    p = proprio(env); e = p["endpose"]
    st["bounds"].append({"step": int(env.take_action_cnt), "eef": {"left": [float(x) for x in e["left_endpose"][:3]], "right": [float(x) for x in e["right_endpose"][:3]]},
                         "grip": {"left": float(e["left_gripper"]), "right": float(e["right_gripper"])}, "toggles": dict(st["toggles"])})


def motion(st, back):
    """Net end-effector motion (cm) of both arms in the last `back` chunks, and whether a gripper opened or closed."""
    b = st["bounds"]
    if len(b) <= back: return {"left": None, "right": None}, False
    cur, old = b[-1], b[-1 - back]
    mv = {s: round(100 * float(np.linalg.norm(np.subtract(cur["eef"][s], old["eef"][s]))), 2) for s in ("left", "right")}
    return mv, any(cur["toggles"][s] != old["toggles"][s] for s in ("left", "right"))


def sup_obs(env, st):
    """Supervisor observation (only what the policy sees; the instruction is passed separately): proprioception, progress, recent motion. Exactly the whitelisted fields of rt_common:
    no object name, pose or side (the names go separately to the proposer; the executor looks up pose / side when it acts, they are never in a prompt)."""
    p = proprio(env); e = p["endpose"]; m1, _ = motion(st, 1); m2, _ = motion(st, 2)
    arms = {}
    for s in ("left", "right"):
        arms[s] = {"gripper": round(float(e["%s_gripper" % s]), 3), "eef": [round(float(x), 4) for x in e["%s_endpose" % s][:3]],
                   "eef_quat": [round(float(x), 4) for x in e["%s_endpose" % s][3:7]],
                   "joints": [round(float(x), 4) for x in p["joint_action"]["%s_arm" % s]], "move_cm_1": m1[s], "move_cm_2": m2[s],
                   "n_toggle": int(st["toggles"][s])}
    return RC.check_supervisor_obs({"progress": {"step": int(env.take_action_cnt), "cap": int(env.step_lim), "n_calls": int(st["n_calls"])}, "arms": arms})


def run_policy(renv, pol, st, render="chunk", on_chunk=None, until=None):
    """Runs the VLA chunk by chunk to the end of the episode (success / step limit) or to step `until`. on_chunk(obs, st) is called at every chunk boundary before the inference
    (checkpoints / supervisor queries); it returns True if it changed the environment (a scripted intervention), then the observation is taken again. st["revert_at"]: step at which a subgoal ends; at the chunk boundary the original instruction comes back."""
    env = renv.env
    while not renv.done():
        if until is not None and env.take_action_cnt >= until: break
        _boundary(env, st)
        t = time.time(); obs = env.get_obs(); st["n_render"] += 1; st["t_sim"] += time.time() - t
        if on_chunk is not None and on_chunk(obs, st):
            if renv.done(): break
            _boundary(env, st); t = time.time(); obs = env.get_obs(); st["n_render"] += 1; st["t_sim"] += time.time() - t
        if st["revert_at"] is not None and env.take_action_cnt >= st["revert_at"]:
            st["cur_instr"] = st["instr"]; st["revert_at"] = None; st["events"].append({"step": int(env.take_action_cnt), "revert": True})
        t = time.time(); chunk = pol.act(obs, st["cur_instr"], env); st["t_policy"] += time.time() - t; st["n_calls"] += 1
        done_chunk = []; cur = obs; t = time.time()
        for i, a in enumerate(chunk):
            flat, _ = EP.xpolicylab_action_to_robotwin(a, action_type="joint", current_observation=cur)
            _take(env, flat); done_chunk.append(np.asarray(flat, dtype=np.float32)); _note_grip(st, flat)
            if env.eval_success: break
            if renv.done() or i + 1 == len(chunk) or (until is not None and env.take_action_cnt >= until): break
            if render == "full":
                cur = env.get_obs(); st["n_render"] += 1; pol.update(cur, st["cur_instr"], env)
            else:
                env._update_render(); cur = proprio(env)
        st["t_sim"] += time.time() - t; st["chunks"].append(done_chunk)
    return bool(env.eval_success)


def replay_to(renv, chunks, step, render_frames=True):
    """Replays the first chunks of the trunk (up to the chunk boundary `step`) to restore a checkpoint. The order of calls is that of run_policy(render=chunk): get_obs at the start of a chunk, _update_render between the steps.
    render_frames=True (default): get_obs() is really called at the start of every chunk (it takes pictures, about 0.35 s per chunk). Reason: with _update_render only and no picture at all the state fingerprint
    (joints + object poses) is bit-identical to the trunk, but the first picture taken at the checkpoint differs (the renderer has extra state for the first frame of a new scene) and so do the actions;
    with one picture per chunk everything is bit-identical (49 more pictures per chunk, as in the official loop, change no action: only the first frame matters). Returns the replay time in seconds."""
    env = renv.env; t = time.time(); n = 0
    for ch in chunks:
        if env.take_action_cnt >= step: break
        if render_frames: env.get_obs()
        else: env._update_render()
        for i, flat in enumerate(ch):
            _take(env, flat); n += 1
            if env.eval_success or renv.done() or i + 1 == len(ch): break
            env._update_render()
    if env.take_action_cnt != step: raise RuntimeError("replay ended at step %d, expected %d" % (env.take_action_cnt, step))
    return round(time.time() - t, 2)


def chunks_digest(chunks, start_step=0):
    """sha256 of the actions executed from start_step on (to check that a cont branch is bit-identical to the trunk)."""
    h = hashlib.sha256(); s = 0
    for ch in chunks:
        for a in ch:
            if s >= start_step: h.update(np.asarray(a, dtype=np.float32).tobytes())
            s += 1
    return h.hexdigest()[:16]


# ================================================================ scripted interventions (executor; pregrasp uses object poses of the simulator = perfect perception)
def _charge(env, phys0, info):
    """Charges steps by the real number of physics steps (see PRIM_CHARGE) and checks success once more at the end of the intervention (the official code checks only during the physics steps
    of take_action; a success reached during the intervention would not be seen by the official loop, so it is checked here before the VLA continues and recorded as success_after_prim)."""
    p1 = phys_count(env); n = None if (p1 is None or phys0 is None) else p1 - phys0
    pol_phys = getattr(env, "_sup_policy_phys", 0); pol_steps = getattr(env, "_sup_policy_steps", 0)
    ratio = (pol_phys / pol_steps) if pol_steps > 0 and pol_phys > 0 else (PHYS_PER_STEP_FALLBACK or 1.0)
    if PRIM_CHARGE == "phys" and n is not None:
        cost = max(1, int(np.ceil(n / ratio)))
    else:
        cost = int(PRIM_CHARGE) if PRIM_CHARGE.isdigit() else 50
        info["charge_fallback"] = True
    before = int(env.take_action_cnt)
    env.take_action_cnt = min(int(env.step_lim), before + int(cost))
    info.update(phys_steps=n, phys_per_policy_step=round(ratio, 3), charged_steps=int(env.take_action_cnt) - before, charge_rule=PRIM_CHARGE)
    if env.check_success(): env.eval_success = True; info["success_after_prim"] = True


def prim_retry(renv):
    """Open both grippers -> lift both arms by 5 cm -> move both arms back to the initial end-effector pose (planner). Returns a record of the execution."""
    env = renv.env; env.plan_success = True; t = time.time(); info = {}; phys0 = phys_count(env)
    try:
        env.move(env.open_gripper(ArmTag("left")), env.open_gripper(ArmTag("right")))
        env.move(env.move_by_displacement(ArmTag("left"), z=0.05), env.move_by_displacement(ArmTag("right"), z=0.05)); info["lift_ok"] = bool(env.plan_success)
        env.plan_success = True
        env.move(env.back_to_origin(ArmTag("left")), env.back_to_origin(ArmTag("right"))); info["home_ok"] = bool(env.plan_success)
    except Exception as e:  # noqa: BLE001
        info["error"] = repr(e)[:200]
    env.plan_success = True; _charge(env, phys0, info); info["wall_s"] = round(time.time() - t, 2)
    return info


def prim_pregrasp(renv, actor, side):
    """Open the gripper of the arm -> plan to the pre-grasp pose of the object's grasp annotation (RoboTwin's own choose_grasp_pose, 10 cm from the grasp point) -> back to the VLA."""
    env = renv.env; arm = ArmTag(side); env.plan_success = True; t = time.time(); info = {"side": side}; phys0 = phys_count(env)
    try:
        env.move(env.open_gripper(arm))
        res = env.choose_grasp_pose(actor, arm_tag=arm, pre_dis=PRE_DIS)
        pre = res[0] if res else None
        if pre is None: info["plan"] = "no_pose"
        else:
            env.move((arm, [Action(arm, "move", target_pose=pre)])); info["plan"] = "ok" if env.plan_success else "plan_failed"
            ee = np.asarray(env.get_arm_pose(side)[:3], dtype=np.float64); info["miss_m"] = round(float(np.linalg.norm(ee - np.asarray(pre[:3]))), 4)
    except Exception as e:  # noqa: BLE001
        info["error"] = repr(e)[:200]
    env.plan_success = True; _charge(env, phys0, info); info["wall_s"] = round(time.time() - t, 2)
    return info


def apply_intervention(renv, st, run, objs, subh):
    """Runs one intervention at a chunk boundary (cont does nothing). rephrase: the new instruction is used from now on; subgoal: the subgoal is used for subh steps, then the original instruction;
    retry / pregrasp: first the scripted motion (steps charged by physics steps, see _charge), then the VLA with the original instruction. Returns (was the environment changed, record).
    The arm of a pregrasp is looked up by the executor from the current object pose (object_side, a privilege of the executor, not in the observation / menu)."""
    arm, cand, ci, csrc, obj = run; env = renv.env; rec = {"step": int(env.take_action_cnt), "arm": arm, "cand": cand, "ci": ci, "cand_source": csrc}
    if arm == "cont": return False, rec
    if arm == "rephrase":
        st["cur_instr"] = cand; st["instr"] = cand; return False, rec   # the rephrased sentence replaces the original instruction until the end
    if arm == "subgoal":
        st["cur_instr"] = cand; st["revert_at"] = int(env.take_action_cnt) + int(subh); rec["revert_at"] = st["revert_at"]; return False, rec
    if arm == "retry":
        rec["prim"] = prim_retry(renv)
    elif arm == "pregrasp":
        if obj not in objs: rec["skipped"] = "pregrasp_object_unresolved"; return False, rec
        rec["obj"] = obj; rec["prim"] = prim_pregrasp(renv, objs[obj], object_side(objs[obj]))
    else:
        raise ValueError(arm)
    st["cur_instr"] = st["instr"]; st["revert_at"] = None
    st.setdefault("prim_charged", 0); st["prim_charged"] += int((rec.get("prim") or {}).get("charged_steps") or 0)
    st.setdefault("prim_phys", 0); st["prim_phys"] += int((rec.get("prim") or {}).get("phys_steps") or 0)
    return True, rec


def save_images(obs, path_prefix):
    """Pictures of the three cameras at a checkpoint (JPEG; used by the image supervisor, not read by the text supervisor)."""
    out = {}
    try:
        from PIL import Image
    except Exception:  # noqa: BLE001
        Image = None
    os.makedirs(os.path.dirname(path_prefix), exist_ok=True)
    for cam in ("head_camera", "left_camera", "right_camera"):
        try: rgb = np.asarray(obs["observation"][cam]["rgb"])
        except Exception: continue  # noqa: BLE001
        if Image is not None:
            p = "%s_%s.jpg" % (path_prefix, cam.split("_")[0]); Image.fromarray(rgb.astype(np.uint8)).save(p, quality=90)
        else:
            p = "%s_%s.npy" % (path_prefix, cam.split("_")[0]); np.save(p, rgb.astype(np.uint8))
        out[cam.split("_")[0]] = p
    return out


def own_gpu_check(expect_phys, stage):
    """Self-check with nvidia-smi pmon. The Vulkan instance of SAPIEN leaves an entry with a graphics context only (type G, no compute) on card 0;
    this is normal behaviour of the renderer. Rule: a compute context (type contains C) may only be on expect_phys, otherwise exit with WRONG_GPU. No entry in pmon is only a warning."""
    import subprocess
    me = os.getpid(); kids = {me}
    try:
        out = subprocess.run(["ps", "-eo", "pid=,ppid="], capture_output=True, text=True, timeout=20).stdout
        rel = [tuple(map(int, l.split())) for l in out.splitlines() if l.strip()]
        grew = True
        while grew:
            grew = False
            for pid, ppid in rel:
                if ppid in kids and pid not in kids: kids.add(pid); grew = True
        out = subprocess.run(["nvidia-smi", "pmon", "-c", "1"], capture_output=True, text=True, timeout=30).stdout
    except Exception as e:  # noqa: BLE001
        print("gpu check (%s) skipped: %r" % (stage, e), flush=True); return None
    ent = [(int(f[0]), f[2]) for f in (l.split() for l in out.splitlines()) if len(f) >= 3 and f[0].isdigit() and f[1].isdigit() and int(f[1]) in kids]
    print("gpu use by this worker (%s): %s expect compute on %s" % (stage, ent, expect_phys), flush=True)
    bad = [e for e in ent if "C" in e[1] and e[0] != int(expect_phys)]
    if bad: raise SystemExit("WRONG_GPU: %s (compute is only allowed on card %s)" % (bad, expect_phys))
    return ent
