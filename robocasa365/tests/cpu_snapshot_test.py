"""Determinism test of save / restore (short simulation, no rendering, no GPU: robosuite.make without camera observations and offscreen renderer).
For every task: reset(seed) -> 40 random steps -> save -> action sequence A for 60 steps (physics digest / success / timestep / accumulated gripper action are logged) ->
restore -> 30 steps of another sequence (to move away) -> restore -> A again, compared step by step; then restore once more (one saved state can be restored several times).
Two further checks: does restoring only the physics state, without the Python attributes, give a deviation (why the Python side is saved); does the proportional end-effector control used by retry converge (base frame, 0.05 m per unit).
Usage (simulator environment, CUDA_VISIBLE_DEVICES empty): python tests/cpu_snapshot_test.py [task ...]"""
import os, sys, time

T = os.path.dirname(os.path.abspath(__file__)); S = os.path.dirname(T); sys.path[:0] = [os.path.join(S, "collect"), os.path.join(S, "closed_loop")]
import numpy as np  # noqa: E402
import robosuite  # noqa: E402
import robocasa  # noqa: F401,E402
from robosuite.controllers import load_composite_controller_config  # noqa: E402
from robosuite.controllers.composite.composite_controller import HybridMobileBase  # noqa: E402
from robocasa.wrappers.gym_wrapper import PandaOmronKeyConverter as KC  # noqa: E402
import rc_sim  # noqa: E402


class Wrap:   # smallest stand-in for the gym wrapper (rc_sim reads the robosuite environment from .env)
    def __init__(self, env): self.env = env


def make(task, seed):
    env = robosuite.make(env_name=task, robots="PandaOmron", controller_configs=load_composite_controller_config(controller=None, robot="PandaOmron"),
                         has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, ignore_done=True, use_object_obs=True,
                         seed=7, obj_instance_split="pretrain", layout_ids=-2, style_ids=-2, translucent_robot=False)
    env.rng = np.random.default_rng(seed); env.reset(); return env


def env_action(env, a12):
    """12-dim action of the policy -> robosuite action vector (assembled as in RoboCasaGymEnv.step)."""
    d = KC.unmap_action({"action.end_effector_position": a12[0:3], "action.end_effector_rotation": a12[3:6], "action.gripper_close": a12[6:7],
                         "action.base_motion": a12[7:11], "action.control_mode": a12[11:12]})
    out = []
    for r in env.robots:
        cc = r.composite_controller; pf = r.robot_model.naming_prefix; act = np.zeros(cc.action_limits[0].shape)
        for pn in cc.part_controllers:
            s, e = cc._action_split_indexes[pn]; act[s:e] = d.pop(pf + pn)
        if isinstance(cc, HybridMobileBase): act[-1] = d.pop(pf + "base_mode")
        out.append(act)
    return np.concatenate(out)


def rand_actions(rng, n):
    a = rng.uniform(-1, 1, size=(n, 12)).astype(np.float32); a[:, 3:6] *= 0.3; a[:, 7:11] *= 0.5
    a[:, 6] = (rng.uniform(size=n) > 0.5).astype(np.float32); a[:, 11] = (rng.uniform(size=n) > 0.8).astype(np.float32); return a


def roll(env, acts):
    tr = []
    for a in acts:
        o, _, _, _ = env.step(env_action(env, a))
        g = env.robots[0].gripper
        ga = [float(np.sum(x.current_action)) for x in (g.values() if isinstance(g, dict) else [g]) if hasattr(x, "current_action")]
        tr.append((rc_sim.phys_digest(Wrap(env)), bool(env._check_success()), int(env.timestep), tuple(np.round(ga, 6)),
                   tuple(np.asarray(o["robot0_base_to_eef_pos"]).round(9))))
    return tr


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y: return i
    return None if len(a) == len(b) else min(len(a), len(b))


def test_task(task, seed=1000123):
    t0 = time.time(); env = make(task, seed); w = Wrap(env); rng = np.random.default_rng(0)
    roll(env, rand_actions(rng, 40)); objs = rc_sim.stateful_objects(w)
    ts = time.time(); snap = rc_sim.snapshot(w, objs); t_snap = time.time() - ts
    A = rand_actions(rng, 60); B = rand_actions(rng, 30)
    ref = roll(env, A)
    tr0 = time.time(); rc_sim.restore(w, snap); t_rest = time.time() - tr0
    roll(env, B); rc_sim.restore(w, snap); rep1 = roll(env, A)
    rc_sim.restore(w, snap); rep2 = roll(env, A)
    # comparison: restore the physics only (Python attributes keep their later values)
    rc_sim.restore(w, snap); roll(env, B)
    import mujoco
    m, d = env.sim.model._model, env.sim.data._data; mujoco.mj_setState(m, d, snap.phys, mujoco.mjtState.mjSTATE_INTEGRATION); mujoco.mj_forward(m, d)
    phys_only = roll(env, A)
    # proportional control used by retry: target = current end effector (base frame) + (-8, +5, +6) cm
    rc_sim.restore(w, snap); o = env._get_observations(force_update=True); e0 = np.asarray(o["robot0_base_to_eef_pos"], dtype=np.float64)
    tgt = e0 + np.array([-0.08, 0.05, 0.06]); errs = []
    for _ in range(80):
        cur = np.asarray(o["robot0_base_to_eef_pos"], dtype=np.float64)
        err = tgt - cur; errs.append(float(np.linalg.norm(err)))
        if errs[-1] < 0.015: break
        a = np.zeros(12, dtype=np.float32); a[:3] = np.clip(err / rc_sim.STEP_M, -1, 1); o, _, _, _ = env.step(env_action(env, a))
    res = {"task": task, "n_objs": snap.n_objs, "snap_mb": round(snap.nbytes / 2 ** 20, 2), "snap_s": round(t_snap, 3), "restore_s": round(t_rest, 3),
           "replay1_first_diff": first_diff(ref, rep1), "replay2_first_diff": first_diff(ref, rep2), "phys_only_first_diff": first_diff(ref, phys_only),
           "ref_success_any": any(x[1] for x in ref), "pctrl_err_cm": [round(100 * errs[0], 1), round(100 * errs[-1], 1)], "pctrl_steps": len(errs), "wall_s": round(time.time() - t0, 1)}
    env.close(); return res


if __name__ == "__main__":
    tasks = sys.argv[1:] or ["OpenCabinet", "TurnOnMicrowave", "PickPlaceCounterToSink"]
    allok = True
    for t in tasks:  # SUP_RC_SNAP=copydata tests the fallback
        r = test_task(t); print("SNAP", r, flush=True)
        good = r["replay1_first_diff"] is None and r["replay2_first_diff"] is None and r["pctrl_err_cm"][1] < 2.0
        allok &= good
    print("SNAPSHOT_DETERMINISM_OK" if allok else "SNAPSHOT_DETERMINISM_FAIL")
