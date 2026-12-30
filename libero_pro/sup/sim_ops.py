"""Scene readings and intervention motions on the in-process LIBERO-PRO environment (make_inproc in branch/br_env.py).
Branch collection and closed-loop evaluation share this file, so both use the same observation fields, the same checkpoint rule and the same
retry / pregrasp motions. Needs numpy and an environment object; builds no model and does not select a GPU (the caller does that with br_env.setup).

Fields of the observation obs (all read from the simulator, i.e. privileged state; see sup_common.PRIVILEGED_STATE):
  progress{step, cap, n_vla_calls, eef_move_cm_30, eef_move_cm_60, n_gripper_switch}, gripper{closed, width}, eef, holding,
  objects{BDDL name: pos, rel (to the gripper), dist, lift (since the start of the episode)}, scene{names: {BDDL name: display name}, movable: [...]}.
  Positions are in metres (world frame) unless the name says cm.
  obs never contains the BDDL goal (goal / goal_sat). oracle() returns it separately; it is only used for the label goal_frac, for the
  --goal-status ablation and for the bddl_oracle ablation.
"""
import numpy as np

import sup_common as SC

STEP_M = 0.0115          # largest end-effector move per step (metres)
STALL_CM = 1.5           # stall checkpoint: the end effector moved less than 1.5 cm net in the last 30 steps
MAX_NAMES = 16


class Scene:
    def __init__(self, env, BE, cap, lim):
        self.env = env; self.rs = BE.raw(env); self.cap = cap; self.lim = lim
        rs = self.rs
        movable = list(rs.objects_dict.keys())
        fixtures = [n for n in getattr(rs, "fixtures_dict", {}).keys() if not SC.is_table(n)]
        self.names = [n for n in movable + fixtures if n in rs.object_states_dict][:MAX_NAMES]   # objects of the scene (the goal is not used)
        self.movable = [n for n in movable if n in self.names]
        self.home = self.eef().copy(); self.pos0 = {nm: self.opos(nm) for nm in self.names}
        self.dmap = SC.display_names(self.names, {n: (None if p is None else [float(v) for v in p]) for n, p in self.pos0.items()})
        self.goal = [[str(x) for x in g] for g in rs.parsed_problem["goal_state"]]   # only for labels and ablations

    # ---------------- readings
    def eef(self): return np.array(self.env.current_raw_obs[0]["robot0_eef_pos"], dtype=np.float64)

    def opos(self, nm):
        try: return np.array(self.rs.object_states_dict[nm].get_geom_state()["pos"], dtype=np.float64)
        except Exception: return None  # noqa: BLE001

    def goal_sat(self):
        try: return [bool(self.rs._eval_predicate(g)) for g in self.goal]
        except Exception: return None  # noqa: BLE001

    def oracle(self):
        """BDDL goal and which of its conditions hold now (privileged task specification; by default in neither the prompt nor the candidates)."""
        return {"goal": self.goal, "goal_sat": self.goal_sat()}

    def observe(self, step, hist, n_calls, n_switch, gcmd):
        e = self.eef(); objs = {}
        for nm in self.names:
            p = self.opos(nm)
            if p is None: continue
            rel = p - e; p0 = self.pos0.get(nm)
            objs[nm] = {"pos": [round(float(v), 4) for v in p], "rel": [round(float(v), 4) for v in rel],
                        "dist": round(float(np.linalg.norm(rel)), 4), "lift": round(float(p[2] - p0[2]), 4) if p0 is not None else 0.0}
        closed = gcmd > 0; held = None
        if closed:
            c = [(o["dist"], nm) for nm, o in objs.items() if nm in self.movable and o["dist"] < 0.07 and o["lift"] > 0.02]
            held = min(c)[1] if c else None
        mv = lambda d: round(100 * float(np.linalg.norm(hist[-1] - hist[max(0, len(hist) - 1 - d)])), 2) if len(hist) > 1 else 0.0
        gq = self.env.current_raw_obs[0].get("robot0_gripper_qpos")
        return {"progress": {"step": step, "cap": self.cap, "n_vla_calls": n_calls, "eef_move_cm_30": mv(30), "eef_move_cm_60": mv(60), "n_gripper_switch": n_switch},
                "gripper": {"closed": bool(closed), "width": round(float(np.sum(np.abs(gq))), 4) if gq is not None else None},
                "eef": [round(float(v), 4) for v in e], "holding": held, "objects": objs,
                "scene": {"names": dict(self.dmap), "movable": list(self.movable)}}

    # ---------------- checkpoint rule (same as the trunk in pregrasp/collect_branches.py)
    @staticmethod
    def stalled(hist, steps, last_ck):
        return steps >= 30 and 100 * float(np.linalg.norm(hist[-1] - hist[-31])) < STALL_CM and steps - last_ck >= 30

    # ---------------- motions
    def step(self, a):
        o, _, term, _, _ = self.env.step(np.asarray(a, dtype=np.float32)[None]); return o, bool(np.asarray(term).any())

    def go(self, o, steps, ok, target, budget, tol=0.015, on_step=None):
        hs = []
        for _ in range(budget):
            if ok or steps >= self.lim: break
            err = np.asarray(target, dtype=np.float64) - self.eef(); d = float(np.linalg.norm(err))
            if d < tol: break
            hs.append(d)
            if len(hs) > 14 and hs[-15] - d < 0.003: break
            a2 = np.zeros(7, dtype=np.float32); a2[:3] = np.clip(err / STEP_M, -1, 1); a2[6] = -1.0
            o, s_ok = self.step(a2); steps += 1; ok = ok or s_ok
            if on_step: on_step(a2)
        return o, steps, ok

    def release(self, o, steps, ok, on_step=None):
        for _ in range(6):
            if ok or steps >= self.lim: break
            a2 = np.zeros(7, dtype=np.float32); a2[6] = -1.0; o, s_ok = self.step(a2); steps += 1; ok = ok or s_ok
            if on_step: on_step(a2)
        return o, steps, ok

    def retry(self, o, steps, on_step=None):
        """Open the gripper, lift, go back to the start position. Returns (o, steps, ok, None)."""
        o, steps, ok = self.release(o, steps, False, on_step)
        up = self.eef().copy(); up[2] = max(up[2], self.home[2]); o, steps, ok = self.go(o, steps, ok, up, 40, on_step=on_step)
        o, steps, ok = self.go(o, steps, ok, self.home, 60, on_step=on_step); return o, steps, ok, None

    def pregrasp(self, o, steps, nm, predz, on_step=None):
        """Open the gripper, lift to a safe height, move to predz metres above object nm (BDDL name). Returns (o, steps, ok, distance of the end effector from the target point in metres, or None)."""
        p = self.opos(nm) if nm else None
        if p is None: return o, steps, False, None
        o, steps, ok = self.release(o, steps, False, on_step)
        safe = max(float(self.eef()[2]), float(p[2]) + 0.15)
        up = self.eef().copy(); up[2] = safe; o, steps, ok = self.go(o, steps, ok, up, 40, on_step=on_step)
        o, steps, ok = self.go(o, steps, ok, [p[0], p[1], safe], 60, on_step=on_step)
        o, steps, ok = self.go(o, steps, ok, [p[0], p[1], float(p[2]) + predz], 40, on_step=on_step)
        return o, steps, ok, round(float(np.linalg.norm(self.eef() - np.array([p[0], p[1], p[2] + predz]))), 4)
