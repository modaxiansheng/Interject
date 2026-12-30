"""vpregrasp for RoboCasa365: decide (camera only) and execute (Runner.go variant). Everything the action path reads:
instruction text; RGB + depth of robot0_agentview_left/right; their intrinsics/extrinsics; the pose of the mobile-base centre and of the arm base (robot kinematics); eef position (proprioception); constants.
truth() is for logging only and is called after the decision is fixed; its output is never returned to the action path."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vgate as VG
RES = 512; HOVER = 0.08; SAFE = 0.15; XY_TOL = 0.03
CAMS = {"left": "robot0_agentview_left", "right": "robot0_agentview_right"}


class ServerDead(SystemExit):
    """not an Exception: the generator's per-trunk `except Exception` cannot swallow it, the worker stops with code 3 and no record is written."""
    def __init__(self, what): print("SERVER_DEAD:", what, flush=True); super().__init__(3)


def loud(infer, ec):
    """policy server failure stops the worker (the stock generator would log an error per trunk and go on)."""
    ec.client.client_socket.settimeout(600)
    def f(ps, instr, seed):
        try: return infer(ps, instr, seed)
        except Exception as e: raise ServerDead("policy server: " + repr(e)[:300])  # noqa: BLE001
    return f


def check_cand(info):
    if info.get("llm_error"): raise ServerDead("candidate server: " + str(info["llm_error"])[:300])


def decide(genv, instruction, port, stem):
    from robosuite.utils import camera_utils as CU
    import sup_common as SC
    from PIL import Image
    t0 = time.time(); e = genv.env; sim = e.sim; d = sim.data._data; os.makedirs(os.path.dirname(stem), exist_ok=True); Z = {}; C = {}; path = {}; bad = []; ok = True
    for k, c in CAMS.items():
        for n in range(4):   # seen once in a test run: depth buffer with values outside [0, 1]; render again, then give up (gate refuses: bad_depth)
            rgb, dep = sim.render(width=RES, height=RES, camera_name=c, depth=True); dep = np.array(dep); good = bool(np.all((dep >= 0) & (dep <= 1)))
            if good: break
            f = dep[np.isfinite(dep)]; bad.append({"cam": k, "try": n, "n_nonfinite": int(dep.size - f.size), "n_out": int(((f < 0) | (f > 1)).sum()), "min": float(f.min()) if f.size else None, "max": float(f.max()) if f.size else None}); print("BAD_DEPTH", bad[-1], flush=True)
        ok &= good
        if not good: dep = np.clip(np.nan_to_num(dep, nan=1.0, posinf=1.0, neginf=0.0), 0, 1)
        Z[k] = np.asarray(CU.get_real_depth_map(sim, dep))[::-1].astype(np.float32).reshape(RES, RES)
        C[k] = (CU.get_camera_intrinsic_matrix(sim, c, RES, RES), CU.get_camera_extrinsic_matrix(sim, c)); path[k] = "%s_%s.png" % (stem, k); Image.fromarray(np.ascontiguousarray(rgb[::-1])).save(path[k])
    s = sim.model.site_name2id(e.robots[0].robot_model.base.correct_naming("center")); Rb = np.array(d.site_xmat[s]).reshape(3, 3); pb = np.array(d.site_xpos[s]); ab = np.array(d.body("robot0_link0").xpos)
    tr = time.time() - t0
    try: rep = SC.ask_server(port, {"mode": "locate", "instruction": instruction, **path}, timeout=300)
    except (OSError, ValueError) as x: raise ServerDead("localiser: " + repr(x)[:300])
    for k, p in path.items():   # lossless PNGs are only for the localiser; keep a small JPEG if asked
        if os.environ.get("VPG_SAVE_LOC") == "1": Image.open(p).save(p[:-4] + ".jpg", quality=85)
        os.remove(p)
    if rep.get("error") or "phrase" not in rep: raise ServerDead("localiser reply: " + str(rep)[:300])
    v = {"version": VG.VERSION, "pass": False, "phrase": rep["phrase"], "phrase_raw": rep["phrase_raw"], "box": rep["box"], "box_raw": rep["box_raw"], "prompt_version": rep["prompt_version"], "target_base": None, "depth_retries": bad}
    why = VG.phrase_ok(rep["phrase"], instruction); bl, br = rep["box"].get("left"), rep["box"].get("right"); why = why or VG.box_bad(bl) or VG.box_bad(br) or (None if ok else "bad_depth")
    if not why:
        pl, Pl = VG.box_points(*C["left"], Z["left"], bl); pr, Pr = VG.box_points(*C["right"], Z["right"], br); m = (pl + pr) / 2; reach = float(np.hypot(*(m - ab)[:2]))
        why = VG.gate(bl, br, pl, pr, reach); toB = lambda x: [round(float(q), 4) for q in Rb.T @ (np.asarray(x) - pb)]
        v.update(p_left=toB(pl), p_right=toB(pr), gap_xy_m=round(float(np.hypot(*(pl - pr)[:2])), 4), reach_m=round(reach, 4), point_world=[round(float(q), 4) for q in m])
        if not why:
            P = np.concatenate([Pl, Pr]); near = P[np.hypot(*(P - m)[:, :2].T) < VG.GAP_XY]; top = float(np.percentile(near[:, 2], 95)) if len(near) >= 10 else float(max(pl[2], pr[2]))
            q = np.array(toB(m)); v["target_base"] = [float(q[0]), float(q[1]), round(top - float(pb[2]), 4)]; v["pass"] = True   # xy of the point, z = visible top
    v.update(why=why, render_s=round(tr, 3), qwen_s=rep["dt"], decide_s=round(time.time() - t0, 3)); return v


def truth(genv, v):
    """logging only."""
    e = genv.env; out = {}; p = v.get("point_world")
    try:
        d = e.sim.data; L = []
        for nm in e.objects:
            try: lang = e.get_obj_lang(nm)
            except Exception: lang = nm  # noqa: BLE001
            L.append((nm, lang, np.array(d.body_xpos[e.obj_body_id[nm]])))
        ph = v.get("phrase") or ""; same = [x for x in L if x[1].lower() in ph or (ph and ph in x[1].lower())]; out["phrase_objects"] = [x[0] for x in same]
        if p is not None and L:
            er = lambda x: round(100 * float(np.hypot(*(x[2] - p)[:2])), 1); n = min(L, key=er); out.update(nearest=n[0], nearest_err_cm=er(n), phrase_err_cm=min(map(er, same)) if same else None)
    except Exception as x: out["error"] = repr(x)[:200]  # noqa: BLE001
    return out


def execute(run, ps, tr, steps, end, target, proprio):
    """open (<=6 steps), rise straight up (<=40), move above (<=60), lower to hover (<=40); base stays still, every step is charged to the episode budget. Then the caller lets the policy resume."""
    ps.plan.clear(); s0 = steps; e0 = proprio(ps.last)[0].copy(); x, y, top = target
    steps, ok = run.release(ps, tr, steps, end); up = proprio(ps.last)[0].copy(); up[2] = max(float(up[2]), top + SAFE)
    if not ok: steps, ok = run.go(ps, tr, steps, end, up, 40)
    e1 = proprio(ps.last)[0].copy()
    if not ok: steps, ok = run.go(ps, tr, steps, end, [x, y, max(float(e1[2]), top + SAFE)], 60)
    e2 = proprio(ps.last)[0].copy(); goal = np.array([x, y, top + HOVER]); over = float(np.hypot(*(e2 - goal)[:2])) <= XY_TOL
    if not ok and over: steps, ok = run.go(ps, tr, steps, end, goal, 40)   # lower only when really above the point
    e = proprio(ps.last)[0].copy(); r = lambda a: [round(float(q), 4) for q in a]
    return steps, ok, {"executed": True, "steps_charged": steps - s0, "commanded": r(goal), "eef_start": r(e0), "eef_up": r(e1), "eef_above": r(e2), "eef_end": r(e), "lowered": over,
                       "miss_xy_cm": round(100 * float(np.hypot(*(e - goal)[:2])), 2), "miss_3d_cm": round(100 * float(np.linalg.norm(e - goal)), 2), "reached": bool(np.linalg.norm(e - goal) <= XY_TOL), "success_during_motion": bool(ok)}
