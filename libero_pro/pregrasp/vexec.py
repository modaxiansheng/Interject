"""Decision and motion of the camera-only pregrasp ("vpregrasp"). Used by collect_branches.py and by the closed-loop evaluation.
Everything the action path reads:
  1) the task instruction given to the policy (it may be a perturbed one);
  2) RGB and depth of the agentview camera, which is fixed in the scene (rs.sim.render, 768x768, flipped upright);
  3) the intrinsics and extrinsics of that camera (fovy, cam_xpos, cam_xmat) and its clipping planes (znear/zfar x extent);
  4) robot proprioception: end-effector position sc.eef(); robot base position rs.robots[0].base_pos (a constant of the robot);
  5) constants that do not depend on the episode (top of vloc.py and of this file).
Not read: object poses, names, classes, segmentation, goal predicates, success signals, expert trajectories. Of sim_ops.Scene only eef / release / go
are called (they only look at the end effector); opos / observe / oracle / goal_sat / names / dmap are not.
The error against the true object position is logged by vtruth.py after the action is fixed, and is never fed back.
"""
import os, time
import numpy as np
import vloc as VL
import sup_common as SC   # only ask_server is used (TCP client on this machine)

CAM = "agentview"; SIZE = 768
SAFE_DZ = 0.15      # safe height for the horizontal move: 15 cm above the bottom of the target (as p.z + 0.15 in sim_ops.Scene.pregrasp)
XY_TOL = 0.02       # only for the logged flag reached_xy (end effector within 2 cm of the commanded point, horizontally); does not change behaviour


def render(rs, mjt):
    """RGB, depth in metres and camera parameters of agentview. mjt = br_env.mj(env) = (mujoco, model, data)."""
    mujoco, m, d = mjt; t = time.time()
    rgb, dep = rs.sim.render(width=SIZE, height=SIZE, camera_name=CAM, depth=True); dt = time.time() - t
    rgb = np.ascontiguousarray(np.asarray(rgb)[::-1]); dep = np.asarray(dep)[::-1]
    ext = m.stat.extent; near = float(m.vis.map.znear * ext); far = float(m.vis.map.zfar * ext)
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, CAM)
    r = {"size": SIZE, "fovy": float(m.cam_fovy[cid]), "cam_pos": [float(x) for x in d.cam_xpos[cid]], "cam_mat": [float(x) for x in d.cam_xmat[cid]]}
    return r, rgb, VL.depth_to_z(dep, near, far), far, round(dt, 4)


def decide(sc, mjt, instruction, img_path, port, timeout=180.0):
    """Choose the target of vpregrasp in the current simulator state. port: the localiser server (vserve.py). Returns v (can be written as JSON):
      phrase / box1000 / point (predicted object point) / target = {"xy", "z_base"} or None / status = ok|degraded / why (reason) / qwen_latency_s / loc{...}.
    With target None the action becomes "do nothing" (the same as continue)."""
    v = {"phrase": None, "box1000": None, "point": None, "target": None, "status": "degraded", "why": None, "image": img_path, "estimator": VL.ESTIMATOR}
    t0 = time.time()
    try:
        r, rgb, Z, far, dt = render(sc.rs, mjt); v["render_s"] = dt; v["camera"] = r
        from PIL import Image
        os.makedirs(os.path.dirname(img_path), exist_ok=True); Image.fromarray(rgb).save(img_path)
        base = [float(x) for x in np.asarray(sc.rs.robots[0].base_pos)[:2]]; v["base_xy"] = [round(x, 4) for x in base]
        t = time.time(); rep = SC.ask_server(port, {"mode": "locate", "instruction": instruction, "image": img_path}, timeout=timeout); v["qwen_latency_s"] = round(time.time() - t, 3)
        for k in ("phrase", "phrase_raw", "box1000", "box_raw", "dt_phrase", "dt_box", "prompt_version"): v[k] = rep.get(k)
        if os.environ.get("SUP_VPG_TEST_DROP_BOX") == "1": v["box1000"] = None; v["test_forced"] = "drop_box"   # for tests only: act as if the model gave no box, to exercise the degraded path
        if rep.get("error"): v["why"] = "loc_server_error"; v["error"] = str(rep["error"])[:300]
        elif not v["phrase"]: v["why"] = "no_phrase"
        elif not v["box1000"]: v["why"] = "no_box"
        else:
            p, why, info = VL.localise(r, Z, v["box1000"], base, far); v["loc"] = info; v["why"] = why
            if p is not None:
                zb = max(float(info["z_lo"]), float(info["support_z"]))   # lowest visible point of the object, but not below the support surface, is taken as its bottom
                v["point"] = [round(float(x), 4) for x in p]; v["target"] = {"xy": [round(float(p[0]), 4), round(float(p[1]), 4)], "z_base": round(zb, 4)}; v["status"] = "ok"
    except (OSError, ValueError) as e:
        v["why"] = "loc_server_error"; v["error"] = repr(e)[:300]
    except Exception as e:  # noqa: BLE001  any error in rendering or estimation gives the degraded action, so that one branch cannot lose the whole trunk
        v["why"] = "loc_exception"; v["error"] = repr(e)[:300]
    if v["target"] is None: v["status"] = "degraded"
    v["decide_s"] = round(time.time() - t0, 3); return v


def execute(sc, o, steps, target, predz, on_step=None):
    """Open the gripper, lift to the safe height, move above target["xy"], go down to z_base + predz (metres). Same motion as sim_ops.Scene.pregrasp, with
    the object position replaced by the point from the camera. The steps count as usual (release up to 6 steps, the three moves up to 40/60/40 steps,
    all within lim). Returns (o, steps, ok, log)."""
    p = np.array([target["xy"][0], target["xy"][1], target["z_base"]], dtype=np.float64); e0 = sc.eef().copy()
    o, steps, ok = sc.release(o, steps, False, on_step)
    safe = max(float(sc.eef()[2]), float(p[2]) + SAFE_DZ)
    up = sc.eef().copy(); up[2] = safe; o, steps, ok = sc.go(o, steps, ok, up, 40, on_step=on_step)
    o, steps, ok = sc.go(o, steps, ok, [p[0], p[1], safe], 60, on_step=on_step)
    goal = np.array([p[0], p[1], float(p[2]) + predz]); o, steps, ok = sc.go(o, steps, ok, goal, 40, on_step=on_step)
    e = sc.eef(); mxy = float(np.hypot(e[0] - goal[0], e[1] - goal[1]))
    return o, steps, ok, {"commanded": [round(float(x), 4) for x in goal], "eef_start": [round(float(x), 4) for x in e0], "eef_end": [round(float(x), 4) for x in e],
                          "miss_m": round(float(np.linalg.norm(e - goal)), 4), "miss_xy_m": round(mxy, 4), "reached_xy": bool(mxy <= XY_TOL)}
