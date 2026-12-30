"""Camera-only pregrasp ("vpregrasp") for the RoboTwin branch-data generator: localisation client + executor.

ACTION PATH (everything this module reads to decide and execute the action):
  1. the task instruction text                               (-> Qwen: which object next; answer is a free phrase, no simulator object list)
  2. head camera RGB (320x240)                               (-> Qwen: 2D box of that phrase)
  3. head camera depth (renderer position buffer, -z in the camera frame) and that camera's intrinsic_cv / extrinsic_cv   (-> 3D point, table height)
  4. robot proprioception: arm joint state (planner start), end-effector pose (reporting where the gripper ended)
  5. constants that do not depend on the episode: table-top extent, pregrasp clearance, RoboTwin's fixed gripper orientations, the 0.12 m
     end-effector / grasp-point offset of the robot description
NOT read anywhere here: object poses, object names / ids / categories from the simulator, segmentation, goal predicates, success signals, expert plans.
(The only simulator "success" call is inside rt_sim._charge, the unchanged step-charging routine that retry and the old pregrasp also end with:
 it runs after the motion is finished and cannot influence it.)
Ground truth for error analysis is read only by vpg_gtlog.py, which this module calls once, after the decision is frozen; its return value is stored
under the key "gt_log" and never read again by any code here (set VPG_GTLOG=0 to switch it off: the action is the same with or without it).

Degrade rule: no phrase / no box / no depth / implausible point / planner failure -> the action does nothing (same as continue), charges 0 steps,
and records the reason in "why".
"""
import base64, hashlib, json, os, random, socket, time
import numpy as np
import transforms3d as t3d

import loc_cam as L

HERE = os.path.dirname(os.path.abspath(__file__))
ESTIMATOR = "median"          # fixed 2026-12-24 (see the header of gen_branches_vpg_c.py for the numbers)
PRE_DIS = 0.10                # gripper centre this far above the object (same clearance as the old pregrasp's pre_dis)
EE_BACK = 0.12                # RoboTwin: end-effector pose is 0.12 m behind the gripper centre along the approach (local x) axis (robot.py _trans_endpose)
TABLE_HALF_X, TABLE_HALF_Y = 0.60, 0.35      # table top is 1.2 m x 0.7 m centred at the world origin (_base_task.create_table_and_wall)
WS = {"x": (-TABLE_HALF_X + 0.10, TABLE_HALF_X - 0.10), "y": (-TABLE_HALF_Y - 0.02, TABLE_HALF_Y), "dz": (-0.02, 0.40), "table_z": (0.60, 0.90)}
#   x: the outer 10 cm of the table on each side are beside / behind the arm bases; y: table depth (+2 cm at the front edge);
#   dz: height above the depth-estimated table top; table_z: the search range of loc_cam.table_height
ORIENTS = {"left": ("top_down", "top_down_little_right"), "right": ("top_down", "top_down_little_left")}   # tried in this order; names from envs/_GLOBAL_CONFIGS.GRASP_DIRECTION_DIC
#   (the tilted fallback per arm is the one _base_task.choose_grasp_pose pairs with that arm)
SHA = {f: hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()[:16] for f in ("loc_cam.py", "vpg_arm.py", "vpg_gtlog.py", "vpg_server.py")}


def config(port):
    return {"estimator": ESTIMATOR, "pre_dis": PRE_DIS, "ee_back": EE_BACK, "workspace": WS, "orients": ORIENTS, "arm_rule": "left if predicted x < 0 else right",
            "camera": "head_camera rgb + position-buffer depth, intrinsic_cv, extrinsic_cv", "loc_port": int(port), "sha": SHA,
            "gtlog": os.environ.get("VPG_GTLOG", "1") != "0"}


# ---------------------------------------------------------------- Qwen client (text + image only)
def ask(port, payload, timeout=300.0):
    with socket.create_connection(("127.0.0.1", int(port)), timeout=timeout) as s:
        s.settimeout(timeout); s.sendall((json.dumps(payload) + "\n").encode()); buf = b""
        while not buf.endswith(b"\n"):
            c = s.recv(1 << 16)
            if not c: break
            buf += c
    return json.loads(buf.decode())


def _img(rgb):
    rgb = np.ascontiguousarray(np.asarray(rgb)[..., :3], dtype=np.uint8)
    return {"rgb": base64.b64encode(rgb.tobytes()).decode(), "shape": list(rgb.shape)}


def ask_phrase(port, instruction, rgb):
    """Which object should a gripper approach next? Inputs: instruction + head RGB. Returns (phrase | None, info)."""
    t = time.time()
    try:
        r = ask(port, dict(_img(rgb), mode="phrase", instruction=str(instruction)))
    except (OSError, ValueError) as e:
        return None, {"error": repr(e)[:200], "wall_s": round(time.time() - t, 2)}
    return r.get("phrase"), {"raw": r.get("raw"), "latency_s": r.get("latency_s"), "error": r.get("error"), "wall_s": round(time.time() - t, 2)}


# ---------------------------------------------------------------- camera
def head_rgbd(env):
    """Head camera RGB + depth + K + E, captured as in the localisation measurement.
    The numpy / python random states are restored afterwards, so this extra render leaves the random-lighting stream where it was
    (if the action then degrades to doing nothing, the policy's next frame is drawn with the same random numbers as on a continue branch)."""
    cams = env.cameras; cam = [c for c, n in zip(cams.static_camera_list, cams.static_camera_name) if n == "head_camera"][0]
    s_np = np.random.get_state(); s_py = random.getstate()
    try:
        env._update_render(); cam.take_picture(); col = cam.get_picture("Color"); pos = cam.get_picture("Position")
    finally:
        np.random.set_state(s_np); random.setstate(s_py)
    rgb = (col[..., :3] * 255).clip(0, 255).astype(np.uint8); depth = (-pos[..., 2] * (col[..., 3] > 0.5)).astype(np.float64)
    return rgb, depth, np.asarray(cam.get_intrinsic_matrix(), float), np.asarray(cam.get_extrinsic_matrix(), float)


def clearance_top(box, depth, K, E):
    """95th percentile of world z over the central half of the box (the same pixels the 'median' estimator uses): how high the thing under the gripper reaches."""
    H, W = depth.shape; x1, x2 = sorted((box[0] * W / 1000, box[2] * W / 1000)); y1, y2 = sorted((box[1] * H / 1000, box[3] * H / 1000))
    uc, vc = (x1 + x2) / 2, (y1 + y2) / 2; a, b = (x2 - x1) / 4, (y2 - y1) / 4
    ul, uh = max(int(np.floor(uc - a)), 0), min(int(np.ceil(uc + a)), W); vl, vh = max(int(np.floor(vc - b)), 0), min(int(np.ceil(vc + b)), H)
    s = depth[vl:max(vh, vl + 1), ul:max(uh, ul + 1)]; vv, uu = np.nonzero(s > 0)
    if not len(vv): return None
    return float(np.percentile(L.backproject(uu + ul, vv + vl, s[vv, uu], K, E)[:, 2], 95))


# ---------------------------------------------------------------- decision (no simulator object state)
def decide(env, phrase, port):
    """Returns the frozen decision dict. d["go"] is True only when a planner-checked target pose exists."""
    from envs._GLOBAL_CONFIGS import GRASP_DIRECTION_DIC
    d = {"phrase": phrase, "go": False, "why": None, "estimator": ESTIMATOR}
    if not phrase: d["why"] = "no_phrase"; return d
    t = time.time(); rgb, depth, K, E = head_rgbd(env); d["t_render_s"] = round(time.time() - t, 3)
    t = time.time()
    try:
        r = ask(port, dict(_img(rgb), mode="box", phrase=str(phrase)))
    except (OSError, ValueError) as e:
        d["why"] = "loc_server_error"; d["error"] = repr(e)[:200]; return d
    d["qwen_latency_s"] = r.get("latency_s"); d["qwen_wall_s"] = round(time.time() - t, 3); d["qwen_raw"] = r.get("raw"); box = r.get("box"); d["box"] = box
    if r.get("error"): d["why"] = "loc_server_error"; d["error"] = str(r["error"])[:200]; return d
    if not box: d["why"] = "no_box"; return d
    pred, n_fg, tz = L.estimate(box, depth, K, E); p = pred.get(ESTIMATOR); d["point"] = p; d["table_z_est"] = round(float(tz), 4)
    if p is None: d["why"] = "no_depth"; return d
    bad = []
    if not WS["table_z"][0] <= tz <= WS["table_z"][1]: bad.append("table_z")
    if not WS["x"][0] <= p[0] <= WS["x"][1]: bad.append("x")
    if not WS["y"][0] <= p[1] <= WS["y"][1]: bad.append("y")
    if not WS["dz"][0] <= p[2] - tz <= WS["dz"][1]: bad.append("z")
    if bad: d["why"] = "implausible_point:" + ",".join(bad); return d
    side = "left" if p[0] < 0 else "right"; d["side"] = side                      # arm choice: side of the table the predicted point is on
    top = clearance_top(box, depth, K, E); d["top_z"] = None if top is None else round(top, 4)
    tcp = np.array([p[0], p[1], max(p[2], tz, top if top is not None else -1.0) + PRE_DIS]); d["tcp_target"] = [round(float(x), 4) for x in tcp]
    plan = env.robot.left_plan_path if side == "left" else env.robot.right_plan_path; d["plan_tries"] = []; t = time.time()
    for name in ORIENTS[side]:
        q = np.asarray(GRASP_DIRECTION_DIC[name], float); R = t3d.quaternions.quat2mat(q)
        ee = tcp - R @ np.array([EE_BACK, 0.0, 0.0]); pose = [float(x) for x in ee] + [float(x) for x in q]
        try: status = str(plan(pose).get("status"))
        except Exception as e:  # noqa: BLE001
            status = "error:" + repr(e)[:80]
        d["plan_tries"].append([name, status])
        if status == "Success": d["orient"] = name; d["ee_target"] = [round(x, 4) for x in pose]; d["go"] = True; break
    d["t_plan_s"] = round(time.time() - t, 3)
    if not d["go"]: d["why"] = "plan_failed"
    return d


def tcp_of(ee_pose):
    p = np.asarray(ee_pose[:3], float); R = t3d.quaternions.quat2mat(np.asarray(ee_pose[3:7], float)); return p + R @ np.array([EE_BACK, 0.0, 0.0])


# ---------------------------------------------------------------- executor
def prim_vpregrasp(renv, d):
    """Open that arm's gripper -> planner move to the decided end-effector pose -> hand back. Charged through rt_sim._charge exactly like retry / old pregrasp."""
    import rt_sim as RS
    from envs.utils.action import ArmTag
    env = renv.env; side = d["side"]; arm = ArmTag(side); env.plan_success = True; t = time.time(); info = {"side": side}; phys0 = RS.phys_count(env)
    try:
        env.move(env.open_gripper(arm))
        env.move(env.move_to_pose(arm, list(d["ee_target"]))); info["plan"] = "ok" if env.plan_success else "plan_failed_exec"
        ee = env.get_arm_pose(side); tcp = tcp_of(ee); tgt = np.asarray(d["tcp_target"], float)
        info["tcp_after"] = [round(float(x), 4) for x in tcp]; info["miss_xy_m"] = round(float(np.linalg.norm((tcp - tgt)[:2])), 4)
        info["miss_m"] = round(float(np.linalg.norm(tcp - tgt)), 4)
        info["gripper_after"] = round(float(env.robot.get_left_gripper_val() if side == "left" else env.robot.get_right_gripper_val()), 3)
    except Exception as e:  # noqa: BLE001
        info["error"] = repr(e)[:200]
    env.plan_success = True; RS._charge(env, phys0, info); info["wall_s"] = round(time.time() - t, 2)
    return info


def apply(renv, st, run, port):
    """Counterpart of rt_sim.apply_intervention for arm 'vpregrasp'. run = (arm, phrase, ci, cand_source, None). Returns (changed_env, record)."""
    arm, phrase, ci, csrc, _ = run; env = renv.env; t = time.time()
    rec = {"step": int(env.take_action_cnt), "arm": arm, "cand": phrase, "ci": ci, "cand_source": csrc}
    d = decide(env, phrase, port)                                   # camera-only; frozen from here on
    if os.environ.get("VPG_GTLOG", "1") != "0":
        import vpg_gtlog                                             # logging only (ground truth); result is stored, never read
        frozen = json.loads(json.dumps(d)); gt = vpg_gtlog.log_truth(env, frozen)
        assert json.loads(json.dumps(d)) == frozen
    else:
        gt = None
    v = {k: d.get(k) for k in ("phrase", "box", "point", "table_z_est", "top_z", "side", "orient", "tcp_target", "ee_target", "plan_tries", "estimator",
                               "qwen_latency_s", "qwen_wall_s", "qwen_raw", "t_render_s", "t_plan_s", "error")}
    if not d["go"]:
        v.update(executed=False, why=d["why"], steps_charged=0, gt_log=gt, wall_s=round(time.time() - t, 2)); rec["vpg"] = v; rec["skipped"] = "vpregrasp_degraded:" + str(d["why"])
        return False, rec
    prim = prim_vpregrasp(renv, d)
    v.update(executed=prim.get("plan") == "ok", why=None if prim.get("plan") == "ok" else (prim.get("plan") or "exec_error"), steps_charged=int(prim.get("charged_steps") or 0),
             miss_xy_m=prim.get("miss_xy_m"), tcp_after=prim.get("tcp_after"), gt_log=gt, wall_s=round(time.time() - t, 2))
    rec["vpg"] = v; rec["prim"] = prim
    st["cur_instr"] = st["instr"]; st["revert_at"] = None
    st.setdefault("prim_charged", 0); st["prim_charged"] += int(prim.get("charged_steps") or 0)
    st.setdefault("prim_phys", 0); st["prim_phys"] += int(prim.get("phys_steps") or 0)
    return True, rec
