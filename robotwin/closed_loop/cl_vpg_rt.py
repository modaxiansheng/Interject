"""RoboTwin 2.0 closed loop with the camera-only supervisor menu (continue / retry / rephrase / subgoal / camera-only pregrasp). 2026-12-24.

Uses closed_loop_rt.py and collect/{rt_sim,rt_common,vpg_arm}.py.
The episode loop (seeds, expert check, instruction, step limit, success, noise key, digest, resumable jsonl) is the one of closed_loop_rt.run;
`--arm none` is the plain-policy arm, `--arm sup` adds the supervisor. With a supervisor that always answers continue the two arms are bit-identical.

WHAT THE SUPERVISOR SIDE READS AT A QUERY (all of it):
  instruction text; robot proprioception + progress counters (rt_sim.sup_obs, whitelist of rt_common); the three camera RGB frames the policy
  just received (saved as JPEG like the training data, read by the image-mode server); for the pregrasp candidate: head RGB -> Qwen names the object
  (free phrase), head RGB + depth + camera matrices -> 3D point, arm planner feasibility (vpg_arm.decide); episode-independent constants.
NOT read / NOT sent: simulator object names (rt_sim.scene_objects is never called), object poses, ids, segmentation, goal predicates, success,
  expert plans. vpg_gtlog (ground-truth logging of the generator) is never imported here.
PROPOSER (rephrase / subgoal candidates): request mode "propose_cam" = instruction + the same proprioception / progress text (+ the camera images if the
  server runs with VPGCL_PROPOSE_IMG=1). No object list. Rule fallbacks (rt_common.rule_candidates with an empty object table) use the instruction only.
MENU: pregrasp is in the menu only if the pre-check at this moment returns go (phrase, box, depth, plausible point, planner success). This matches the
  training rows, where a pregrasp line exists only when the motion executed. If the supervisor picks it, the frozen pre-check decision is executed
  (vpg_arm.prim_vpregrasp); its steps are charged to the episode budget by rt_sim._charge, like retry.
GATE: gate_vpg (at most 3 queries and 1 intervention per episode, margin > tau; tau lives in the server, env UNI_TAU).

Seeds: official protocol = seeds from 100000 with the expert check (needs VPGCL_ALLOW_EVAL=1; cl_node.py sets it). --smoke = training tasks only and
  seeds 50000..50015 only (refuses held-out tasks and any other seed).
Usage (from the RoboTwin root, PY_ROBOTWIN; cl_node.py starts it):
  CUDA_VISIBLE_DEVICES=<card> python cl_vpg_rt.py run --task T --config clean|rand --arm none|sup --out F.jsonl --policy-port 18690 \
      [--sup-port S --loc-port 47831] [--pair-with <none arm jsonl>] [--smoke --seed0 50000] [--n 100] [--expert-cache C.jsonl] [--stop-file STOP]
"""
import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__)); SR = os.path.dirname(HERE)
for _p in (os.path.join(SR, "collect"), HERE):
    if _p not in sys.path: sys.path.insert(0, _p)
import rt_common as RC  # noqa: E402
import closed_loop_rt as CL  # noqa: E402  (load_done, expert_cached: unchanged)
import gate_vpg as GV  # noqa: E402

CODE_SHA = {f: hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()[:16] for f in ("cl_vpg_rt.py", "gate_vpg.py")}
SUBH = int(os.environ.get("SUPRT_SUBH", "100"))
SMOKE_SEEDS = (50000, 50015)
ARMS = ("cont", "retry", "rephrase", "subgoal", "vpregrasp")
ALLOWED = ("continue", "retry", "rephrase", "subgoal", "pregrasp")
VKEYS = ("phrase", "go", "why", "box", "point", "table_z_est", "top_z", "side", "orient", "tcp_target", "ee_target", "plan_tries", "estimator",
         "qwen_latency_s", "qwen_wall_s", "qwen_raw", "t_render_s", "t_plan_s", "error")


def cam_sender(imgs):
    """Proposer transport: rt_common.make_candidates builds the request; here the object list is dropped and the mode renamed, so the server
    cannot fall back to the old prompt with an object line. What goes out: instruction, whitelisted obs, n_samples, seed, kinds (+ image paths)."""
    def send(port, q, timeout=600.0):
        q2 = {k: q[k] for k in ("instruction", "obs", "n_samples", "seed", "kinds") if k in q}
        assert not q.get("objects"), "object names must not reach the proposer"
        q2["mode"] = "propose_cam"
        if imgs: q2["imgs"] = imgs
        return RC.ask_server(port, q2, timeout=timeout)
    return send


def precheck(VA, np, env, phrase, loc_port):
    """Camera-only feasibility pre-check = vpg_arm.decide (Qwen box on a fresh head RGB, depth, plausibility, arm planner). The numpy / python random
    states are restored afterwards so that a query which ends in continue leaves the episode exactly where the plain policy would be."""
    s_np = np.random.get_state(); s_py = random.getstate()
    try: return VA.decide(env, phrase, loc_port)
    finally: np.random.set_state(s_np); random.setstate(s_py)


def exec_vpregrasp(VA, renv, st, d, phrase, ci, csrc):
    """Execute the frozen pre-check decision (tail of vpg_arm.apply without a second decide and without the ground-truth log)."""
    env = renv.env; t = time.time(); rec = {"step": int(env.take_action_cnt), "arm": "vpregrasp", "cand": phrase, "ci": ci, "cand_source": csrc}
    v = {k: d.get(k) for k in VKEYS}
    if not d.get("go"):
        v.update(executed=False, steps_charged=0, wall_s=round(time.time() - t, 2)); rec["vpg"] = v; rec["skipped"] = "vpregrasp_degraded:" + str(d.get("why")); return False, rec
    prim = VA.prim_vpregrasp(renv, d)
    v.update(executed=prim.get("plan") == "ok", why=None if prim.get("plan") == "ok" else (prim.get("plan") or "exec_error"), steps_charged=int(prim.get("charged_steps") or 0),
             miss_xy_m=prim.get("miss_xy_m"), tcp_after=prim.get("tcp_after"), wall_s=round(time.time() - t, 2))
    rec["vpg"] = v; rec["prim"] = prim
    st["cur_instr"] = st["instr"]; st["revert_at"] = None
    st.setdefault("prim_charged", 0); st["prim_charged"] += int(prim.get("charged_steps") or 0)
    st.setdefault("prim_phys", 0); st["prim_phys"] += int(prim.get("phys_steps") or 0)
    return True, rec


def read_pairs(path, task, config, n):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.endswith("\n") and l.strip()]
    for i, r in enumerate(rows):
        if not (r["task"] == task and r["config"] == config and r["arm"] == "none" and r["idx"] == i and not r.get("n_interv")):
            raise SystemExit("--pair-with %s row %d is not a plain-policy row of %s/%s" % (path, i, task, config))
    return [(int(r["seed"]), r["instruction"]) for r in rows[:n]]


def run(a):
    import numpy as np
    import rt_sim as RS
    import vpg_arm as VA
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cvd not in tuple(str(i) for i in range(int(os.environ.get("C_NGPU", "8")))): raise SystemExit("REFUSE: CUDA_VISIBLE_DEVICES must be one card number below C_NGPU")
    import c_loud as CLD
    CLD.install(RC, RS, VA)
    if a.arm == "sup": a.strict = True      # a service failure always stops the run
    ident = json.load(open(a.identity)) if a.identity else None
    if a.task not in RC.TASKS or a.config not in RC.CONFIGS: raise SystemExit("bad task/config")
    hold = set(RC.holdout_tasks())
    if a.smoke:
        if a.task in hold: raise SystemExit("REFUSE: --smoke runs training tasks only (%s is held out)" % a.task)
        if not SMOKE_SEEDS[0] <= a.seed0 <= SMOKE_SEEDS[1]: raise SystemExit("REFUSE: --smoke seeds are %d..%d" % SMOKE_SEEDS)
        seed_hi = SMOKE_SEEDS[1]
    else:
        if a.seed0 != RC.EVAL_SEED0: raise SystemExit("REFUSE: the official protocol starts at seed %d (use --smoke for training seeds)" % RC.EVAL_SEED0)
        if os.environ.get("VPGCL_ALLOW_EVAL") != "1": raise SystemExit("REFUSE: official evaluation episodes need VPGCL_ALLOW_EVAL=1 (set by cl_node.py)")
        seed_hi = None
    if a.max_queries > GV.MAX_Q or a.max_interv > GV.MAX_I: raise SystemExit("REFUSE: the gate allows at most %d queries and %d intervention(s) per episode" % (GV.MAX_Q, GV.MAX_I))
    arms = tuple(x for x in a.arms.split(",") if x)
    if "cont" not in arms or any(x not in ARMS for x in arms): raise SystemExit("--arms must contain cont and be a subset of %s" % ",".join(ARMS))
    allowed = ["continue"] + [{"vpregrasp": "pregrasp"}.get(x, x) for x in arms if x != "cont"]
    ping = None
    if a.arm == "sup":
        if not a.sup_port: raise SystemExit("--arm sup needs --sup-port")
        ping = RC.ask_server(a.sup_port, {"mode": "ping"}, timeout=120)
        if ping.get("gate") != GV.VERSION or ping.get("max_q") != GV.MAX_Q or ping.get("max_i") != GV.MAX_I: raise SystemExit("supervisor server is not serve_vpg_cl.py with gate %s: %r" % (GV.VERSION, ping))
        from fwd_chunk import FWD
        if ping.get("fwd_chunk") != FWD: raise SystemExit("supervisor server forward chunk %r != offline scorer %r" % (ping.get("fwd_chunk"), FWD))
        if ident:
            for k, v in ident["server"].items():
                if (repr(ping.get(k)) if k == "tau" else ping.get(k)) != v: raise SystemExit("REFUSE: supervisor server %s=%r, this run needs %r" % (k, ping.get(k), v))
        if "vpregrasp" in arms:
            if not a.loc_port: raise SystemExit("--loc-port is required for the pregrasp line")
            print("loc server:", json.dumps(VA.ask(a.loc_port, {"mode": "ping"}, timeout=120))[:300], flush=True)
        print("sup server:", json.dumps(ping)[:600], flush=True)
    meta = {"task": a.task, "config": a.config, "arm": a.arm, "st_seed": a.seed0, "n_target": a.n, "label": a.label, "sup_arms": ",".join(arms) if a.arm == "sup" else None}
    if ident: meta.update(ident_sha=ident["ident_sha"], identity=ident)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    recs = CL.load_done(a.out, meta)
    pairs = read_pairs(a.pair_with, a.task, a.config, a.n) if a.pair_with else None
    if pairs is not None and ident:
        for l in open(a.pair_with, encoding="utf-8"):
            if l.endswith("\n") and l.strip() and json.loads(l).get("ident_sha") != ident["plain_ident"]: raise SystemExit("REFUSE: a plain-arm row in %s has another identity than %s" % (a.pair_with, ident["plain_ident"]))
    if pairs is not None:
        for i, r in enumerate(recs):
            if (r["seed"], r["instruction"]) != pairs[i]: raise SystemExit("resume file and --pair-with disagree at idx %d" % i)
    n_succ = sum(r["success"] for r in recs); now_id = len(recs); now_seed = (recs[-1]["seed"] + 1) if recs else a.seed0
    print("RESUME %d done (%d succ), next seed %d; code %s" % (now_id, n_succ, now_seed, json.dumps(CODE_SHA)), flush=True)
    if now_id >= a.n: print("WORKER_END", flush=True); return
    qlog = a.out[:-6] + ".queries.jsonl" if a.out.endswith(".jsonl") else a.out + ".queries.jsonl"
    imgroot = a.img_dir or os.path.join(os.path.dirname(os.path.abspath(a.out)), "img", os.path.basename(a.out).replace(".jsonl", ""))
    renv = RS.RTEnv(a.task, RC.CONFIGS[a.config], test_num=100)
    pol = RS.Policy(a.policy_port, "vcl-%s-%s-%s" % (a.task, a.config, a.arm)); consecutive = 0; gpu_checked = False; n_new = 0
    try:
        while now_id < a.n:
            if a.max_episodes and n_new >= a.max_episodes: break
            if a.stop_file and os.path.exists(a.stop_file): print("STOP file present", flush=True); break
            if pairs is not None:
                if now_id >= len(pairs): print("PAIR_WAIT: the plain arm has only %d rows" % len(pairs), flush=True); break
                seed = pairs[now_id][0]
            else:
                seed = now_seed
            if seed_hi is not None and seed > seed_hi: print("SMOKE_SEED_RANGE_END at seed %d" % seed, flush=True); break
            if not a.smoke and seed < RC.EVAL_SEED0: raise SystemExit("REFUSE seed %d" % seed)
            t1 = time.time()
            ok_e, info, why = CL.expert_cached(renv, seed, a.expert_cache); t_expert = time.time() - t1
            if not ok_e:
                if pairs is not None: raise RuntimeError("paired seed %d fails the expert check here (%s)" % (seed, why))
                print("skip seed=%d (%s)" % (seed, why), flush=True); now_seed += 1; continue
            t2 = time.time()
            try:
                renv.setup(seed, now_id)
            except Exception as e:  # noqa: BLE001
                if pairs is not None or CLD.must_raise(e): raise
                RS.EP.safe_close_env(renv.env); print("skip seed=%d setup error %r" % (seed, e), flush=True); now_seed += 1; continue
            t_setup = time.time() - t2
            env = renv.env
            if not gpu_checked: RS.own_gpu_check(int(cvd), "env built"); gpu_checked = True
            instr = renv.instruction(info, seed); env.set_instruction(instr)
            if pairs is not None and instr != pairs[now_id][1]: raise RuntimeError("instruction differs from the plain arm at seed %d" % seed)
            pol.begin(a.task, seed, instr, RC.cl_noise_key(a.task, a.config, seed), 0)
            st = RS.new_state(instr); interv = []; queries = []; cap = renv.cap; tq_all = [0.0]

            def on_chunk(obs, st_):
                if a.arm != "sup" or len(interv) >= a.max_interv or len(queries) >= a.max_queries or not GV.budget_ok(len(queries), len(interv)): return False
                step = int(env.take_action_cnt); mv, gch = RS.motion(st_, 1); stall = RC.stalled(mv, gch) if mv["left"] is not None else False
                trig = RC.ck_trigger(step, stall, cap)
                if not trig: return False
                tq = time.time(); o = RS.sup_obs(env, st_); instr0 = st_["instr"]
                imgs = RS.save_images(obs, os.path.join(imgroot, "s%d_ck%04d" % (seed, step)))          # the RGB frames the policy just received
                imgs = [[k, os.path.abspath(v)] for k, v in sorted(imgs.items()) if str(v).endswith(".jpg")]
                # 1. rephrase / subgoal candidates: instruction + proprioception / progress text (+ images), no object table
                c, meta_c, cinfo = RC.make_candidates("llm", instr0, o, {}, a.nr if "rephrase" in arms else 0, a.ns if "subgoal" in arms else 0, 0,
                                                      port=a.cand_port or a.sup_port, n_samples=a.n_samples, sender=cam_sender(imgs),
                                                      seed=zlib.crc32(("vclcand|%s|%s|%d|%d" % (a.task, a.config, seed, step)).encode()))
                c = {k: v for k, v in c.items() if k in ("rephrase", "subgoal")}; t_prop = time.time() - tq
                # 2. camera-only pregrasp candidate + feasibility pre-check
                d = {"go": False, "why": "arm_disabled"}; phrase = None; pinfo = {}; tv = time.time()
                if "vpregrasp" in arms:
                    head = np.array(obs["observation"]["head_camera"]["rgb"], dtype=np.uint8)[..., :3]
                    phrase, pinfo = VA.ask_phrase(a.loc_port, instr0, head)
                    d = precheck(VA, np, env, phrase, a.loc_port)
                c["pregrasp"] = [phrase] if d.get("go") else []
                t_vpg = time.time() - tv
                # 3. score + gate (server side)
                q = {"mode": "score", "instruction": str(instr0), "obs": RC.check_supervisor_obs(RC.supervisor_view(o)), "cands": c, "pregrasp_source": GV.CAMERA, "imgs": imgs}
                ts = time.time()
                try: rep = RC.ask_server(a.sup_port, q, timeout=300)
                except (OSError, ValueError) as e: rep = {"error": repr(e)[:200]}
                act = rep.get("action") if not rep.get("error") else None
                act = act or {"action": "continue"}
                if act.get("action") not in allowed: act = {"action": "continue", "disallowed": act.get("action")}
                qrec = {"task": a.task, "config": a.config, "seed": seed, "step": step, "trigger": trig, "stalled": bool(stall), "menu": RC.menu_lines(c, ALLOWED),
                        "action": act, "raw_action": rep.get("raw_action"), "scores": rep.get("scores"), "margin": rep.get("margin"), "tau": rep.get("tau"),
                        "gate": rep.get("gate"), "score_mode": rep.get("score_mode"), "vis_mode": rep.get("vis_mode"), "n_images": rep.get("n_images"),
                        "vpg": dict({k: d.get(k) for k in VKEYS}, phrase_info=pinfo), "pregrasp_in_menu": bool(c["pregrasp"]),
                        "cand_fallback": cinfo.get("n_fallback"), "cand_raw": cinfo.get("llm_raw"), "imgs": [p for _, p in imgs],
                        "t_propose_s": round(t_prop, 2), "t_vpg_s": round(t_vpg, 2), "t_score_s": round(time.time() - ts, 2), "sup_latency_s": rep.get("latency_s")}
                if rep.get("error"): qrec["error"] = str(rep["error"])[:300]
                if cinfo.get("llm_error"): qrec["cand_error"] = cinfo["llm_error"][:200]
                if a.strict and (rep.get("error") or cinfo.get("llm_error") or pinfo.get("error") or d.get("why") == "loc_server_error"):
                    # a service failure must not be recorded as a supervisor that chose continue: stop here, the run resumes from its jsonl
                    with open(qlog, "a", encoding="utf-8") as f: f.write(json.dumps(dict(qrec, aborted="service_error"), ensure_ascii=False, default=str) + "\n")
                    raise RuntimeError("supervisor / proposer / localisation service error at seed %d step %d: %s" % (seed, step, json.dumps(
                        {"score": rep.get("error"), "propose": cinfo.get("llm_error"), "phrase": pinfo.get("error"), "box": d.get("error")}, default=str)[:400]))
                changed = False; irec = None
                if act["action"] == "pregrasp":
                    if d.get("go") and act.get("object") == phrase: changed, irec = exec_vpregrasp(VA, renv, st_, d, phrase, 0, "qwen_vis")
                    else: qrec["degraded"] = "pregrasp_not_prechecked"
                elif act["action"] != "continue":
                    changed, irec = RS.apply_intervention(renv, st_, RC.action_to_run(act, meta_c, {}), {}, SUBH)
                if irec is not None: interv.append(irec); qrec["intervention"] = irec
                qrec["latency_s"] = round(time.time() - tq, 2); tq_all[0] += time.time() - tq; queries.append(qrec)
                with open(qlog, "a", encoding="utf-8") as f: f.write(json.dumps(qrec, ensure_ascii=False, default=str) + "\n"); f.flush(); os.fsync(f.fileno())
                print("QUERY seed=%d step=%d trig=%s menu=%d pregrasp_in_menu=%s action=%s margin=%s tau=%s %.1fs" % (
                    seed, step, trig, len(qrec["menu"]), qrec["pregrasp_in_menu"], json.dumps(act), rep.get("margin"), rep.get("tau"), qrec["latency_s"]), flush=True)
                return changed

            succ = False; steps0_fail = False; rerr = None; t3 = time.time()
            try:
                succ = RS.run_policy(renv, pol, st, render=a.render, on_chunk=CLD.sup_step(on_chunk))
            except Exception as e:  # noqa: BLE001
                import traceback
                print("rollout error:\n" + traceback.format_exc()[-1500:], flush=True)
                if CLD.must_raise(e) or (pairs is not None and renv.steps == 0): raise
                rerr = traceback.format_exc()[-1500:]; steps0_fail = (renv.steps == 0)
            pol.end(a.task, seed, succ)
            if steps0_fail and not succ:
                consecutive += 1; RS.EP.safe_close_env(renv.env, clear_cache=True); now_seed += 1
                print("env error before first action at seed=%d (consecutive=%d)" % (seed, consecutive), flush=True)
                if consecutive >= 5: raise RuntimeError("Aborting: 5 consecutive env errors before first action")
                continue
            consecutive = 0
            r = dict(meta, idx=now_id, seed=seed, success=bool(succ), steps=renv.steps, cap=cap, n_calls=st["n_calls"], instruction=instr,
                     rollout_error=rerr, n_interv=len(interv), interventions=interv, queries=queries, n_queries=len(queries), digest=RS.chunks_digest(st["chunks"]),
                     prim_charged=st.get("prim_charged", 0), prim_phys=st.get("prim_phys", 0), phys=RS.phys_count(renv.env),
                     wall_s=round(time.time() - t1, 1), t_expert=round(t_expert, 1), t_setup=round(t_setup, 1), t_rollout=round(time.time() - t3, 1), t_queries=round(tq_all[0], 1),
                     t_policy=round(st["t_policy"], 1), t_sim=round(st["t_sim"], 1), n_render=st["n_render"], render=a.render, policy_port=a.policy_port, sup_port=a.sup_port,
                     gate=GV.VERSION if a.arm == "sup" else None, tau=(ping or {}).get("tau"), vis_mode=(ping or {}).get("vis_mode"), adapter=(ping or {}).get("adapter"),
                     sup_sha=(ping or {}).get("sha"), max_queries=a.max_queries, max_interv=a.max_interv, smoke=bool(a.smoke), paired=pairs is not None,
                     code_sha=CODE_SHA, split=RC.split_of(a.task), time=time.strftime("%F %T"))
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n"); f.flush(); os.fsync(f.fileno())
            n_succ += int(succ); now_id += 1; n_new += 1; renv.close(); now_seed += 1
            if renv.n_close % 4 == 0: gc.collect()
            print("EP %d seed=%d %s steps=%d/%d queries=%d interv=%d wall=%.0fs (expert %.0f rollout %.0f queries %.0f) | %d/%d" % (
                now_id, seed, "Success!" if succ else "Fail!", r["steps"], cap, len(queries), len(interv), r["wall_s"], t_expert, r["t_rollout"], tq_all[0], n_succ, now_id), flush=True)
    finally:
        pol.close()
    if now_id >= a.n: print("Final success rate: %d/%d = %.1f%%" % (n_succ, now_id, 100.0 * n_succ / max(1, now_id)), flush=True)
    print("WORKER_END", flush=True)


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd"); sp.required = True
    r = sp.add_parser("run")
    r.add_argument("--task", required=True); r.add_argument("--config", required=True, choices=list(RC.CONFIGS)); r.add_argument("--arm", choices=["none", "sup"], required=True)
    r.add_argument("--out", required=True); r.add_argument("--n", type=int, default=100); r.add_argument("--policy-port", type=int, required=True)
    r.add_argument("--sup-port", type=int, default=0); r.add_argument("--cand-port", type=int, default=0, help="default = --sup-port (mode propose_cam)")
    r.add_argument("--loc-port", type=int, default=0, help="vpg_server.py (Qwen phrase / box)")
    r.add_argument("--arms", default=",".join(ARMS)); r.add_argument("--max-queries", type=int, default=GV.MAX_Q); r.add_argument("--max-interv", type=int, default=GV.MAX_I)
    r.add_argument("--n-samples", type=int, default=3); r.add_argument("--nr", type=int, default=2); r.add_argument("--ns", type=int, default=2)
    r.add_argument("--render", choices=["chunk", "full"], default="chunk"); r.add_argument("--label", default="vpg_cl"); r.add_argument("--expert-cache", default="")
    r.add_argument("--pair-with", default="", help="plain-arm jsonl: run exactly its seeds, in order, and require the same instructions")
    r.add_argument("--seed0", type=int, default=RC.EVAL_SEED0); r.add_argument("--smoke", action="store_true"); r.add_argument("--strict", action="store_true", help="rollout errors and supervisor / proposer / localisation service errors stop the run")
    r.add_argument("--max-episodes", type=int, default=0); r.add_argument("--stop-file", default=""); r.add_argument("--img-dir", default="")
    r.add_argument("--identity", default="", help="JSON written by cl_node.py: tau, mode, adapter sha, code hashes; copied into every row, any mismatch is refused")
    c = sp.add_parser("compare"); c.add_argument("--base", nargs="+", required=True); c.add_argument("--ours", nargs="+", required=True)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else CL.compare(a)


if __name__ == "__main__":
    main()
