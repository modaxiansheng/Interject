"""RoboTwin 2.0 supervisor branch-data generator WITH the camera-only pregrasp arm "vpregrasp" (2026-12-24). tag=sup_gen_rt_vpg. Not a benchmark score.

This file was derived from an older generator without this arm (not part of the release; BASE_SHA and BASE_VPG_SHA are the first 16 hex digits of the sha256 of the two older files).
Job table, trunk, checkpoint selection, noise keys, replay, quotas, adaptive repeats, verify-cont and the arms cont / retry / rephrase / subgoal are
unchanged (rt_common / rt_sim). Differences:
  * new arm "vpregrasp" (vpg_arm.py): Qwen reads the instruction + head RGB and names the object to approach next (free phrase, no simulator
    object list); in the branch, Qwen boxes that phrase in the head RGB rendered at the checkpoint, the box + depth + camera matrices give a 3D point
    (loc_cam.estimate, estimator "median"), the arm on that side of the table moves its open gripper 10 cm above the point through the planner,
    then the policy continues with the original instruction. Steps are charged with rt_sim._charge, as for retry / the old pregrasp.
    No box / no depth / implausible point / planner failure -> nothing is done (as continue), 0 steps charged, reason recorded.
  * the old privileged "pregrasp" arm is refused here.
  * candidate text of the arm: {"action": "pregrasp", "object": "<phrase>"} (rt_common.action_text(action_dict("pregrasp", phrase))), stored per branch
    as cand_text; per-branch record "vpg" (phrase, box, point, executed / why, steps_charged, Qwen latency, gt_log = logging-only ground truth).
  * every branch also stores "digest" (sha of the executed policy actions) so later runs can be compared bit for bit.

Estimator choice (fixed, from a separate localisation measurement that is not part of the release, mentioned rigid objects, error to the geometric centre, cm):
    start (n=254): center med 2.14 <5cm .933 | median med 1.86 <5cm .945 | fg_median med 1.54 <5cm .913 | fg_mid med 0.62 <5cm .909
    mid   (n=504): center med 2.97 <5cm .702 | median med 2.77 <5cm .766 | fg_median med 2.55 <5cm .776 | fg_mid med 2.21 <5cm .772
  "median" (depth median over the central half of the box, back-projected through the box centre) is used: highest fraction under 5 cm at episode start,
  within 1 point of the best mid-episode, and it has no fallback path (fg_* need >= 10 points above the table and switch estimator for flat objects;
  their per-task lists show 12-15 cm misses on place_shoe / place_fan where median is < 1 cm). A pregrasp needs "inside the object footprint" more than
  a small median, so the fraction under 5 cm decided. No tuning on branch outcomes was done.

Usage (node.py starts it; the job table comes from c_make_jobs.py):
  python gen_branches_vpg_c.py make-jobs --out <jobs.csv> ...                     (older table layout, not used by the pipeline)
  CUDA_VISIBLE_DEVICES=<card> SUPRT_SHARD=k/n python gen_branches_vpg_c.py run <jobs.csv> <out.jsonl> --policy-port 18690 --loc-port 47831 \
         [--cand-source llm|rule] [--cand-port 47821] [--arms cont,retry,rephrase,subgoal,vpregrasp] ...
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rt_common as RC  # noqa: E402
import c_propose as CP  # noqa: E402

CODE_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16]
SUBH = int(os.environ.get("SUPRT_SUBH", "100"))
BASE_SHA = "d8b2a74883e5d21b"   # first generator (not part of the release)
BASE_VPG_SHA = "e567e2586e51a2d6"   # second generator, which this file is derived from (not part of the release); stored in every row
VPG_ARMS = ("cont", "retry", "rephrase", "subgoal", "vpregrasp")


# ================================================================ job table
def make_jobs(a):
    hold = set(RC.holdout_tasks()); cfgs = [c for c in a.configs.split(",") if c]
    tasks = [t for t in (a.tasks.split(",") if a.tasks else RC.TASKS) if t not in hold]
    bad = [t for t in tasks if t not in RC.TASKS]
    if bad: raise SystemExit("unknown tasks %s" % bad)
    groups = [(t, c) for c in cfgs for t in sorted(tasks, key=lambda t: zlib.crc32(t.encode()))]   # the order of the tasks is mixed, so that a shard does not hold only similar tasks
    rows = []
    for gi, (t, c) in enumerate(groups):
        for i in range(a.seeds_per_group):
            seed = RC.check_train_seed(RC.TRAIN_SEED0 + i)
            rows.append({"id": RC.uid_of(t, c, seed), "task": t, "config": c, "seed": seed, "group_rank": i, "shard": gi % a.nshard})
    rows.sort(key=lambda r: (r["shard"], r["group_rank"], r["task"], r["config"]))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps({"rows": len(rows), "groups": len(groups), "train_tasks": len(tasks), "holdout_tasks": sorted(hold), "configs": cfgs,
                      "nshard": a.nshard, "seed_range": [RC.TRAIN_SEED0, RC.TRAIN_SEED0 + a.seeds_per_group - 1], "out": a.out}, ensure_ascii=False))


# ================================================================ generation
def verify_cont(sel, restore, pol, renv, task, seed, instr, uid, trunk_chunks, ok_t, trunk_steps):
    """Runs one cont_trunk branch at each given checkpoint (noise key = key of the trunk, index continues the trunk) and checks: state fingerprint after the replay, all later actions, result and number of steps."""
    import rt_sim as RS
    out = []
    for sv in sel:
        tv = time.time(); r = restore(sv); same = r[2]; rs = r[3] if len(r) > 3 else None
        stv = RS.new_state(instr); stv["n_calls"] = sv["n_calls"]
        pol.begin(task, seed, instr, RC.trunk_noise_key(uid), sv["n_calls"])
        okv = RS.run_policy(renv, pol, stv, render="chunk")
        dv = RS.chunks_digest(stv["chunks"]); dt = RS.chunks_digest(trunk_chunks, sv["step"])
        n_after = sum(len(c) for c in trunk_chunks) - sv["step"]
        out.append({"ck": sv["step"], "trigger": sv.get("trigger"), "state_match": same, "actions_match": dv == dt, "digest_branch": dv, "digest_trunk_after_ck": dt,
                    "n_actions_after_ck_trunk": n_after, "n_actions_branch": sum(len(c) for c in stv["chunks"]),
                    "first_diff_step": first_diff(trunk_chunks, stv["chunks"], sv["step"]),
                    "success_branch": okv, "success_trunk": ok_t, "steps_branch": renv.steps, "steps_trunk": trunk_steps,
                    "outcome_match": okv == ok_t and renv.steps == trunk_steps, "replay_s": rs, "wall_s": round(time.time() - tv, 1)})
        pol.end(task, seed, okv); renv.close()
    return out


def first_diff(trunk_chunks, branch_chunks, start):
    """Absolute step at which the actions of the trunk (from step start) and of the branch differ for the first time; None if they are identical."""
    import numpy as np
    ta = [a for ch in trunk_chunks for a in ch][start:]; ba = [a for ch in branch_chunks for a in ch]
    for i in range(min(len(ta), len(ba))):
        if not np.array_equal(np.asarray(ta[i], dtype=np.float32), np.asarray(ba[i], dtype=np.float32)): return start + i
    return None if len(ta) == len(ba) else start + min(len(ta), len(ba))


def run(a):
    import numpy as np
    import rt_sim as RS
    import vpg_arm as VA
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    import c_loud as CLD
    if cvd not in CLD.CARDS: raise SystemExit("REFUSE: CUDA_VISIBLE_DEVICES=%r" % cvd)
    CLD.install(RC, RS, VA)
    k, n = map(int, os.environ.get("SUPRT_SHARD", "0/1").split("/"))
    rows = [r for r in csv.DictReader(open(a.jobs, encoding="utf-8")) if int(r["shard"]) % n == k]
    if a.only_ids: rows = [r for r in rows if r["id"] in set(a.only_ids.split(","))]
    hold = set(RC.holdout_tasks())
    for r in rows:
        if r["task"] in hold: raise SystemExit("REFUSE: held-out task %s in the job table" % r["task"])
        RC.check_train_seed(r["seed"])
    done = {}; quota_used = {}
    if os.path.exists(a.out):
        for l in open(a.out, encoding="utf-8"):
            try: r = json.loads(l)
            except ValueError: continue
            if "error" in r: continue
            if (r.get("proposer") or {}).get("mode") != a.proposer: raise SystemExit("REFUSE: %s holds rows made with proposer %r, now %r" % (a.out, r.get("proposer"), a.proposer))
            done[r["id"]] = r
            if r.get("branched"):
                g = (r["task"], r["config"], "succ" if r.get("trunk_success") else "fail"); quota_used[g] = quota_used.get(g, 0) + 1
    todo = [r for r in rows if r["id"] not in done]
    last_of_group = {}   # last row of every group among the rows to run in this shard (the fallback to a successful trunk happens only at this row)
    for r in todo: last_of_group[(r["task"], r["config"])] = r["id"]
    arms = tuple(x for x in a.arms.split(",") if x)
    if "cont" not in arms or any(x not in VPG_ARMS for x in arms): raise SystemExit("--arms must contain cont and be a subset of %s: %s" % (",".join(VPG_ARMS), a.arms))
    if "vpregrasp" in arms:
        if not a.loc_port: raise SystemExit("--loc-port is required for the vpregrasp arm (start vpg_server.py first)")
        try: print("loc server:", json.dumps(VA.ask(a.loc_port, {"mode": "ping"}, timeout=60)), flush=True)
        except (OSError, ValueError) as e: raise SystemExit("loc server on port %s not reachable: %r" % (a.loc_port, e))
    cfg = {"ck_grid": RC.CK_GRID, "ck_min": RC.CK_MIN, "min_left": RC.MIN_LEFT, "maxck": a.maxck, "min_gap": RC.MIN_GAP, "k1": a.k1,
           "k_main": a.k_main, "k_other": a.k_other, "abandon_n": RC.ABANDON_N, "arms": list(arms), "nr": a.nr, "ns": a.ns, "np": a.np,
           "subh": SUBH, "prim_charge": RS.PRIM_CHARGE, "cand_source": a.cand_source, "cand_port": a.cand_port, "render": a.render,
           "fail_quota": a.fail_quota, "succ_quota": a.succ_quota, "succ_fallback": a.succ_fallback, "policy_port": a.policy_port,
           "proposer": CP.describe(RC, a.proposer, a.cand_source, a.cand_port), "strict": "pregrasp" not in arms, "base_code_sha": BASE_SHA, "vpg": VA.config(a.loc_port) if "vpregrasp" in arms else None}
    print("shard %d/%d: %d to run, %d done; cfg=%s" % (k, n, len(todo), len(done), json.dumps(cfg)), flush=True)
    if not todo: print("WORKER_END", flush=True); return
    kof = lambda arm, ci: RC.k_of(arm, ci, a.k_main, a.k_other)
    imgroot = os.path.join(os.path.dirname(os.path.abspath(a.out)), "img"); gpu_checked = False; n_branched_trunks = 0
    envs = {}

    for row in todo:
        if a.stop_after and n_branched_trunks >= a.stop_after: break
        uid, task, cname, seed = row["id"], row["task"], row["config"], int(row["seed"])
        gq_f = quota_used.get((task, cname, "fail"), 0); gq_s = quota_used.get((task, cname, "succ"), 0)
        if gq_f >= a.fail_quota and gq_s >= a.succ_quota and not a.verify_only:
            continue   # the quota of this group is full: not run, not written (it can continue later with a larger quota)
        t1 = time.time()
        rec = {"id": uid, "task": task, "config": cname, "task_config": RC.CONFIGS[cname], "seed": seed, "split": RC.split_of(task, hold),
               "family": RC.family_of(task), "tag": "sup_gen_rt_vpg", "platform": "cluster", "base_vpg_sha": BASE_VPG_SHA, "proposer": cfg["proposer"], "code_sha": CODE_SHA, "prompt_version": RC.PROMPT_VERSION, "cfg": cfg,
               "supervisor_obs_fields": RC.POLICY_OBS_FIELDS, "not_in_supervisor_obs": RC.NOT_IN_SUPERVISOR_OBS,
               "executor_privileged": ("the scripted pregrasp uses object poses and grasp annotations of the simulator and chooses the arm by the object pose (perfect perception of the executor); retry uses no object information. "
                                       "the supervisor observation and menu hold only the instruction, proprioception, progress and object names of the task definition (no pose / side)") if "pregrasp" in arms else
                                      ("vpregrasp is camera-only: instruction text, head camera RGB + depth + camera matrices, proprioception, fixed workspace constants; "
                                       "no object poses / names / ids / segmentation / success signals in its action path (ground truth only in gt_log, logging). "
                                       "retry uses the robot only. " + CP.NOTE[a.proposer]) if "vpregrasp" in arms else
                                      "strict set of four: no pregrasp, the executor uses no object pose; retry uses the robot only. The supervisor observation and menu hold only the instruction, proprioception, progress and object names of the task definition",
               "time": time.strftime("%F %T"), "gpu": int(cvd)}
        pol = None
        try:
            if cname not in RC.CONFIGS: raise ValueError("config %s" % cname)
            key_env = (task, cname)
            if key_env not in envs:
                envs.clear(); envs[key_env] = RS.RTEnv(task, RC.CONFIGS[cname])
            renv = envs[key_env]
            ok_e, info, why = renv.expert_check(seed)
            if not ok_e:
                rec.update(skipped=why, wall_s=round(time.time() - t1, 1))
                with open(a.out, "a", encoding="utf-8") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(json.dumps({"id": uid, "skipped": why}), flush=True); continue
            instr = renv.instruction(info, seed); rec["instruction"] = instr
            pol = RS.Policy(a.policy_port, "gen-%s" % zlib.crc32(uid.encode()))
            # ---------------- trunk
            renv.setup(seed)
            if not gpu_checked: RS.own_gpu_check(int(cvd), "env built"); gpu_checked = True
            env = renv.env; objs = RS.scene_objects(env); disp = RS.object_names(objs)
            env.set_instruction(instr); pol.begin(task, seed, instr, RC.trunk_noise_key(uid), 0)
            st = RS.new_state(instr); cands_ck = []; cap = renv.cap; rec["cap"] = cap
            rec["objects"] = disp   # names only (for the menu); no object pose / side is recorded
            rec["crazy_random_light"] = bool(getattr(env, "crazy_random_light", False))   # if true, _update_render uses numpy random numbers in every physics step

            def on_chunk(obs, st_):
                step = int(env.take_action_cnt); mv, gch = RS.motion(st_, 1); stall = RC.stalled(mv, gch) if mv["left"] is not None else False
                trig = RC.ck_trigger(step, stall, cap)
                if trig:
                    cands_ck.append({"step": step, "trigger": trig, "stalled": bool(stall), "n_calls": st_["n_calls"],
                                     "obs": RS.sup_obs(env, st_),
                                     "fp": RS.fingerprint(env)["sha"], "raw_obs": obs})
                return False
            t_tr = time.time()
            ok_t = RS.run_policy(renv, pol, st, render=a.render, on_chunk=on_chunk)
            pol.end(task, seed, ok_t)
            rec.update(trunk_success=ok_t, trunk_steps=renv.steps, trunk_phys=RS.phys_count(env), trunk_n_calls=st["n_calls"], trunk_wall_s=round(time.time() - t_tr, 1),
                       trunk_digest=RS.chunks_digest(st["chunks"]), trunk_n_render=st["n_render"], trunk_t_policy=round(st["t_policy"], 1),
                       trunk_t_sim=round(st["t_sim"], 1), n_ck_candidates=len(cands_ck))
            trunk_chunks = st["chunks"]; renv.close()
            if a.render_check:
                renv.setup(seed); env = renv.env; env.set_instruction(instr); pol.begin(task, seed, instr, RC.trunk_noise_key(uid), 0)
                st2 = RS.new_state(instr); t2 = time.time(); ok2 = RS.run_policy(renv, pol, st2, render="full" if a.render == "chunk" else "chunk")
                rec["verify_render"] = {"other_mode": "full" if a.render == "chunk" else "chunk", "success": ok2, "steps": renv.steps,
                                        "digest": RS.chunks_digest(st2["chunks"]), "same_actions": RS.chunks_digest(st2["chunks"]) == rec["trunk_digest"],
                                        "same_outcome": (ok2 == ok_t and renv.steps == rec["trunk_steps"]), "wall_s": round(time.time() - t2, 1),
                                        "n_render": st2["n_render"]}
                renv.close()
            # ---------------- branch or not (group quota)
            kind = "succ" if ok_t else "fail"; used = quota_used.get((task, cname, kind), 0); lim = a.succ_quota if ok_t else a.fail_quota
            sel = [cands_ck[i] for i in RC.select_checkpoints(cands_ck, a.maxck, RC.MIN_GAP)] if cands_ck else []
            # fallback to a successful trunk: last seed of the group, no trunk of the group was branched so far and this one succeeded -> branch it too
            fb = (ok_t and a.succ_fallback and used >= lim and last_of_group.get((task, cname)) == uid
                  and quota_used.get((task, cname, "fail"), 0) == 0 and quota_used.get((task, cname, "succ"), 0) == 0)
            if fb: lim = used + 1; rec["succ_fallback"] = True
            branched = used < lim and bool(sel); rec["branched"] = branched; rec["n_ck_selected"] = len(sel) if branched else 0
            if a.verify_only and sel:
                # only the replay check (no branches, no training data): one cont_trunk branch at each chosen checkpoint
                for sv in cands_ck: sv.pop("raw_obs", None)

                def restore_v(sv):
                    renv.setup(seed); env_ = renv.env; env_.set_instruction(instr)
                    rs = RS.replay_to(renv, trunk_chunks, sv["step"])
                    objs_ = RS.scene_objects(env_); fp = RS.fingerprint(env_)["sha"]
                    return env_, objs_, fp == sv["fp"], rs
                rec["branched"] = False; rec["not_branched_why"] = "verify_only"; rec["n_ck_selected"] = len(sel)
                rec["verify_all"] = verify_cont(sel, restore_v, pol, renv, task, seed, instr, uid, trunk_chunks, ok_t, rec["trunk_steps"])
                rec["verify"] = rec["verify_all"][0]
            elif not branched:
                rec["not_branched_why"] = "quota_full" if used >= lim else "no_checkpoint"
            else:
                quota_used[(task, cname, kind)] = used + 1; n_branched_trunks += 1
                d_img = os.path.join(imgroot, uid.replace("|", "_"))
                for sv in sel:
                    raw = sv.pop("raw_obs")
                    if "vpregrasp" in arms: sv["head_rgb"] = np.array(raw["observation"]["head_camera"]["rgb"], dtype=np.uint8)[..., :3]   # the frame the policy saw at this checkpoint
                    sv["imgs"] = RS.save_images(raw, os.path.join(d_img, "ck%04d" % sv["step"]))
                for sv in cands_ck: sv.pop("raw_obs", None)
                replay_s = []; fp_ok = []

                def restore(sv):
                    renv.setup(seed); env_ = renv.env; env_.set_instruction(instr)
                    rs = RS.replay_to(renv, trunk_chunks, sv["step"]); replay_s.append(rs)
                    fp = RS.fingerprint(env_)["sha"]; fp_ok.append(fp == sv["fp"])
                    objs_ = RS.scene_objects(env_); return env_, objs_, fp == sv["fp"], rs

                def prepare(sv):
                    c, meta, info2 = CP.candidates(RC, a.proposer, a.cand_source, instr, sv["obs"], disp, a.nr if "rephrase" in arms else 0,
                                                        a.ns if "subgoal" in arms else 0, a.np if "pregrasp" in arms else 0, port=a.cand_port,
                                                        seed=zlib.crc32(("cand|%s|%d" % (uid, sv["step"])).encode()), n_samples=a.n_samples)
                    vskip = []
                    if "vpregrasp" in arms:
                        # camera-only candidate: Qwen names the object to approach next from the instruction + the head RGB of this checkpoint
                        phrase, pinfo_ = VA.ask_phrase(a.loc_port, instr, sv.pop("head_rgb")); info2["vpg_phrase"] = dict(pinfo_, phrase=phrase)
                        c["vpregrasp"] = [phrase] if phrase else []
                        if phrase: meta.append({"arm": "vpregrasp", "ci": 0, "text": phrase, "cand_source": "qwen_vis", "cand_text": RC.action_text(RC.action_dict("pregrasp", phrase))})
                        else: vskip.append({"arm": "vpregrasp", "cand": None, "ci": 0, "cand_source": "qwen_vis", "skipped": "vpregrasp_no_phrase"})
                    cko = {"step": sv["step"], "trigger": sv["trigger"], "stalled": sv["stalled"], "n_calls": sv["n_calls"], "obs": sv["obs"],
                           "cands": c, "cand_meta": meta, "cand_info": info2, "imgs": sv.get("imgs"), "fp": sv["fp"]}
                    runs, skipped = RC.plan_arms(meta, arms, lambda o: o in objs)
                    return cko, runs, skipped + vskip

                def execute(sv, run_, j):
                    arm, cand, ci, csrc, obj = run_; tb = time.time()
                    env_, objs_, same, _rs = restore(sv)
                    b = {"ck": sv["step"], "arm": arm, "cand": cand, "ci": ci, "j": j, "cand_source": csrc, "replay_s": replay_s[-1], "state_match": same}
                    if obj is not None: b["obj"] = obj
                    stb = RS.new_state(instr); stb["n_calls"] = sv["n_calls"]
                    pol.begin(task, seed, instr, RC.branch_noise_key(uid, sv["step"], arm, ci, j), 0)
                    if arm == "vpregrasp":
                        _, irec = VA.apply(renv, stb, run_, a.loc_port)   # camera-only; does not get objs_
                        b["vpg"] = irec["vpg"]; b["cand_text"] = RC.action_text(RC.action_dict("pregrasp", cand))
                    else:
                        _, irec = RS.apply_intervention(renv, stb, run_, objs_, SUBH)
                    if irec.get("prim"): b["prim"] = irec["prim"]
                    if irec.get("skipped"): b["exec_skipped"] = irec["skipped"]
                    if irec.get("revert_at"): b["revert_at"] = irec["revert_at"]
                    ok = RS.run_policy(renv, pol, stb, render=a.render)
                    b.update(success=bool(ok), steps=renv.steps, success_in_cap=bool(ok), prim_charged=stb.get("prim_charged", 0), n_calls_branch=stb["n_calls"] - sv["n_calls"],
                             wall_s=round(time.time() - tb, 1), t_policy=round(stb["t_policy"], 1), t_sim=round(stb["t_sim"], 1), digest=RS.chunks_digest(stb["chunks"]))
                    pol.end(task, seed, ok); renv.close()
                    return b

                ck_out, branches, pinfo = RC.process_checkpoints(sel, prepare, execute, k1=a.k1, kof=kof)
                rec.update(n_topped_up=pinfo["n_topped_up"], abandoned_after_ck=pinfo["abandoned_after_ck"], abandoned_ck_steps=pinfo["abandoned_ck_steps"],
                           n_ck=len(ck_out), checkpoints=ck_out, branches=branches, n_skipped_branches=pinfo["n_skipped"],
                           replay_s_mean=round(float(np.mean(replay_s)), 2) if replay_s else None, state_match_all=all(fp_ok) if fp_ok else None,
                           cand_fallback_count=sum(c["cand_info"].get("n_fallback", 0) for c in ck_out))
                if a.verify_cont and ck_out:
                    rec["verify_all"] = verify_cont(sel[:1] if a.verify_cont == 1 else sel, restore, pol, renv, task, seed, instr, uid, trunk_chunks, ok_t, rec["trunk_steps"])
                    rec["verify"] = rec["verify_all"][0]
            rec["ck_candidates"] = [{x: c[x] for x in ("step", "trigger", "stalled", "fp")} for c in cands_ck]
        except Exception as error:  # noqa: BLE001
            import traceback
            rec.update(error=repr(error)[:300], tb=traceback.format_exc()[-2000:]); envs.clear()
        finally:
            if pol is not None: pol.close()
        rec["wall_s"] = round(time.time() - t1, 1)
        with open(a.out, "a", encoding="utf-8") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        summ = {x: rec.get(x) for x in ("id", "trunk_success", "trunk_steps", "cap", "n_ck_candidates", "branched", "n_ck", "n_topped_up",
                                        "abandoned_after_ck", "state_match_all", "replay_s_mean", "trunk_wall_s", "wall_s", "error")}
        summ["branches"] = sum(1 for b in rec.get("branches", []) if not b.get("skipped"))
        if rec.get("verify_all"): summ["verify"] = [{x: v[x] for x in ("ck", "state_match", "actions_match", "outcome_match", "first_diff_step")} for v in rec["verify_all"]]
        if rec.get("verify_render"): summ["verify_render"] = {x: rec["verify_render"][x] for x in ("same_actions", "same_outcome", "wall_s")}
        print(json.dumps(summ, ensure_ascii=False), flush=True)
    print("WORKER_END", flush=True)


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    j = sp.add_parser("make-jobs"); j.add_argument("--out", required=True); j.add_argument("--configs", default="clean,rand")
    j.add_argument("--seeds-per-group", type=int, default=8); j.add_argument("--nshard", type=int, default=8); j.add_argument("--tasks", default="")
    r = sp.add_parser("run"); r.add_argument("jobs"); r.add_argument("out"); r.add_argument("--policy-port", type=int, required=True)
    r.add_argument("--cand-source", choices=list(RC.CAND_SOURCES), default="llm"); r.add_argument("--cand-port", type=int, default=0)
    r.add_argument("--proposer", choices=["clean", "objnames"], default="clean", help="see c_propose.py")
    r.add_argument("--fail-quota", type=int, default=2); r.add_argument("--succ-quota", type=int, default=1)
    r.add_argument("--succ-fallback", type=int, default=1, help="1 = if the last seed of a group still has no branched trunk and succeeds, branch it as a successful trunk")
    r.add_argument("--arms", default=",".join(VPG_ARMS), help="subset of cont,retry,rephrase,subgoal,vpregrasp"); r.add_argument("--nr", type=int, default=2)
    r.add_argument("--loc-port", type=int, default=0, help="vpg_server.py port (Qwen localisation; needed for vpregrasp)")
    r.add_argument("--ns", type=int, default=2); r.add_argument("--np", type=int, default=2); r.add_argument("--maxck", type=int, default=RC.MAXCK)
    r.add_argument("--k1", type=int, default=RC.K1); r.add_argument("--k-main", type=int, default=RC.K_MAIN); r.add_argument("--k-other", type=int, default=RC.K_OTHER)
    r.add_argument("--render", choices=["chunk", "full"], default="chunk")
    r.add_argument("--verify-cont", type=int, nargs="?", const=1, default=0, help="1 = check only at the first checkpoint; 2 = at all chosen checkpoints")
    r.add_argument("--verify-only", action="store_true", help="only check that cont equals the trunk (no branches, no quota)")
    r.add_argument("--n-samples", type=int, default=3, help="number of samples of the language-model proposer")
    r.add_argument("--render-check", action="store_true", help="run the trunk again with the other rendering mode and compare the actions")
    r.add_argument("--stop-after", type=int, default=0, help="stop after this many branched trunks"); r.add_argument("--only-ids", default="")
    a = ap.parse_args()
    make_jobs(a) if a.cmd == "make-jobs" else run(a)


if __name__ == "__main__":
    main()
