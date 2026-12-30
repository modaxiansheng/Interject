"""RoboTwin 2.0 closed loop with the first version of the supervisor menu (port of the LIBERO-PRO closed loop) + paired comparison.
The current pipeline runs cl_vpg_rt.py; this file is shipped because cl_vpg_rt.py imports its resume, expert-check and comparison functions.

  run: one process per (task, config, arm), official protocol: seeds from 100000, expert check (a seed that fails it is skipped and not counted), instruction = official build_instruction,
       step limit = official step_lim, success = official check_success, --n episodes (default 100); an environment error before the first action is not counted, 5 in a row stop the run (as the official code).
       Arms: --arm none (plain policy) / sup (supervisor). Both arms use the same seeds and the same noise key cl|task|config|seed (the index grows with every inference),
       so with a supervisor that always answers continue the two arms are bit-identical and every difference comes from an intervention.
       Query times = checkpoint rule of the training data (rt_common.ck_trigger: step >= 100, at least 100 steps before the limit, every 100 steps + stall); at most --max-interv interventions per episode.
       The supervisor sees only policy observations (instruction + proprioception + progress); candidates come from --cand-source (llm: a server with mode propose; rule: rule templates).
       --arms: intervention types (default = strict set of four cont,retry,rephrase,subgoal: supervisor with policy observations only, executor without object poses;
              the set of five with pregrasp is an additional arm: --arms cont,retry,rephrase,subgoal,pregrasp with its own label).
       --max-queries: queries per episode; --n-samples: samples of the proposer.
       --sup-mode always_continue: no supervisor server, always continue (for comparisons: the actions of both arms must then be bit-identical).
       Every episode records digest = sha256 of all policy actions executed in it; compare checks that episodes without an intervention are bit-identical to the plain arm.
       One jsonl line per episode (written and synced right after the episode); a restart continues from the file (task / config / arm / order / seeds are checked).
  compare: pairs --base and --ours by (task, config, seed); success rate, paired difference, number of discordant pairs and exact McNemar p for held-out tasks / training tasks / all.
Usage:
  CUDA_VISIBLE_DEVICES=<card> python closed_loop_rt.py compare --base 'cl/none/*.jsonl' --ours 'cl/sup/*.jsonl'
"""
import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "collect")); sys.path.insert(0, HERE)
import rt_common as RC  # noqa: E402

CODE_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16]
SUBH = int(os.environ.get("SUPRT_SUBH", "100"))


def load_done(path, meta):
    if not os.path.exists(path): return []
    raw = open(path, encoding="utf-8").read(); lines = raw.split("\n"); recs = []; good = []
    for i, l in enumerate(lines):
        if not l.strip(): continue
        try: r = json.loads(l)
        except ValueError:
            if i >= len(lines) - 2: break   # half-written last line: dropped
            raise SystemExit("bad line in the middle of the resume file: %s line %d" % (path, i + 1))
        for k2, v in meta.items():
            if r.get(k2) != v: raise SystemExit("resume file %s has %s=%r, this run has %r" % (path, k2, r.get(k2), v))
        if r["idx"] != len(recs): raise SystemExit("indices in the resume file are not consecutive: %s" % path)
        if recs and r["seed"] <= recs[-1]["seed"]: raise SystemExit("seeds in the resume file do not increase: %s" % path)
        recs.append(r); good.append(l)
    if len(good) != sum(1 for l in lines if l.strip()):
        with open(path, "w", encoding="utf-8") as f: f.write("".join(x + "\n" for x in good))
    return recs


def expert_cached(renv, seed, path):
    """Expert-check results stored by (task, config, seed): they depend only on the seed, and running the check or not does not change the scene of the next setup_demo.
    The two arms share one cache file, so the second arm saves the expert check (about 30-60 s per seed). Empty path = no cache."""
    key = "%s|%s|%d" % (renv.task, renv.cfg_name, seed)
    if path and os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            try: r = json.loads(l)
            except ValueError: continue
            if r.get("key") == key: return r["ok"], r.get("info"), r.get("why")
    ok, info, why = renv.expert_check(seed)
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f: f.write(json.dumps({"key": key, "ok": bool(ok), "why": why, "info": info if ok else None}, ensure_ascii=False, default=str) + "\n")
    return ok, info, why


def run(a):
    import rt_sim as RS
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not cvd.isdigit(): raise SystemExit("REFUSE: CUDA_VISIBLE_DEVICES must be one card number")
    if a.task not in RC.TASKS or a.config not in RC.CONFIGS: raise SystemExit("bad task/config")
    if a.arm == "sup" and not a.sup_port and a.sup_mode != "always_continue": raise SystemExit("--arm sup needs --sup-port")
    arms = tuple(x for x in a.arms.split(",") if x); bad = [x for x in arms if x not in ("cont", "retry", "rephrase", "subgoal", "pregrasp")]
    if bad or "cont" not in arms: raise SystemExit("--arms must be a subset of cont,retry,rephrase,subgoal,pregrasp and contain cont: %s" % a.arms)
    allowed = RC.allowed_actions(arms)
    meta = {"task": a.task, "config": a.config, "arm": a.arm, "st_seed": RC.EVAL_SEED0, "n_target": a.n, "label": a.label,
            "sup_arms": ",".join(arms) if a.arm == "sup" else None}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    recs = load_done(a.out, meta)
    n_succ = sum(r["success"] for r in recs); now_id = len(recs); now_seed = (recs[-1]["seed"] + 1) if recs else RC.EVAL_SEED0
    print("RESUME %d done (%d succ), next seed %d" % (now_id, n_succ, now_seed), flush=True)
    renv = RS.RTEnv(a.task, RC.CONFIGS[a.config], test_num=100)
    pol = RS.Policy(a.policy_port, "cl-%s-%s-%s" % (a.task, a.config, a.arm)); consecutive = 0; gpu_checked = False
    try:
        while now_id < a.n:
            if a.max_episodes and now_id - len(recs) >= a.max_episodes: break
            seed = now_seed; t1 = time.time()
            ok_e, info, why = expert_cached(renv, seed, a.expert_cache)
            if not ok_e:
                print("skip seed=%d (%s)" % (seed, why), flush=True); now_seed += 1; continue
            try:
                renv.setup(seed, now_id)
            except Exception as e:  # noqa: BLE001
                RS.EP.safe_close_env(renv.env); print("skip seed=%d setup error %r" % (seed, e), flush=True); now_seed += 1; continue
            env = renv.env
            if not gpu_checked: RS.own_gpu_check(int(cvd), "env built"); gpu_checked = True
            instr = renv.instruction(info, seed); env.set_instruction(instr)
            objs = RS.scene_objects(env); disp = RS.object_names(objs)   # only names go into the menu; the pose is looked up when a pregrasp is executed
            pol.begin(a.task, seed, instr, RC.cl_noise_key(a.task, a.config, seed), 0)
            st = RS.new_state(instr); interv = []; queries = []; cap = renv.cap

            def on_chunk(obs, st_):
                if a.arm != "sup" or len(interv) >= a.max_interv or len(queries) >= a.max_queries: return False
                step = int(env.take_action_cnt); mv, gch = RS.motion(st_, 1); stall = RC.stalled(mv, gch) if mv["left"] is not None else False
                if not RC.ck_trigger(step, stall, cap): return False
                o = RS.sup_obs(env, st_); tq = time.time()
                if a.sup_mode == "always_continue":
                    queries.append({"step": step, "stalled": bool(stall), "action": {"action": "continue"}, "latency_s": 0.0, "mode": "always_continue"})
                    return False
                c, meta_c, cinfo = RC.make_candidates(a.cand_source, st_["instr"], o, disp, a.nr if "rephrase" in arms else 0,
                                                      a.ns if "subgoal" in arms else 0, a.np if "pregrasp" in arms else 0, port=a.cand_port,
                                                      seed=zlib.crc32(("clcand|%s|%s|%d|%d" % (a.task, a.config, seed, step)).encode()), n_samples=a.n_samples)
                q = RC.decide_payload(a.sup_mode, st_["instr"], o, c, allowed)
                try: rep = RC.ask_server(a.sup_port, q, timeout=300)
                except (OSError, ValueError) as e: rep = {"error": repr(e)[:200], "action": {"action": "continue"}}
                act = rep.get("action") or {"action": "continue"}
                if act.get("action") not in allowed: act = {"action": "continue", "disallowed": act.get("action")}
                qrec = {"step": step, "stalled": bool(stall), "action": act, "cand_fallback": cinfo.get("n_fallback"), "latency_s": round(time.time() - tq, 2),
                        "llm_latency_s": cinfo.get("llm_latency_s"), "sup_latency_s": rep.get("latency_s")}
                if rep.get("error"): qrec["error"] = rep["error"]
                if cinfo.get("llm_error"): qrec["cand_error"] = cinfo["llm_error"][:200]
                queries.append(qrec)
                if act.get("action") == "continue": return False
                run_ = RC.action_to_run(act, meta_c, disp)
                changed, irec = RS.apply_intervention(renv, st_, run_, objs, SUBH); interv.append(irec)
                return changed

            succ = False; steps0_fail = False
            try:
                succ = RS.run_policy(renv, pol, st, render=a.render, on_chunk=on_chunk)
            except Exception:  # noqa: BLE001
                import traceback
                print("rollout error:\n" + traceback.format_exc()[-1500:], flush=True)
                steps0_fail = (renv.steps == 0)
            pol.end(a.task, seed, succ)
            if steps0_fail and not succ:
                consecutive += 1; RS.EP.safe_close_env(renv.env, clear_cache=True); now_seed += 1
                print("env error before first action at seed=%d (consecutive=%d)" % (seed, consecutive), flush=True)
                if consecutive >= 5: raise RuntimeError("Aborting: 5 consecutive env errors before first action")
                continue
            consecutive = 0
            r = dict(meta, idx=now_id, seed=seed, success=bool(succ), steps=renv.steps, cap=cap, n_calls=st["n_calls"], instruction=instr,
                     n_interv=len(interv), interventions=interv, queries=queries, n_queries=len(queries), digest=RS.chunks_digest(st["chunks"]),
                     prim_charged=st.get("prim_charged", 0), prim_phys=st.get("prim_phys", 0), phys=RS.phys_count(renv.env), wall_s=round(time.time() - t1, 1), t_policy=round(st["t_policy"], 1),
                     t_sim=round(st["t_sim"], 1), n_render=st["n_render"], render=a.render, policy_port=a.policy_port, sup_port=a.sup_port,
                     adapter=a.adapter_label, cand_source=a.cand_source if a.arm == "sup" else None, code_sha=CODE_SHA, split=RC.split_of(a.task),
                     time=time.strftime("%F %T"))
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush(); os.fsync(f.fileno())
            n_succ += int(succ); now_id += 1; renv.close(); now_seed += 1
            print("EP %d seed=%d %s steps=%d/%d interv=%d wall=%.0fs | %d/%d" % (now_id, seed, "Success!" if succ else "Fail!", r["steps"], cap,
                                                                                 len(interv), r["wall_s"], n_succ, now_id), flush=True)
    finally:
        pol.close()
    if now_id >= a.n: print("Final success rate: %d/%d = %.1f%%" % (n_succ, now_id, 100.0 * n_succ / max(1, now_id)), flush=True)
    print("WORKER_END", flush=True)


# ================================================================ comparison
def mcnemar_exact(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def load_eps(globs):
    out = {}
    for g in globs:
        for f in sorted(glob.glob(g)):
            for l in open(f, encoding="utf-8"):
                try: r = json.loads(l)
                except ValueError: continue
                out[(r["task"], r["config"], r["seed"])] = r
    return out


def identity_check(B, O, keys):
    """Episodes of the supervisor arm without any intervention (n_interv=0) must have the digest, result and number of steps of the plain arm's episode with the same seed, bit for bit.
    If not, the conditions of the two arms differ (expert cache, rendering history, noise key ...) and the comparison cannot be trusted."""
    noi = [k for k in keys if not O[k].get("n_interv")]
    dig = [k for k in noi if B[k].get("digest") and O[k].get("digest")]
    bad = [{"task": k[0], "config": k[1], "seed": k[2], "base": [B[k]["digest"], B[k]["success"], B[k].get("steps")],
            "ours": [O[k]["digest"], O[k]["success"], O[k].get("steps")]} for k in dig
           if (B[k]["digest"], B[k]["success"], B[k].get("steps")) != (O[k]["digest"], O[k]["success"], O[k].get("steps"))]
    # there must be at least one episode without intervention: with none, nothing was compared, so it is not OK
    return {"n_no_interv": len(noi), "n_with_digest": len(dig), "n_identical": len(dig) - len(bad), "mismatched": bad[:20],
            "ok": not bad and len(dig) == len(noi) and len(noi) > 0}


def compare(a):
    B = load_eps(a.base); O = load_eps(a.ours); hold = set(RC.holdout_tasks()); keys = sorted(set(B) & set(O))
    groups = {"holdout": [k for k in keys if k[0] in hold], "train_tasks": [k for k in keys if k[0] not in hold], "all": keys}
    res = {}
    for g, ks in groups.items():
        n = len(ks); sb = sum(B[k]["success"] for k in ks); so = sum(O[k]["success"] for k in ks)
        b = sum(1 for k in ks if B[k]["success"] and not O[k]["success"]); c = sum(1 for k in ks if O[k]["success"] and not B[k]["success"])
        per = {}
        for k in ks:
            t = "%s/%s" % (k[0], k[1]); d = per.setdefault(t, [0, 0, 0]); d[0] += 1; d[1] += B[k]["success"]; d[2] += O[k]["success"]
        res[g] = {"n": n, "base": sb / n if n else None, "ours": so / n if n else None, "diff": (so - sb) / n if n else None,
                  "base_only": b, "ours_only": c, "mcnemar_p": mcnemar_exact(b, c),
                  "mean_interv": (sum(O[k].get("n_interv", 0) for k in ks) / n) if n else None,
                  "mean_queries": (sum(O[k].get("n_queries", len(O[k].get("queries") or [])) for k in ks) / n) if n else None,
                  "mean_prim_charged_steps": (sum(O[k].get("prim_charged", 0) for k in ks) / n) if n else None,
                  "mean_prim_phys_steps": (sum(O[k].get("prim_phys", 0) for k in ks) / n) if n else None,
                  "per_task": {t: {"n": v[0], "base": v[1], "ours": v[2]} for t, v in sorted(per.items())}}
    res["unpaired"] = {"base_only_keys": len(set(B) - set(O)), "ours_only_keys": len(set(O) - set(B))}
    res["identity_check"] = identity_check(B, O, keys)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    ic = res["identity_check"]
    print("IDENTITY_CHECK no-intervention episodes=%d with digest=%d identical=%d mismatched=%d %s" % (
        ic["n_no_interv"], ic["n_with_digest"], ic["n_identical"], len(ic["mismatched"]), "OK" if ic["ok"] else "FAIL"))
    h = res["holdout"]
    print("SUMMARY(main=holdout) n=%d base=%s ours=%s diff=%s p=%.4g" % (h["n"], h["base"], h["ours"], h["diff"], h["mcnemar_p"]))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--task", required=True); r.add_argument("--config", required=True, choices=list(RC.CONFIGS)); r.add_argument("--arm", choices=["none", "sup"], required=True)
    r.add_argument("--out", required=True); r.add_argument("--n", type=int, default=100); r.add_argument("--policy-port", type=int, required=True)
    r.add_argument("--sup-port", type=int, default=0); r.add_argument("--sup-mode", choices=["score", "generate", "always_continue"], default="score")
    r.add_argument("--arms", default=RC.DEFAULT_ARMS, help="intervention types of the supervisor (default: strict set of four; the additional arm of five adds pregrasp)")
    r.add_argument("--max-queries", type=int, default=4, help="maximal number of queries per episode"); r.add_argument("--n-samples", type=int, default=3)
    r.add_argument("--cand-source", choices=list(RC.CAND_SOURCES), default="llm"); r.add_argument("--cand-port", type=int, default=0)
    r.add_argument("--nr", type=int, default=2); r.add_argument("--ns", type=int, default=2); r.add_argument("--np", type=int, default=2)
    r.add_argument("--max-interv", type=int, default=2); r.add_argument("--render", choices=["chunk", "full"], default="chunk")
    r.add_argument("--label", default="main"); r.add_argument("--adapter-label", default="")
    r.add_argument("--expert-cache", default="", help="cache file of the expert check (shared by both arms; empty = no cache)")
    r.add_argument("--max-episodes", type=int, default=0, help="maximal number of episodes in this call (0 = no limit)")
    c = sp.add_parser("compare"); c.add_argument("--base", nargs="+", required=True); c.add_argument("--ours", nargs="+", required=True)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else compare(a)


if __name__ == "__main__":
    main()
