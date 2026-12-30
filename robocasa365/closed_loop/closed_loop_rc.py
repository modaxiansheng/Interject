"""RoboCasa365 closed loop without the camera pregrasp (arm without supervisor and supervisor arm in the same environment) and paired comparison.
The current closed loop with camera pregrasp is run_rcv.py / run_rule.py; it imports the episode table, the query rule and the policy call from this file. `run` and `compare` below are the version without pregrasp.
  run: SUP_GPU=<g> SUP_SHARD=k/n python closed_loop_rc.py run <out.jsonl> --policy none|sup --xr-port 10186 [--sup-port 47822]
       [--split pretrain] [--seed 7] [--num-trials 50] [--tasks A,B] [--episodes-per-task E] [--mode score|generate] [--cand-source llm|rule]
       [--max-interventions 3] [--max-queries 0] [--max-fail-frac 0.01]
     Episode table as in the official launch_robocasa365.sh: target50 x num_trials, episode seed = seed + index of the task in target50 x num_trials + episode,
     gym.make(split, seed=seed) -> reset(seed=episode seed), 4 history frames with interval 2, blocks of 16 steps, crop 0.95, step limit = task horizon.
     In both arms the policy noise is seeded by (id, call index) (xr_server.py), with the same episode seed and step limit. GPU (EGL) rendering is not reproducible bit by bit
     (the same physical state can render to different images), so the two arms are NOT identical bit by bit even before the first intervention; the paired difference contains rerun noise.
     Its size is measured by an independent rerun of the arm without supervisor (--episodes-per-task 5, other output folder; compare --noise-a/--noise-b).
     Supervisor arm: the query rule equals the rule for checkpoint candidates in data generation, by the same function (query_trigger -> GB.ck_trigger + RC.ck_grid): block borders;
       grid = max(96, floor(horizon/4) aligned to 16), standstill; no query at step 0, less than 160 steps before the horizon, or inside a subgoal window. If every answer is continue,
       the query steps equal the checkpoint candidates of the same trajectory in data generation; data generation then picks at most 3 of them (standstill first, evenly spread) for branching,
       so the training checkpoints are a subset of the query points of the closed loop (the distributions are not identical).
       Observation = proprioception and progress only (rc_sim.Tracker.observe); candidates come from propose of the same service (base model) or from rule templates; decision by score (default) / generate.
       Interventions are executed as in data generation (retry script; rephrase holds until the next intervention; subgoal returns to the original instruction after 160 steps).
       At most --max-interventions interventions other than continue per episode (default 3 = checkpoint limit per trunk in data generation).
       Queries answered with continue do not count. No query after the limit is reached. --max-queries>0 also limits the number of queries (default 0 = no limit, safety valve only).
       An unreachable supervisor service, a service error or a failed proposal (fallback to rules) is counted: such an episode gets program_error (run again on resume),
       and if the failures of this shard exceed max(2, --max-fail-frac x queries) the shard exits with code 3, so that the supervisor arm cannot silently turn into the baseline.
     Resume by id; one JSON line per episode.
  compare: python closed_loop_rc.py compare --base 'cl/none/out_*.jsonl' --ours 'cl/sup/out_*.jsonl' [--official <scheduler folder>]
                                           [--noise-a 'cl/none/out_*.jsonl' --noise-b 'cl/none_rep/out_*.jsonl']
     Paired by id: success rate, paired difference, discordant counts and exact McNemar p, overall and for atomic_seen / composite_seen / composite_unseen;
     noise floor = rate of discordant outcomes between two runs of the arm without supervisor on the same episodes.
"""
import argparse, glob, json, math, os, sys, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "collect"))
import rc_common as RC  # noqa: E402
SC = RC.patch_sup_common()
import gen_branches as GB  # noqa: E402
import gen_branches_rc as G  # noqa: E402

CL_SHA = __import__("hashlib").sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
# fields that must be equal in both arms (checked by compare; no paired result if they differ)
CONSIST_KEYS = ("xr_attn", "site", "code_sha256", "dep_sha", "xr_weights_sha", "max_interventions", "ck_rule", "propose_n")


def episodes(split, seed, num_trials, tasks=None, per_task=0):
    """Official episode table (same numbering as dynamic_eval.initialize_queue). per_task>0: only the first per_task episodes of every task (for the noise-floor rerun)."""
    out = []
    for ti, t in enumerate(RC.TARGET50):
        if tasks and t not in tasks: continue
        for e in range(num_trials):
            if per_task and e >= per_task: continue
            g = ti * num_trials + e
            out.append({"id": "%s|s%d|%s|%03d" % (split, seed, t, e), "task": t, "task_index": ti, "episode": e, "global_episode_index": g,
                        "ep_seed": seed + g, "category": RC.target_category(t)})
    return out


def query_trigger(steps, shift, cap, stall, sub_until, n_interventions, n_queries, max_interventions, max_queries=0):
    """Does the supervisor arm query at this block border? Returns "grid" / "stall" / None. The grid uses the original horizon (RC.ck_grid(cap)); after a retry it is shifted by the phase `shift` of the block borders.
    Same GB.ck_trigger call as gen_branches_rc.trunk_trigger; no query inside a subgoal window, after the last allowed intervention, or after max_queries queries (if >0)."""
    if sub_until >= 0 or n_interventions >= max_interventions or (max_queries and n_queries >= max_queries): return None
    return GB.ck_trigger(steps - shift, stall, cap - shift, grid=RC.ck_grid(cap), min_left=G.MIN_LEFT, adaptive=True)


def decide(a, instr, obs, cands):
    """Ask the supervisor. Returns (action dict, source, latency, part of the raw reply). A service error or an unreachable service counts as continue and is recorded."""
    q = {"mode": a.mode, "instruction": instr, "obs": obs, "cands": cands}
    try:
        rep = SC.ask_server(a.sup_port, q, timeout=300)
    except (OSError, ValueError) as e:
        return {"action": "continue"}, "server_unreachable_continue", None, repr(e)[:200]
    if rep.get("error"): return {"action": "continue"}, "server_error_continue", rep.get("latency_s"), str(rep["error"])[:200]
    act = rep.get("action") or {"action": "continue"}
    if a.mode == "generate" and not rep.get("parse_ok", True): return {"action": "continue"}, "parse_fail_continue", rep.get("latency_s"), str(rep.get("raw"))[:200]
    if act.get("action") not in ("continue", "retry", "rephrase", "subgoal"): return {"action": "continue"}, "unsupported_action_continue", rep.get("latency_s"), json.dumps(act)[:200]
    return act, "supervisor_" + a.mode, rep.get("latency_s"), (rep.get("scores") if a.mode == "score" else str(rep.get("raw"))[:200])


def episode_loop(a, uid, cap, instr0, R, ps, tr, home, infer, rec, cand_fn=None, decide_fn=None):
    """Step loop of one episode (shared by both arms; tests/cpu_timing_test.py runs it with a mock Runner).
    R.runner: step(act, ps, tr) -> (obs, ok, done), retry(ps, tr, steps, cap, home) -> (steps, ok); R.stream_seed(stream name, call index);
    tr: stalled / observe / n_calls; ps.plan: action block buffer; infer(ps, instruction, seed) -> one action block. cand_fn / decide_fn default to RC.make_candidates_rc / decide.
    Returns (steps, ok); queries and interventions are written into rec."""
    cand_fn = cand_fn or RC.make_candidates_rc; decide_fn = decide_fn or decide; instr = instr0
    steps = 0; ok = False; last_ck = -10 ** 9; nc = 0; sub_until = -1; stream = uid; shift = 0   # shift: the retry script is not a multiple of 16 steps long, so the grid follows the phase of the block borders
    while steps < cap and not ok:
        if not ps.plan:
            if steps == sub_until: instr = instr0; sub_until = -1          # end of the subgoal window: back to the original instruction (the buffer is empty here)
            trig = None
            if a.policy == "sup":
                trig = query_trigger(steps, shift, cap, tr.stalled(steps, last_ck), sub_until, rec["n_interventions"], rec["n_queries"],
                                     a.max_interventions, a.max_queries)
            if trig:
                last_ck = steps; tq = time.time(); ob = tr.observe(steps, cap)
                c, meta, info = cand_fn(a.cand_source, instr0, ob, G.NR, G.NS, port=a.sup_port,
                                 seed=zlib.crc32(("cand|%s|%d" % (uid, steps)).encode()))
                act, src, lat, raw = decide_fn(a, instr0, ob, {k2: c.get(k2, []) for k2 in ("rephrase", "subgoal")}); rec["n_queries"] += 1
                if not src.startswith("supervisor_") or (a.cand_source == "llm" and info.get("llm_error")): rec["n_sup_failures"] += 1
                iv = {"step": steps, "trigger": trig, "decision": act, "source": src, "latency_s": lat, "cands": c, "cand_meta": meta,
                      "cand_fallback": info.get("n_fallback"), "raw": raw}
                kind = act["action"]
                if kind == "retry":
                    steps, ok = R.runner.retry(ps, tr, steps, cap, home); iv["interv_end_step"] = steps; instr = instr0; shift = steps % G.REPLAN
                elif kind == "rephrase":
                    instr = str(act.get("instruction") or instr0); ps.plan.clear()
                elif kind == "subgoal":
                    instr = str(act.get("instruction") or instr0); ps.plan.clear(); sub_until = min(cap, steps + G.SUBH)
                    sub_until = steps + ((sub_until - steps + G.REPLAN - 1) // G.REPLAN) * G.REPLAN   # align to the block border
                iv["executed"] = kind; iv["wall_s"] = round(time.time() - tq, 2); rec["interventions"].append(iv)
                if kind != "continue": rec["n_interventions"] += 1
                if ok or steps >= cap: break
            if not ps.plan:
                ps.plan.extend(infer(ps, instr, R.stream_seed(stream, nc))); nc += 1; tr.n_calls += 1
        _, ok, dn = R.runner.step(ps.plan.popleft(), ps, tr); steps += 1
        if dn: break
    return steps, ok


def run(a):
    gpu = G.check_gpu_env()
    k, n = map(int, os.environ.get("SUP_SHARD", "0/1").split("/"))
    eps = episodes(a.split, a.seed, a.num_trials, set(a.tasks.split(",")) if a.tasks else None, a.episodes_per_task)[k::n]
    if a.max_episodes: eps = eps[:a.max_episodes]
    # resume: scan the whole output folder (not only the file of this shard), so that finished episodes are not run again with another number of shards
    done = G.done_ids([a.done_glob or os.path.join(os.path.dirname(os.path.abspath(a.out)), "out_*.jsonl"), a.out],
                      ok=lambda r: not r.get("program_error") and r.get("success") is not None)
    eps = [e for e in eps if e["id"] not in done]
    print("shard %d/%d policy=%s: %d to run, %d done" % (k, n, a.policy, len(eps), len(done)), flush=True)
    if not eps: print("WORKER_END", flush=True); return
    import gymnasium as gym
    import robocasa  # noqa: F401
    from robocasa.utils.env_utils import convert_action
    from robocasa.utils.dataset_registry_utils import get_task_horizon
    import rc_sim
    entry = G.setup_xr()
    ec = entry.EvalClient(model_path=G.XR_MODEL, host="127.0.0.1", port=a.xr_port, robot_type=entry.ROBOT_TYPE, crop_ratio=G.CROP)
    infer = G.make_infer(ec, entry); print("model ready (xr server 127.0.0.1:%d)" % a.xr_port, flush=True)
    if a.policy == "sup":
        try: print("supervisor ping:", SC.ask_server(a.sup_port, {"mode": "ping"}, timeout=30), flush=True)
        except (OSError, ValueError) as e: print("SUP_SERVER_UNAVAILABLE: supervisor service not reachable, the supervisor arm cannot run (exit code 3):", repr(e)[:200], flush=True); sys.exit(3)
    chk = {"env": False}; FAIL = {"q": 0, "fail": 0}

    class NS_: pass
    for ep in eps:
        t1 = time.time(); uid = ep["id"]; cap = a.horizon or get_task_horizon(ep["task"])
        rec = dict(ep, split=a.split, seed=a.seed, horizon=cap, policy=a.policy, env_impl="sup_rc/closed_loop_rc.py (in-process, seeded xr_server)",
                   xr_attn=os.environ.get("SUP_RC_XR_ATTN", "flash_attention_2"), xr_weights_sha=os.environ.get("SUP_RC_XR_WEIGHTS_SHA"),
                   code_sha256=CL_SHA, dep_sha256=RC.DEP_SHA, dep_sha=RC.DEP_SHA_DIGEST, ck_rule=RC.CK_MODE,
                   propose_n=int(os.environ.get("SUP_RC_PROPOSE_N", "1")), site=RC.SITE, prompt_version=RC.PROMPT_VERSION, success=None, steps=None, program_error=None,
                   max_interventions=a.max_interventions, max_queries=a.max_queries, ck_grid=RC.ck_grid(cap), n_sup_failures=0,
                   supervisor=({"port": a.sup_port, "mode": a.mode, "cand_source": a.cand_source} if a.policy == "sup" else None),
                   n_queries=0, n_interventions=0, interventions=[], time=time.strftime("%F %T"))
        genv = None
        try:
            genv = gym.make("robocasa/%s" % ep["task"], split=a.split, seed=a.seed).unwrapped
            obs, _ = entry.reset_env(genv, ep["ep_seed"])
            if not chk["env"]: SC.gpu_guard(gpu, "env built"); chk["env"] = True
            instr0 = str(obs["annotation.human.task_description"]); instr = instr0; rec["instruction"] = instr0
            R = NS_(); R.runner = rc_sim.Runner(genv, convert_action); R.stream_seed = rc_sim.stream_seed
            ps = rc_sim.PolicyState(obs, G.OBS_H, G.OBS_I, entry.observation_to_state); tr = rc_sim.Tracker(obs); home = rc_sim.proprio(obs)[0].copy()
            steps, ok = episode_loop(a, uid, cap, instr0, R, ps, tr, home, infer, rec)
            rec.update(success=bool(ok), steps=steps)
            if rec["n_sup_failures"]: rec["program_error"] = "supervisor_server_failure %d/%d queries (the episode is run again on resume)" % (rec["n_sup_failures"], rec["n_queries"])
        except Exception as error:  # noqa: BLE001
            import traceback
            rec.update(program_error=repr(error)[:300], tb=traceback.format_exc()[-1500:])
        finally:
            try: genv.close()
            except Exception: pass  # noqa: BLE001
        rec["wall_s"] = round(time.time() - t1, 1)
        with open(a.out, "a") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(json.dumps({x: rec.get(x) for x in ("id", "success", "steps", "n_queries", "n_interventions", "n_sup_failures", "wall_s", "program_error")}), flush=True)
        FAIL["q"] += rec["n_queries"]; FAIL["fail"] += rec["n_sup_failures"]
        if FAIL["fail"] > max(2, a.max_fail_frac * FAIL["q"]):
            print("SUP_FAILURES %d / %d queries" % (FAIL["fail"], FAIL["q"]), flush=True)   # also printed on abort
            print("SUP_FAILURE_ABORT: supervisor service failed %d times / %d queries, above the limit, this shard exits (exit code 3)" % (FAIL["fail"], FAIL["q"]), flush=True); sys.exit(3)
    print("SUP_FAILURES %d / %d queries" % (FAIL["fail"], FAIL["q"]), flush=True)
    print("WORKER_END", flush=True)


# ================================================================ comparison
def mcnemar_exact(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def load_raw(globs):
    """All records (program_error included); several lines with one id: a record with an outcome wins, otherwise the last one."""
    out = {}
    for g in globs:
        for f in sorted(glob.glob(g)):
            for l in open(f):
                try: r = json.loads(l)
                except ValueError: continue
                if not isinstance(r, dict) or not r.get("id"): continue
                good = not r.get("program_error") and r.get("success") is not None
                if good or r["id"] not in out or not out[r["id"]].get("_good"): out[r["id"]] = dict(r, _good=good)
    return out


def load_results(globs):
    return {k: v for k, v in load_raw(globs).items() if v["_good"]}


def consistency(arms):
    """arms = {name: {id: record}} (valid records only). Set of values of every CONSIST_KEYS field within and across arms; ok=False if any field has more than one value.
    Records of the official queue (--official) do not have these fields and are skipped."""
    vals = {}; per = {}
    for nm, recs in arms.items():
        if not recs or all("site" not in r for r in recs.values()): continue
        per[nm] = {}
        for kk in CONSIST_KEYS:
            v = sorted({json.dumps(r.get(kk), sort_keys=True) for r in recs.values()}); per[nm][kk] = v; vals.setdefault(kk, set()).update(v)
    bad = {kk: sorted(v) for kk, v in vals.items() if len(v) > 1}
    return {"ok": not bad, "mismatch": bad, "per_arm": per}


def coverage(name, raw, expected_ids):
    """Missing episodes / program_error of one arm relative to the expected episode table (overall and three groups)."""
    out = {}
    for cat in ("all", "atomic_seen", "composite_seen", "composite_unseen"):
        ids = [i for i, c in expected_ids.items() if cat == "all" or c == cat]
        out[cat] = {"expected": len(ids), "valid": sum(1 for i in ids if i in raw and raw[i]["_good"]),
                    "program_error": sum(1 for i in ids if i in raw and not raw[i]["_good"]), "missing": sum(1 for i in ids if i not in raw)}
    return out


def load_official(qdir, split, seed, num_trials=50):
    """results/*.json of an official dynamic_eval queue folder -> {id: {success, steps, category}} (same ids as in this file)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(qdir, "results", "*.json"))):
        d = json.load(open(f)); j = d["job"]; e = d["stats"]["episodes"][0]
        uid = "%s|s%d|%s|%03d" % (split, seed, j["env_name"], j["episode"])
        out[uid] = {"id": uid, "success": bool(e["success"]), "steps": e["steps"], "category": RC.target_category(j["env_name"]), "task": j["env_name"]}
    return out


def compare_groups(base, ours):
    ids = sorted(set(base) & set(ours)); groups = {"all": ids}
    for cat in ("atomic_seen", "composite_seen", "composite_unseen"): groups[cat] = [i for i in ids if (ours[i].get("category") or RC.target_category(ours[i]["task"])) == cat]
    res = {}
    for g, xs in groups.items():
        b = sum(1 for i in xs if not base[i]["success"] and ours[i]["success"]); c = sum(1 for i in xs if base[i]["success"] and not ours[i]["success"])
        nb = sum(bool(base[i]["success"]) for i in xs); no = sum(bool(ours[i]["success"]) for i in xs); n = len(xs)
        res[g] = {"n": n, "base_sr": round(nb / n, 4) if n else None, "ours_sr": round(no / n, 4) if n else None, "diff": round((no - nb) / n, 4) if n else None,
                  "ours_only": b, "base_only": c, "mcnemar_p": round(mcnemar_exact(b, c), 5)}
    return res


def noise_floor(na, nb):
    """Rate of discordant outcomes between two runs of the arm without supervisor (same ids and seeds): lower reference for paired differences caused by rerun noise (non-deterministic rendering)."""
    ids = sorted(set(na) & set(nb)); out = {}
    for cat in ("all", "atomic_seen", "composite_seen", "composite_unseen"):
        xs = ids if cat == "all" else [i for i in ids if (na[i].get("category") or RC.target_category(na[i]["task"])) == cat]
        d = sum(1 for i in xs if bool(na[i]["success"]) != bool(nb[i]["success"])); ab = sum(1 for i in xs if na[i]["success"] and not nb[i]["success"])
        out[cat] = {"n": len(xs), "disagree": d, "disagree_rate": round(d / len(xs), 4) if xs else None, "a_only": ab, "b_only": d - ab,
                    "a_sr": round(sum(bool(na[i]["success"]) for i in xs) / len(xs), 4) if xs else None,
                    "b_sr": round(sum(bool(nb[i]["success"]) for i in xs) / len(xs), 4) if xs else None}
    return out


def compare(a):
    raw_b = load_raw(a.base) if a.base else {}; raw_o = load_raw(a.ours)
    base = {k: v for k, v in raw_b.items() if v["_good"]}
    if a.official: base = load_official(a.official, a.split, a.seed); raw_b = {k: dict(v, _good=True) for k, v in base.items()}
    ours = {k: v for k, v in raw_o.items() if v["_good"]}
    na_, nb_ = (load_results(a.noise_a), load_results(a.noise_b)) if a.noise_a and a.noise_b else ({}, {})
    cons = consistency({"base": {} if a.official else base, "ours": ours, "noise_a": na_, "noise_b": nb_})
    exp_all = {e["id"]: e["category"] for e in episodes(a.split, a.seed, a.num_trials)}
    exp_nb = {e["id"]: e["category"] for e in episodes(a.split, a.seed, a.num_trials, per_task=a.noise_ept)} if a.noise_b else {}
    cov = {"base": coverage("base", raw_b, exp_all), "ours": coverage("ours", raw_o, exp_all)}
    if a.noise_b: cov["noise_b"] = coverage("noise_b", load_raw(a.noise_b), exp_nb)
    if not cons["ok"] and not a.allow_mismatch:
        print(json.dumps({"error": "the arms differ in %s, no paired comparison (--allow-mismatch prints it anyway, for diagnosis only)" % ",".join(cons["mismatch"]), "consistency": cons, "coverage": cov},
                         indent=1, ensure_ascii=False)); sys.exit(4)
    res = compare_groups(base, ours)
    ni = [i for i in set(base) & set(ours) if ours[i].get("n_interventions") == 0 and ours[i].get("policy") == "sup"]
    nd = sum(1 for i in ni if bool(base[i]["success"]) != bool(ours[i]["success"]))
    nf = noise_floor(load_results(a.noise_a), load_results(a.noise_b)) if a.noise_a and a.noise_b else None
    out = {"base": a.official or a.base, "ours": a.ours, "n_base": len(base), "n_ours": len(ours), "groups": res,
           "consistency": cons, "coverage": cov,
           "noise_floor": {"none_vs_none_rerun": nf,
                           "note": "main reference: discordant rate of two runs of the arm without supervisor (--noise-a/--noise-b); compare the paired difference / discordant counts with it"},
           "reference_only_biased": {"n_sup_episodes_without_intervention": len(ni), "success_disagree": nd,
                                     "note": "episodes in which the supervisor did not intervene vs arm without supervisor: intervening depends on episode difficulty, so this is biased and for reference only"},
           "note": "main conclusion from the arm without supervisor in the same environment (--base); differences to --official include the unseeded random stream of the official server"}
    print(json.dumps(out, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("out"); r.add_argument("--policy", choices=["none", "sup"], required=True)
    r.add_argument("--xr-port", type=int, default=int(os.environ.get("SUP_RC_XR_PORT", "10186")))
    r.add_argument("--sup-port", type=int, default=int(os.environ.get("SUP_RC_SUP_PORT", "47822")))
    r.add_argument("--mode", choices=["score", "generate"], default="score"); r.add_argument("--cand-source", choices=["llm", "rule"], default="llm")
    r.add_argument("--split", choices=["pretrain", "target"], default="pretrain"); r.add_argument("--seed", type=int, default=7)
    r.add_argument("--num-trials", type=int, default=50); r.add_argument("--tasks", default=""); r.add_argument("--horizon", type=int, default=0)
    r.add_argument("--max-episodes", type=int, default=0, help="run only the first N episodes of this shard (for tests)")
    r.add_argument("--episodes-per-task", type=int, default=0, help="run only the first E episodes of every task (noise-floor rerun of the arm without supervisor, e.g. 5 -> 250 episodes)")
    r.add_argument("--max-interventions", type=int, default=int(os.environ.get("SUP_CL_MAX_INTERV", "3")), help="most interventions other than continue per episode (continue does not count)")
    r.add_argument("--max-queries", type=int, default=int(os.environ.get("SUP_CL_MAX_QUERIES", "0")), help="most queries per episode (0 = no limit, safety valve only)")
    r.add_argument("--done-glob", default="", help="jsonl glob used to find finished episodes (default = out_*.jsonl in the folder of the output file)")
    r.add_argument("--max-fail-frac", type=float, default=float(os.environ.get("SUP_CL_MAX_FAIL_FRAC", "0.01")), help="highest allowed fraction of failed supervisor queries (above it the shard exits)")
    c = sp.add_parser("compare"); c.add_argument("--base", nargs="*", default=[]); c.add_argument("--ours", nargs="+", required=True)
    c.add_argument("--official", default="", help="official queue folder (scheduler output of the official evaluation)"); c.add_argument("--split", default="pretrain")
    c.add_argument("--seed", type=int, default=7)
    c.add_argument("--noise-a", nargs="*", default=[]); c.add_argument("--noise-b", nargs="*", default=[])
    c.add_argument("--num-trials", type=int, default=50); c.add_argument("--noise-ept", type=int, default=5, help="episodes per task of the noise-floor rerun (to count missing episodes of noise_b)")
    c.add_argument("--allow-mismatch", action="store_true", help="print the comparison even if the arms are not consistent (for diagnosis only)")
    a = ap.parse_args()
    {"run": run, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
