"""RoboCasa365 closed loop with the camera pregrasp: one worker (one shard). Based on closed_loop_rc.py (its functions are imported).
Per episode: plain policy, at checkpoints (closed_loop_rc.query_trigger, at most 3 queries, 1 intervention) candidates from the base-model proposer, camera localiser + gate (collect/vexec_rc.decide), supervisor score + tau gate, execution as in data generation;
then a same-state control: the simulator state saved just before the intervention is continued by the plain policy (control). --audit 1: the state is saved before the FIRST query and always replayed -> shows that asking changes nothing.
LOUD STOPS (process exit, no record written): 3 = any server unreachable / error / wrong identity, 4 = unknown or unlisted action, wrong gate arithmetic or simulator state touched by the localiser, 7 = output holds records of another identity. Nothing is ever turned into "continue".
Hang limit: RCV_HANG_S (default 3600) per episode, faulthandler watchdog thread -> traceback + process exit 1 (the queue retries the shard, then reports it as failed).
Simulator truth is only read by VX.truth() after the decision is fixed and only goes to the log."""
import argparse, copy, csv, faulthandler, glob, hashlib, json, os, random, sys, time, types, zlib
H = os.path.dirname(os.path.abspath(__file__)); RCD = os.path.dirname(H); C = os.path.dirname(RCD)
sys.path[:0] = [os.path.join(RCD, "pairs"), H, os.path.join(RCD, "collect")]; sys.path.append(os.path.join(C, "libero_pro/closed_loop"))
import strict_rc_vpg as SV, closed_loop_rc as CL, vexec_rc as VX, uni_gate_vpg as UG  # noqa: E402
G, RC, SC = CL.G, CL.RC, SV.SC; fsha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); canon = lambda d: hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
PIN = {"collect/vexec_rc.py": "40acf9234dcab4df", "collect/vgate.py": "8bdfa137a7fd5cee", "collect/vserve_rc.py": "dea1c5019b69c498", "closed_loop/closed_loop_rc.py": "763083a53ef057c8", "collect/gen_branches_rc.py": "c4ff3ed80cc83455"}   # = the code that made the training data (comments and paths apart)
ENVF = ["closed_loop/closed_loop_rc.py", "collect/gen_branches_rc.py", "collect/rc_sim.py", "collect/rc_common.py", "collect/xr_server.py", "closed_loop/run_rcv.py"]; SUPF = ["pairs/strict_rc_vpg.py", "collect/vexec_rc.py", "collect/vgate.py", "collect/vserve_rc.py", "collect/rc_infer.py"]
HOLD = set(json.load(open(os.path.join(RCD, "heldout_task_names.json"))))


class Stop(SystemExit):
    def __init__(s, code, *w): print("LOUD_STOP code=%d" % code, *w, flush=True); super().__init__(code)


def check_table(R, kind):
    ids = {r["id"] for r in R}; gen = all(int(r["ep_seed"]) >= RC.GEN_SEED_BASE and not RC.seed_is_eval(int(r["ep_seed"])) and r["task"] not in RC.TARGET50 for r in R) and all(r["split"] == "pretrain" for r in R)
    ok = {"train": gen and not any(r["task"] in HOLD for r in R), "pilot": gen and all(r["task"] in HOLD for r in R),
          "official": os.environ.get("RCV_ALLOW_OFFICIAL") == "1" and ids <= {e["id"] for e in CL.episodes("pretrain", 7, 50)} and all(r["task"] in RC.TARGET50 for r in R)}.get(kind)
    if not R or len(ids) != len(R) or not ok: raise SystemExit("REFUSE: job table is not of kind %r" % kind)
    return R


def ask(name, port, q, timeout=300):
    try: r = SC.ask_server(port, q, timeout=timeout)
    except (OSError, ValueError) as e: raise Stop(3, "SERVER_DEAD", name, repr(e)[:300])
    if not isinstance(r, dict) or r.get("error"): raise Stop(3, "SERVER_ERROR", name, str(r)[:400])
    return r


def check_decision(rep, instr, obs, cands, si):
    """client-side re-check of everything the server claims. Returns the action."""
    if rep.get("server_id") != si["server_id"]: raise Stop(3, "supervisor changed identity")
    menu = SV.validate(SV.messages(instr, obs, cands)); act = rep.get("action"); sc = rep.get("scores")
    if not isinstance(act, dict) or act.get("action") not in SV.ACTIONS: raise Stop(4, "UNKNOWN_ACTION", str(act)[:200])
    if SC.action_text(act) not in menu or not isinstance(sc, dict) or list(sc) != menu: raise Stop(4, "UNLISTED_ACTION", str(act)[:200], menu)
    A = [json.loads(x) for x in menu]; j, m = UG.choose(A, [sc[x] for x in menu], float(si["identity"]["tau"]))
    if A[j] != act or m != rep.get("margin"): raise Stop(4, "GATE_MISMATCH", act, A[j], m, rep.get("margin"))
    return act


def make_trace(sim, obs):
    class Trace(sim.Tracker):
        """original tracker + sha256 over every executed action (for run-to-run comparisons)."""
        def on_step(s, act, o, scripted=False):
            import numpy as np
            s.digest.update(np.asarray(act, dtype="<f4").tobytes()); super().on_step(act, o, scripted)
    t = Trace(obs); t.digest = hashlib.sha256(); return t


def traced(infer, a, entry):
    """policy call + a hash line [physics, proprio, camera images, instruction + seed, returned actions]; read-only, for run-to-run comparisons (record field trace)."""
    import numpy as np
    h = lambda b: hashlib.sha256(b).hexdigest()[:10]; ar = lambda x: np.ascontiguousarray(np.asarray(x)).tobytes()

    def f(ps, instr, seed):
        st, im = ps.history(entry.sample_history); act = infer(ps, instr, seed)
        a.trace.append([a.phys(), h(ar(st)), h(b"".join(ar(x) for k in sorted(im) for x in im[k])), h(("%s|%s" % (instr, seed)).encode()), h(np.asarray(act, dtype="<f4").tobytes())]); return act
    return f


def fork(sim, genv, ps, tr, step, nc):
    import numpy as np
    if len(ps.plan) or nc != tr.n_calls: raise Stop(4, "fork inside an action chunk")
    t = copy.copy(tr); t.eef = list(tr.eef); t.base = list(tr.base); t.digest = tr.digest.copy()
    f = {"snap": sim.snapshot(genv), "ps": ps.copy(), "tr": t, "step": step, "nc": nc, "crc": sim.phys_digest(genv), "py": random.getstate(), "np": np.random.get_state()}; back(sim, genv, f); return f


def back(sim, genv, f):
    import numpy as np
    sim.restore(genv, f["snap"]); random.setstate(f["py"]); np.random.set_state(f["np"])
    if sim.phys_digest(genv) != f["crc"]: raise Stop(4, "restored state differs")


def control(sim, genv, f, runner, cap, infer, uid, instr, rec):
    if f is None: return {"shared": True, "success": rec["success"], "steps": rec["steps"], "action_sha": rec["action_sha"], "fork": None}
    back(sim, genv, f); ps, tr, steps, nc = f["ps"], f["tr"], f["step"], f["nc"]; ok = False
    while steps < cap and not ok:
        if not ps.plan: ps.plan.extend(infer(ps, instr, sim.stream_seed(uid, nc))); nc += 1; tr.n_calls += 1
        _, ok, dn = runner.step(ps.plan.popleft(), ps, tr); steps += 1
        if dn: break
    return {"shared": False, "fork": f["step"], "success": bool(ok), "steps": steps, "action_sha": tr.digest.hexdigest()}


def query(a, si, sim, genv, uid, steps, cap, instr0, ps, tr, trig):
    import mujoco, vcl_common as VC
    t0 = time.time(); ob = tr.observe(steps, cap); rel = G.save_imgs(a.img, uid, steps, ps.last); imgs = {k: os.path.join(a.img, v) for k, v in rel.items()}
    c, meta, info = RC.make_candidates_rc("llm", instr0, ob, G.NR, G.NS, port=a.cand_port, seed=zlib.crc32(("cand|%s|%d" % (uid, steps)).encode())); VX.check_cand(info); t1 = time.time()
    ms = genv.env.sim; gd = VC.RenderGuard(types.SimpleNamespace(rs=types.SimpleNamespace(sim=ms)), (mujoco, ms.model._model, ms.data._data))
    v = VX.decide(genv, instr0, a.loc_port, os.path.join(a.img, uid.replace("|", "_"), "loc%04d" % steps)); g = gd.restore(); t2 = time.time()
    if not g["sim_state_unchanged"]: raise Stop(4, "localiser render changed the simulator state")
    cands = {"rephrase": c["rephrase"], "subgoal": c["subgoal"], "vpregrasp": [v["phrase"]] if v["pass"] else []}; obs = SV.clean_obs(ob)
    rep = ask("supervisor", a.sup_port, {"mode": "score", "instruction": instr0, "obs": obs, "cands": cands, "imgs": imgs}); act = check_decision(rep, instr0, obs, cands, si)
    return v, act, {"step": steps, "trigger": trig, "decision": act, "margin": rep["margin"], "scores": rep["scores"], "server_id": rep["server_id"], "prompt_user": rep["prompt_user"], "prompt_sha": rep["prompt_sha"], "n_images": rep["n_images"],
                    "cands": cands, "cand_meta": meta, "cand_raw": info.get("llm_raw"), "cand_fallback": info.get("n_fallback"), "vpg": v, "render_guard": g, "img_sha": {k: fsha(p)[:16] for k, p in imgs.items()},
                    "t_cand": round(t1 - t0, 2), "t_loc": round(t2 - t1, 2), "t_sup": round(time.time() - t2, 2)}


def episode(a, si, sim, genv, runner, infer, obs, uid, cap, rec):
    """closed_loop_rc.episode_loop with the new action, the fork and loud errors."""
    instr0 = instr = rec["instruction"]; R = genv; ps = sim.PolicyState(obs, G.OBS_H, G.OBS_I, a.to_state); tr = make_trace(sim, obs); home = sim.proprio(obs)[0].copy()
    steps = nc = 0; ok = False; last = -10 ** 9; sub = -1; fk = None
    while steps < cap and not ok:
        if not ps.plan:
            if steps == sub: instr = instr0; sub = -1
            trig = CL.query_trigger(steps, 0, cap, tr.stalled(steps, last), sub, rec["n_interventions"], rec["n_queries"], UG.MAX_I, UG.MAX_Q) if a.policy == "sup" else None
            if trig:
                last = steps
                if a.audit and fk is None: fk = fork(sim, R, ps, tr, steps, nc)
                v, act, iv = query(a, si, sim, R, uid, steps, cap, instr0, ps, tr, trig); rec["n_queries"] += 1; kind = act["action"]
                iv["vpg_truth_log"] = VX.truth(genv, v)      # after the decision; log only
                if kind != "continue" and fk is None: fk = fork(sim, R, ps, tr, steps, nc)
                if kind == "continue": pass
                elif kind == "retry": steps, ok = runner.retry(ps, tr, steps, cap, home)
                elif kind == "rephrase": instr = act["instruction"]; ps.plan.clear()
                elif kind == "subgoal": instr = act["instruction"]; ps.plan.clear(); sub = steps + ((min(cap, steps + G.SUBH) - steps + G.REPLAN - 1) // G.REPLAN) * G.REPLAN
                elif kind == "pregrasp":
                    if not v["pass"] or act["object"] != v["phrase"]: raise Stop(4, "pregrasp chosen without a passed gate")
                    steps, ok, iv["exec"] = VX.execute(runner, ps, tr, steps, cap, v["target_base"], sim.proprio)
                else: raise Stop(4, "UNKNOWN_ACTION", kind)
                iv.update(executed=kind, end_step=steps); rec["interventions"].append(iv); rec["n_interventions"] += kind != "continue"
                if ok or steps >= cap: break
            if not ps.plan: ps.plan.extend(infer(ps, instr, sim.stream_seed(uid, nc))); nc += 1; tr.n_calls += 1
        _, ok, dn = runner.step(ps.plan.popleft(), ps, tr); steps += 1
        if dn: break
    rec.update(success=bool(ok), steps=steps, action_sha=tr.digest.hexdigest(), trace=a.trace); a.trace = []; rec["control"] = control(sim, genv, fk, runner, cap, infer, uid, instr0, rec); rec["control_trace"] = a.trace


def identity(a):
    code = lambda L: {f: fsha(os.path.join(RCD, f)) for f in L}
    for f, v in PIN.items():
        if fsha(os.path.join(RCD, f))[:16] != v: raise SystemExit("REFUSE: %s is not the version that made the training data" % f)
    test_ck = a.table == "train" and os.environ.get("RCV_TEST_CK") == RC.CK_MODE      # tests only: denser checkpoints
    if ("auto" if test_ck else RC.CK_MODE, G.NR, G.NS, G.SUBH, G.MIN_LEFT, G.REPLAN) != ("auto", 2, 2, 160, 160, 16) or os.environ.get("SUP_RC_PROPOSE_N", "1") != "1" or not G.SAVE_IMG: raise SystemExit("REFUSE: generator switches are not at their defaults")
    d = {"variant": "rcv_cl_v1", "table": a.table, "jobs_sha256": fsha(a.jobs), "env": {"code": code(ENVF), "dep_sha": RC.DEP_SHA_DIGEST, "xr_weights_sha": os.environ["SUP_RC_XR_WEIGHTS_SHA"], "xr_attn": os.environ["SUP_RC_XR_ATTN"], "site": RC.SITE}, "policy": a.policy, "audit": a.audit, "ck": RC.CK_MODE}; si = None
    if a.policy == "sup":
        si = ask("supervisor", a.sup_port, {"mode": "ping"}); ci = ask("proposer", a.cand_port, {"mode": "ping"}); li = ask("localiser", a.loc_port, {"mode": "ping"})
        if ci.get("adapter") is not None or ci.get("weights_kind") != "base" or ci.get("prompt_version") != "rc_prompt_v1": raise SystemExit("REFUSE: the proposer must be the base model with the instruction + proprioception prompt: %s" % ci)
        I = si["identity"]
        if a.expect_tau != I["tau"] or (I["test_bonus"] and not a.allow_test_bonus) or I["code"].get("robocasa365/pairs/strict_rc_vpg.py") != fsha(SV.__file__): raise SystemExit("REFUSE: supervisor identity %s" % I)
        d.update(sup_code=code(SUPF), server=I, proposer={"infer_sup.py": RC.DEP_SHA["infer_sup.py"], "prompt_version": ci["prompt_version"]}, localiser=li["prompt_version"])
    return d, si


def records(pat):
    for f in sorted(glob.glob(pat)):
        for l in open(f):
            try: r = json.loads(l)
            except ValueError: continue
            yield r


valid = lambda r: r.get("success") is not None and not r.get("program_error")


def main():
    ap = argparse.ArgumentParser(); ad = ap.add_argument
    ad("--jobs", required=True); ad("--out", required=True); ad("--table", required=True); ad("--shard", required=True); ad("--policy", choices=["plain", "sup"], required=True); ad("--img", required=True); ad("--audit", type=int, default=0)
    for p in ("xr", "sup", "cand", "loc"): ad("--%s-port" % p, type=int, default=0)
    ad("--expect-tau", default=""); ad("--allow-test-bonus", action="store_true"); a = ap.parse_args(); gpu = G.check_gpu_env(); k, n = map(int, a.shard.split("/")); beat = a.out + ".beat"
    R = check_table(list(csv.DictReader(open(a.jobs))), a.table)[k::n]; I, si = identity(a); ish = canon(I); done = set()
    for r in records(os.path.join(os.path.dirname(a.out), "out_*.jsonl")):
        if valid(r):
            if r["identity_sha256"] != ish: raise Stop(7, "IDENTITY_MISMATCH", r["id"], "use a new run name")
            done.add(r["id"])
    R = [r for r in R if r["id"] not in done]; print("shard", a.shard, "to run", len(R), "identity", ish[:16], flush=True)
    import gymnasium as gym, robocasa  # noqa: F401,E401
    from robocasa.utils.env_utils import convert_action
    import rc_sim as sim
    entry = G.setup_xr(); a.to_state = entry.observation_to_state
    try: ec = entry.EvalClient(model_path=G.XR_MODEL, host="127.0.0.1", port=a.xr_port, robot_type=entry.ROBOT_TYPE, crop_ratio=G.CROP)
    except (OSError, ConnectionError) as e: raise Stop(3, "SERVER_DEAD policy", repr(e)[:300])
    infer = traced(VX.loud(G.make_infer(ec, entry), ec), a, entry); lim = float(os.environ.get("RCV_HANG_S", "3600")); bad = 0
    for r in R:
        uid, cap = r["id"], int(r["horizon"]); t0 = time.time(); genv = None; open(beat, "w").write(uid); faulthandler.dump_traceback_later(lim, exit=True); print("EP_BEGIN", uid, "hang_limit_s", lim, flush=True)
        rec = {"id": uid, "task": r["task"], "category": RC.target_category(r["task"]) or r["category"], "split": r["split"], "build_seed": int(r["build_seed"]), "ep_seed": int(r["ep_seed"]), "horizon": cap, "policy": a.policy, "tau": a.expect_tau or None,
               "identity_sha256": ish, "env_sha256": canon([I["env"], I["jobs_sha256"]]), "identity": I, "audit": a.audit, "success": None, "steps": None, "n_queries": 0, "n_interventions": 0, "interventions": [], "program_error": None, "host": os.uname().nodename, "time": time.strftime("%F %T")}
        try:
            if os.environ.get("RCV_TEST_HANG") == "1": time.sleep(10 ** 6)
            genv = gym.make("robocasa/%s" % r["task"], split=r["split"], seed=int(r["build_seed"])).unwrapped; obs, _ = entry.reset_env(genv, int(r["ep_seed"])); a.trace = []; a.phys = lambda g=genv: int(sim.phys_digest(g)); rec["instruction"] = str(obs["annotation.human.task_description"])
            episode(a, si, sim, genv, sim.Runner(genv, convert_action), infer, obs, uid, cap, rec)
        except Exception as e:  # noqa: BLE001   simulator errors void the episode (never a finished unit); server / action faults are SystemExit and pass through
            import traceback
            rec.update(success=None, program_error=repr(e)[:300], tb=traceback.format_exc()[-1500:]); bad += 1
        finally:
            faulthandler.cancel_dump_traceback_later()
            try: genv.close()
            except Exception: pass  # noqa: BLE001
        rec["wall_s"] = round(time.time() - t0, 1)
        with open(a.out, "a") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print("EP_END", json.dumps({x: rec.get(x) for x in ("id", "success", "steps", "n_queries", "n_interventions", "wall_s", "program_error")}), flush=True)
    print("WORKER_END voided=%d" % bad, flush=True); sys.exit(1 if bad else 0)


if __name__ == "__main__": main()
