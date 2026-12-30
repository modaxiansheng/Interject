"""Rule arms of the RoboCasa365 closed loop. run_rcv.py is imported unchanged; its episode loop, executor, budgets, same-state control and loud stops are used as they are.
Only the decision is replaced:
  stall_retry    queries at exactly the supervisor arm's query points (closed_loop_rc.query_trigger, at most 3 queries); trigger "grid" -> continue (uses up a query, as in the supervisor arm); first trigger "stall" -> retry.
                 A grid step on which the arm also stands still has trigger "grid" (as in data generation) -> continue; it is logged as still=true.
  fixed_retry    retry at step ck_grid(horizon) = max(96, floor(horizon/4) aligned to 16), the first grid checkpoint of the supervisor arm; no other query.
  random_action  at every supervisor query point: with probability p one uniformly drawn non-continue line of the menu the supervisor would get, else continue. Draw = sha256(seed | episode id | query number).
                 The menu is taken from the request run_rcv.query() builds for the supervisor (proposer + localiser servers); the supervisor model itself is not started.
stall_retry and fixed_retry use no server except the policy; any other server call is a LOUD_STOP.
Frame health (log only, read-only, never used by a decision): at every policy call the newest frame of each policy camera is measured, see health(); record field frame_health."""
import argparse, hashlib, json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import run_rcv as W  # noqa: E402
RULES = ("stall_retry", "fixed_retry", "random_action"); VERSION = "rule_cl_v1"; NOASK = {"pass": False, "phrase": None, "why": "not_asked", "point_world": None}
query0, episode0, identity0, ask0, control0 = W.query, W.episode, W.identity, W.ask, W.control; trigger0 = W.CL.query_trigger; CUR = {}; NOISY = 10.0


def health(ps):
    """read-only. newest frame of each policy camera (= the current frame of the history the policy is given at this call): grey = mean of the 3 channels, m = mean absolute difference of neighbouring pixels (average of the vertical and the horizontal direction)."""
    import numpy as np
    for k, q in ps.img.items():
        g = np.asarray(q[-1], dtype=np.float32).mean(-1); m = float((np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean()) / 2)
        c = CUR["fh"].setdefault(k.split("robot0_")[-1], {"n": 0, "n_noisy": 0, "max": 0.0, "sum": 0.0}); c["n"] += 1; c["n_noisy"] += int(m > NOISY); c["max"] = round(max(c["max"], m), 3); c["sum"] = round(c["sum"] + m, 3)


def control(sim, genv, f, runner, cap, infer, uid, instr, rec):
    CUR["fh"] = CUR["fh_control"]; return control0(sim, genv, f, runner, cap, infer, uid, instr, rec)      # frames of the same-state control are counted separately


def h64(*x): return int(hashlib.sha256("|".join(map(str, x)).encode()).hexdigest()[:16], 16)


def draw(seed, uid, q, p, menu):
    """pure function. menu = prompt lines in prompt order. returns (line, u, alternatives)."""
    alt = [x for x in menu if json.loads(x)["action"] != "continue"]; cont = [x for x in menu if json.loads(x)["action"] == "continue"]
    if not alt or len(cont) != 1: raise W.Stop(4, "bad menu", menu)
    u = h64(VERSION, "gate", seed, uid, q) / 2.0 ** 64; return (alt[h64(VERSION, "pick", seed, uid, q) % len(alt)] if u < p else cont[0]), u, alt


def still(steps, tr):
    import rc_sim as S
    return bool(steps >= S.STALL_WIN and tr.move_cm(tr.eef, S.STALL_WIN) < S.STALL_CM and tr.move_cm(tr.base, S.STALL_WIN) < S.STALL_CM)


def fixed_trigger(steps, shift, cap, stall, sub_until, n_int, n_q, max_i, max_q=0):
    return "fixed" if steps == W.RC.ck_grid(cap) and n_int == 0 else None


def install(rule, p=None, seed=None):
    if rule not in RULES: raise SystemExit("REFUSE: rule %r" % rule)
    par = {"rule": rule, "version": VERSION, "p": p, "rand_seed": seed, "fixed_step_rule": "ck_grid(horizon)" if rule == "fixed_retry" else None, "max_q": W.UG.MAX_Q, "max_i": W.UG.MAX_I}
    if rule == "random_action" and (p is None or seed is None or not 0 <= p <= 1): raise SystemExit("REFUSE: random_action needs 0 <= p <= 1 and a seed")
    if rule != "random_action" and (p is not None or seed is not None): raise SystemExit("REFUSE: p / seed only belong to random_action")
    W.CL.query_trigger = fixed_trigger if rule == "fixed_retry" else trigger0

    def ask(name, port, q, timeout=300):
        if rule != "random_action": raise W.Stop(4, "rule arm tried to call server", name)
        if name != "supervisor": return ask0(name, port, q, timeout)
        if set(q) != {"mode", "instruction", "obs", "cands", "imgs"} or q["mode"] != "score": raise W.Stop(4, "unexpected supervisor request", sorted(q))
        W.SV.check_obs(q["obs"]); m = W.SV.messages(q["instruction"], q["obs"], q["cands"]); menu = W.SV.validate(m); x, u, alt = draw(seed, CUR["uid"], CUR["q"], p, menu)
        CUR["draw"] = {"u": u, "p": p, "seed": seed, "query": CUR["q"], "menu": menu, "n_alt": len(alt)}
        return {"action": json.loads(x), "scores": None, "margin": None, "server_id": "none (rule)", "n_images": 0, "prompt_user": m[1]["content"], "prompt_sha": hashlib.sha256((m[0]["content"] + "\n" + m[1]["content"]).encode()).hexdigest()[:16]}

    def check_decision(rep, instr, obs, cands, si):
        if W.SC.action_text(rep["action"]) not in W.SV.validate(W.SV.messages(instr, obs, cands)): raise W.Stop(4, "UNLISTED_ACTION", rep["action"])
        return rep["action"]

    def query(a, si, sim, genv, uid, steps, cap, instr0, ps, tr, trig):
        CUR["q"] = CUR.get("q", -1) + 1; st = still(steps, tr)
        if rule == "random_action":
            v, act, iv = query0(a, si, sim, genv, uid, steps, cap, instr0, ps, tr, trig); iv.update(draw=CUR.pop("draw"), still=st); return v, act, iv
        if trig not in (("fixed",) if rule == "fixed_retry" else ("grid", "stall")): raise W.Stop(4, "unknown trigger", trig)
        if trig == "stall" and not st: raise W.Stop(4, "stall trigger without a standstill")
        act = {"action": "retry" if trig in ("stall", "fixed") else "continue"}; v = dict(NOASK)
        return v, act, {"step": steps, "trigger": trig, "decision": act, "margin": None, "scores": None, "server_id": "none (rule)", "obs": W.SV.clean_obs(tr.observe(steps, cap)), "cands": None, "vpg": v, "still": st}

    def episode(a, si, sim, genv, runner, infer, obs, uid, cap, rec):
        CUR.clear(); CUR["uid"] = uid; CUR["fh"] = fm = {}; CUR["fh_control"] = fc = {}; infer0 = infer; infer = lambda ps, instr, seed: (health(ps), infer0(ps, instr, seed))[1]; rec.update(arm=rule, rule=par, fixed_step=W.RC.ck_grid(cap) if rule == "fixed_retry" else None); keep = a.policy; a.policy = "sup"      # "sup" = take the query branch of the unchanged loop
        try: episode0(a, si, sim, genv, runner, infer, obs, uid, cap, rec)
        finally: a.policy = keep
        ex = [i for i in rec["interventions"] if i["executed"] != "continue"]; rec["intervention_step"] = ex[0]["step"] if ex else None; rec["intervention_action"] = ex[0]["decision"] if ex else None
        dr = [x for i in rec["interventions"] for x in i["vpg"].get("depth_retries", [])] if rule == "random_action" else None      # depth is only rendered by the localiser (random_action); vexec_rc.decide logs every render with values outside [0, 1]
        rec["frame_health"] = {"measure": "grey mean abs neighbour difference of the newest frame at each policy call", "noisy_above": NOISY, "main": fm, "control": fc,
                               "depth": None if dr is None else {"n_queries_with_depth": len(rec["interventions"]), "n_bad_renders": len(dr), "n_values_outside_0_1": sum(x["n_out"] + x["n_nonfinite"] for x in dr), "n_queries_bad_depth": sum(i["vpg"].get("why") == "bad_depth" for i in rec["interventions"])}}
        if len(ex) > 1 or rec["n_queries"] > W.UG.MAX_Q or (rule == "stall_retry" and [i["trigger"] for i in rec["interventions"] if i["executed"] == "retry"] not in ([], ["stall"])): raise W.Stop(4, "rule arm broke its own budget / rule")

    def identity(a):
        if a.policy != "sup" or a.expect_tau or a.sup_port: raise SystemExit("REFUSE: a rule arm has no tau and no supervisor server")
        a.policy = "plain"; d, _ = identity0(a); a.policy = "rule_" + rule; sha = lambda f: W.fsha(os.path.join(H, f))
        d.update(policy=a.policy, rule=par, rule_code={f: sha(f) for f in ("run_rule.py", "queue_rule.py")})
        if rule == "random_action":      # same requirements as run_rcv.identity for the two servers that make the menu
            ci = ask0("proposer", a.cand_port, {"mode": "ping"}); li = ask0("localiser", a.loc_port, {"mode": "ping"})
            if ci.get("adapter") is not None or ci.get("weights_kind") != "base" or ci.get("prompt_version") != "rc_prompt_v1": raise SystemExit("REFUSE: the proposer must be the base model: %s" % ci)
            d.update(sup_code={f: W.fsha(os.path.join(W.RCD, f)) for f in W.SUPF}, proposer={"infer_sup.py": W.RC.DEP_SHA["infer_sup.py"], "prompt_version": ci["prompt_version"]}, localiser=li["prompt_version"])
        elif a.cand_port or a.loc_port: raise SystemExit("REFUSE: this rule must not be given language model servers")
        return d, None
    W.ask, W.check_decision, W.query, W.episode, W.identity, W.control = ask, check_decision, query, episode, identity, control


if __name__ == "__main__":
    ap = argparse.ArgumentParser(allow_abbrev=False); ap.add_argument("--rule", required=True); ap.add_argument("--rule-p", type=float); ap.add_argument("--rule-seed", type=int); a, rest = ap.parse_known_args()
    install(a.rule, a.rule_p, a.rule_seed); sys.argv = [sys.argv[0]] + rest + ["--policy", "sup"]; W.main()
