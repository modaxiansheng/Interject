"""Runs the closed-loop runner closed_loop/cl_vpg_rt.py (imported, no file changed) with a rule in the place of the supervisor's score request.
Usage: python rule_rt.py <rule spec> run <arguments of cl_vpg_rt.py, --arm sup>
Everything except the decision is the runner's own code: episode loop, seeds, budget, checkpoint times, stall detector, menu, executor, pairing checks, row format.
Patched in-process, before the runner installs its loud wrappers:
  rt_common.ask_server   ping  -> the rule's identity (compared by the runner with the identity file); score -> rules.decide; propose_cam -> the real proposer (random_action only)
  rt_common.ck_trigger   same result, remembers (step, stalled, trigger) of the query; rt_common.cl_noise_key: same result, remembers the episode (called once per episode)
stall_retry / fixed_retry run with --arms cont,retry: the runner then never asks for candidates; any language-model request raises."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); SR = os.environ["RULE_SR"]; sys.path[:0] = [SR + "/closed_loop", SR + "/collect", HERE]
import rules as R  # noqa: E402
import cl_vpg_rt as M  # noqa: E402
import vpg_arm as VA  # noqa: E402
RC = M.RC; GV = M.GV


def install(spec, ident):
    tag, par = R.parse(spec); lm = par["rule"] in R.LM; ep = {}; ck = {}; real_ask, real_trig, real_key = RC.ask_server, RC.ck_trigger, RC.cl_noise_key
    if ident["rule"] != par or ident["rule_tag"] != tag: raise SystemExit("REFUSE: identity file is for %r, this worker runs %r" % (ident["rule"], par))

    def key(task, cfg, seed): ep.clear(); ck.clear(); ep.update(task=task, config=cfg, seed=int(seed), q=-1); return real_key(task, cfg, seed)

    def trig(step, stalled, cap, *a, **k):
        t = real_trig(step, stalled, cap, *a, **k)
        if t:
            ep["q"] += 1; ck.clear(); ck.update(ep, step=int(step), trigger=t, stalled=bool(stalled))
            if par["rule"] == "fixed_retry" and (ep["q"] != 0 or step != RC.CK_GRID or t != "grid"): raise RuntimeError("fixed_retry: first query of the episode is not the first grid checkpoint: %r" % ck)
        return t

    def ask(port, q, timeout=600.0):
        m = q.get("mode")
        if m == "ping":
            if lm:
                r = real_ask(port, q, timeout=timeout)
                for k, v in ident["proposer_server"].items():
                    if r.get(k) != v: raise SystemExit("REFUSE: proposer server %s=%r, this run needs %r" % (k, r.get(k), v))
            return dict(ident["server"], ok=True)
        if m == "propose_cam" and lm: return real_ask(port, q, timeout=timeout)
        if m != "score": raise RuntimeError("rule arm %s must not send a %r request" % (tag, m))
        if not ck or q["obs"]["progress"]["step"] != ck["step"]: raise RuntimeError("score request does not belong to the last checkpoint: %r" % ck)
        t0 = time.time(); menu = [json.loads(x) for x in RC.menu_lines(GV.strip_cands(q["cands"], q.get("pregrasp_source")), M.ALLOWED)]
        act, info = R.decide(par, ck, menu)
        return {"action": act, "raw_action": act, "scores": dict(info, rule=tag, query=ck["q"]), "margin": None, "tau": None, "gate": GV.VERSION, "score_mode": ident["server"]["score_mode"], "vis_mode": None, "n_images": 0, "latency_s": round(time.time() - t0, 4)}
    RC.ask_server = ask; RC.ck_trigger = trig; RC.cl_noise_key = key
    if not lm:
        def no_lm(*a, **k): raise RuntimeError("rule arm %s must not use the localisation server" % tag)
        VA.ask = no_lm
    return tag, par


if __name__ == "__main__":
    spec = sys.argv.pop(1); ident = json.load(open(sys.argv[sys.argv.index("--identity") + 1]))
    print("RULE_ARM", *install(spec, ident), "runner", M.__file__, flush=True); M.main()
