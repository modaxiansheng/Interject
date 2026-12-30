"""Rule arms next to the plain rows of a finished / running closed-loop tag. Uses the node loop, claims, failure rules and unit checks of collect/node.py and closed_loop/cl_node.py (imported).
  RULE_ARMS        comma list of rule specs (rules.py), e.g. stall_retry,fixed_retry   or   random_action:0.3:0
  RULE_PLAIN_ROOT  directory with ident_none.json, results/<config>/none, cache, done, claim. READ ONLY. Default for CL_SET=official: $RT_RUNS/plain
  CL_TAG           output goes to $RT_RUNS/rule_<tag>/ unless RULE_ROOT is set (gx_node.py sets it) (results/<config>/<rule tag>/<task>.jsonl, ident_<rule tag>.json, done, claim, nodes)
  CL_SET CL_N CL_TASKS CL_CONFIGS CL_CHUNK CL_KEEP_IMGS as in cl_node.py (CL_SET defaults to train there: official must be written out)
Compared before anything runs: this node's own plain identity (set, first seed, n, policy name + sha256, hashes of the 6 plain code files) must equal ident_none.json of the plain root in
every field, and every plain row used must carry that ident_sha. The runner then checks again per unit: plain ident_sha of every row, seed order, same instruction text per episode.
A rule unit (task, config) starts only when its plain unit is marked done, and runs exactly its seeds. The expert cache is copied, never written in the plain root."""
import json, os, shutil, sys, types
HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE); sys.path[:0] = [BASE + "/collect", BASE + "/closed_loop", HERE]
import node as N  # noqa: E402
import cl_node as CN  # noqa: E402
import rules as R  # noqa: E402
E = os.environ; SR = N.SR; GV = CN.GV
RULE_CODE = ("rules.py", "rule_rt.py", "r_node.py")
NOT_RECORDED = ("VPGCL_PROPOSE_IMG", "VPGCL_SCORE", "SUPRT_SUBH", "SUPRT_PRIM_CHARGE", "SUPRT_PHYS_PER_STEP", "VIS_SIDE", "VPG_GTLOG", "VIS_MODE", "UNI_TAU", "CL_ADAPTER")


class Rule(CN.CL):
    def __init__(self, base):
        for k in NOT_RECORDED:
            if k in E: raise SystemExit("REFUSE: %s has no meaning for a rule arm / is not part of the recorded identity; unset it" % k)
        self.plain = E.get("RULE_PLAIN_ROOT") or (E["RT_RUNS"] + "/plain" if E.get("CL_SET") == "official" else "")
        if not self.plain or not os.path.exists(self.plain + "/ident_none.json"): raise SystemExit("REFUSE: no plain identity in RULE_PLAIN_ROOT=%r" % self.plain)
        root = "%s/rule_%s" % (E["RT_RUNS"], E["CL_TAG"]) if not E.get("RULE_ROOT") else E["RULE_ROOT"]
        if os.path.realpath(root) == os.path.realpath(self.plain): raise SystemExit("REFUSE: output root is the plain root")
        specs = [s for s in E["RULE_ARMS"].split(",") if s]; self.spec = {}; par = {}
        for s in specs: t, p = R.parse(s); self.spec[t] = s; par[t] = p
        if not specs or len(self.spec) != len(specs): raise SystemExit("REFUSE: RULE_ARMS=%r" % E["RULE_ARMS"])
        self.lm = any(p["rule"] in R.LM for p in par.values())
        E["CL_ROOT"] = root; E["CL_ARMS"] = "none"; super().__init__(base)      # task / config / seed checks, this node's plain identity, identity check of every plain row
        none = self.ident["none"]; ref = json.load(open(self.plain + "/ident_none.json")); diff = sorted(k for k in set(ref) | set(none) if ref.get(k) != none.get(k))
        if diff: raise SystemExit("REFUSE: plain rows were made with %s, this node has %s" % ({k: ref.get(k) for k in diff}, {k: none.get(k) for k in diff}))
        code = {f: CN.fsha(SR + "/" + f)[:16] for f in CN.SUP_CODE}; code.update({"controls/" + f: CN.fsha(HERE + "/" + f)[:16] for f in RULE_CODE})
        sha = {os.path.basename(f): code[f] for f in ("closed_loop/serve_vpg_cl.py", "closed_loop/gate_vpg.py", "closed_loop/vis_sup_rtv.py", "pairs/build_pairs_vpg_rt.py", "collect/rt_common.py")}
        for t, p in par.items():
            lm = p["rule"] in R.LM; srv = {"gate": GV.VERSION, "max_q": GV.MAX_Q, "max_i": GV.MAX_I, "fwd_chunk": CN.FWD, "score_mode": "rule:" + t, "adapter": None, "sha": {f: code["controls/" + f] for f in RULE_CODE}}
            d = dict(none, arm="sup", sup_tag=t, rule_tag=t, rule=p, plain_ident=none["ident_sha"], code=code, server=srv, menu="same as the supervisor arm" if lm else "continue, retry (no language model)", base_model="Qwen3.5-4B" if lm else None,
                     proposer_server={"gate": GV.VERSION, "adapter": None, "vis_mode": "image", "propose_img": False, "fwd_chunk": CN.FWD, "sha": sha} if lm else None)
            if lm: d["scorer_code"] = self.scorer()
            d.pop("ident_sha"); self.ident[t] = CN.seal(d); CN.bind(self.ipath(t), self.ident[t])
        self.arms = list(par); self.units = [(t, u[1], u[2]) for t in par for u in self.units]
        for u in self.units: self.check(u)

    def label(self, a): return a
    def where(self, u): return self.plain if u[0] == "none" else self.root
    def out(self, u): return "%s/results/%s/%s/%s.jsonl" % (self.where(u), u[2], u[0], u[1])
    def done(self, u): return os.path.exists("%s/done/%s.json" % (self.where(u), self.name(u)))
    def ready(self, u): return self.done(("none",) + u[1:])

    def blocked(self, cl):
        """Rule units whose plain unit is being run by another node right now (its claim is only read)."""
        p = types.SimpleNamespace(r=self.plain, ttl=cl.ttl); w = {("none",) + u[1:] for u in self.units if not self.done(u) and not self.ready(u)}
        return any(os.path.isdir("%s/claim/%s" % (self.plain, self.name(v))) and N.Claims.fresh(p, self.name(v)) for v in w)

    def start(self, u, s, g, log):
        a, t, c = u; o = self.out(u); os.makedirs(os.path.dirname(o), exist_ok=True); lm = self.ident[a]["proposer_server"] is not None
        cache = "%s/cache/%s/%s.%s.jsonl" % (self.root, a, t, c); os.makedirs(os.path.dirname(cache), exist_ok=True); shutil.copyfile("%s/cache/%s.%s.jsonl" % (self.plain, t, c), cache)
        cmd = [E["PY_ROBOTWIN"], "-u", HERE + "/rule_rt.py", self.spec[a], "run", "--task", t, "--config", c, "--arm", "sup", "--out", o, "--n", str(self.n), "--policy-port", str(self.b + g), "--identity", self.ipath(a),
               "--label", a, "--expert-cache", cache, "--max-episodes", str(self.chunk), "--seed0", str(self.seed0), "--img-dir", "%s/img/%s/%s.%s" % (self.root if E.get("CL_KEEP_IMGS") == "1" else N.L, a, t, c),
               "--pair-with", self.out(("none", t, c)), "--strict"] + (["--smoke"] if self.set == "train" else [])
        cmd += ["--sup-port", str(self.b + 20 + s % len(self.sc)), "--loc-port", str(self.b + 30 + s % len(self.lc))] if lm else ["--sup-port", "1", "--arms", "cont,retry"]      # port 1: never contacted
        return N.spawn(cmd, log, N.sim_env(g, RULE_SR=SR, **({"VPGCL_ALLOW_EVAL": "1"} if self.set == "official" else {})), E["ROBOTWIN_ROOT"])


def main():
    b = N.free_base(40); w = Rule(b); ld = N.L + "/logs"; os.makedirs(ld, exist_ok=True); ng = int(E["C_NGPU"]); cards = lambda k: [int(x) for x in E[k].split(",")]
    w.sc, w.lc = (cards("VC_CAND_CARDS"), cards("VC_LOC_CARDS")) if w.lm else ([], []); shared = set(w.sc + w.lc)
    sims = cards("VC_SIMS") if E.get("VC_SIMS") else [3 if g in shared else 4 for g in range(ng)]
    if len(sims) != ng or any(sims[g] > 3 for g in shared): raise SystemExit("REFUSE: VC_SIMS=%s with %d cards; at most 3 simulators on a card with a language-model server" % (sims, ng))
    srv = [N.policy_server(g, b + g, ld) for g in range(ng)] + [N.qwen_server("prop", g, b + 20 + i, ld) for i, g in enumerate(w.sc)] + [N.qwen_server("loc", g, b + 30 + i, ld) for i, g in enumerate(w.lc)]
    slots = [g for k in range(max(sims)) for g in range(ng) if k < sims[g]]; N.wait_ready(srv)
    N.say("RULE_NODE", N.JN, "set", w.set, "arms", w.spec, "units", len(w.units), "n", w.n, "slots", len(slots), "plain", w.plain, "ident", {a: d["ident_sha"] for a, d in w.ident.items()}, "servers", [p.name for p in srv])
    rc = N.drive(w, srv, slots); left = [w.name(u) for u in w.units if not w.done(u)]; N.say("RULE_NODE_END rc", rc, "units not done", len(left), left[:10]); return rc


if __name__ == "__main__": sys.exit(main())
