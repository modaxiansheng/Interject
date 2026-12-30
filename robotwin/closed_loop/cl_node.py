"""Closed-loop evaluation with the node loop, claims and failure rules of collect/node.py. Started through render_guard/g_node.py (plain arm) and render_guard/gx_node.py cl (supervisor arm).
Several machines may work on one CL_TAG. Arms are paired: the supervisor unit of a (task, config) starts only when its plain unit is done and runs exactly its seeds.
  CL_TAG      name; everything goes to $RT_RUNS/cl_<tag>/ (CL_ROOT = another folder)
  CL_ARMS     none (plain policy only, needs no tau and no Qwen server) | none,sup | sup       plain first, supervisor later under the same tag is fine
  CL_SUP_TAG  name of the supervisor variant (default "sup"); one tag can hold several variants next to the same plain arm
  UNI_TAU     required with sup; inf = never intervene.   CL_ADAPTER = LoRA dir (empty = base model)   VIS_MODE = image (default) | text
  CL_SET      train (default): training tasks, seeds 50000-50015, at most 16 seeds per task-config, never used by generation (50016+) | official: 50 tasks, seeds from 100000
  CL_N        good seeds per task-config (default 100 official, 8 train)      CL_TASKS / CL_CONFIGS = subsets      CL_CHUNK = episodes per simulator process (25)
Identity: ident_none.json / ident_<sup tag>.json hold set, seeds, policy weights sha, code hashes and (sup) tau, mode, scoring, adapter path + sha256, server hashes. A node whose
values differ from the file refuses to start; the runner compares the server's own ping, every existing row and every paired plain row with it, and copies it into each new row. The keys of "code" are paths below robotwin/."""
import hashlib, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "collect"))
import node as N
E = os.environ; SR = N.SR; sys.path[:0] = [SR + "/collect", SR + "/closed_loop"]
import rt_common as RC  # noqa: E402
import gate_vpg as GV  # noqa: E402
from fwd_chunk import FWD  # noqa: E402
PLAIN_CODE = ("closed_loop/cl_vpg_rt.py", "closed_loop/closed_loop_rt.py", "collect/rt_sim.py", "collect/rt_common.py", "collect/policy_server_sup.py", "collect/c_loud.py")
SUP_CODE = PLAIN_CODE + ("closed_loop/gate_vpg.py", "closed_loop/serve_vpg_cl.py", "closed_loop/vis_sup_rtv.py", "closed_loop/fwd_chunk.py", "pairs/build_pairs_vpg_rt.py", "collect/vpg_arm.py", "collect/loc_cam.py", "collect/vpg_server.py")


def fsha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def dir_sha(d):
    """sha256 over (relative name, content sha256) of every file of an adapter directory."""
    fs = sorted(os.path.relpath(os.path.join(r, f), d) for r, _, x in os.walk(d) for f in x)
    if "lora_config.json" not in fs: raise SystemExit("REFUSE: no lora_config.json in CL_ADAPTER=%s" % d)
    return hashlib.sha256("".join("%s %s\n" % (f, fsha(os.path.join(d, f))) for f in fs).encode()).hexdigest()


def seal(d): d["ident_sha"] = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]; return d


def bind(path, d):
    """First node writes the identity, everybody else must have the same one."""
    t = "%s.%s.%d" % (path, N.socket.gethostname(), os.getpid()); json.dump(d, open(t, "w"), indent=1)
    try: os.link(t, path)
    except FileExistsError: pass
    finally: os.unlink(t)
    old = json.load(open(path)); diff = sorted(k for k in set(old) | set(d) if old.get(k) != d.get(k) and k != "ident_sha")
    if diff: raise SystemExit("REFUSE: %s was made with %s, this node has %s. Use another CL_TAG / CL_SUP_TAG." % (path, {k: old.get(k) for k in diff}, {k: d.get(k) for k in diff}))


def policy_sha():
    for l in open(E.get("CL_RES_TSV") or SR + "/setup/resources.tsv"):
        f = l.split("\t")
        if f[0].endswith("lingbot-vla-4b-posttrain-robotwin/model.safetensors"): return f[2]
    raise SystemExit("REFUSE: policy weights not in resources.tsv")


class CL:
    def __init__(self, base):
        self.set = E.get("CL_SET") or "train"; self.arms = [x for x in (E.get("CL_ARMS") or "none").split(",") if x]; self.b = base; self.rss_gb = float(E.get("CL_RSS_GB", "16")); self.chunk = int(E.get("CL_CHUNK", "25"))
        if self.set not in ("train", "official") or not self.arms or any(a not in ("none", "sup") for a in self.arms): raise SystemExit("REFUSE: CL_SET=%s CL_ARMS=%s" % (self.set, self.arms))
        self.n = int(E.get("CL_N") or (100 if self.set == "official" else 8)); self.seed0 = RC.EVAL_SEED0 if self.set == "official" else 50000; self.maxerr = int(E.get("CL_MAX_ERR_ROWS", "2"))
        hold = set(RC.holdout_tasks()); tasks = [t for t in (E.get("CL_TASKS") or ",".join(RC.TASKS if self.set == "official" else [t for t in RC.TASKS if t not in hold])).split(",") if t]
        cfgs = (E.get("CL_CONFIGS") or "clean,rand").split(","); bad = [t for t in tasks if t not in RC.TASKS or (self.set == "train" and t in hold)] + [c for c in cfgs if c not in RC.CONFIGS]
        if bad or (self.set == "train" and self.n > 16): raise SystemExit("REFUSE: unknown or held-out task / config %s, or CL_N=%d > 16 in the train set" % (bad, self.n))
        self.root = E["RT_RUNS"] + "/cl_" + E["CL_TAG"] if not E.get("CL_ROOT") else E["CL_ROOT"]; self.stag = E.get("CL_SUP_TAG") or "sup"
        if self.stag == "none" or not self.stag.replace("_", "").replace("-", "").isalnum(): raise SystemExit("REFUSE: CL_SUP_TAG=%r" % self.stag)
        os.makedirs(self.root, exist_ok=True); code = lambda fs: {f: fsha(SR + "/" + f)[:16] for f in fs}
        none = seal(dict(arm="none", set=self.set, seed0=self.seed0, n=self.n, policy_ckpt=E["RT_POLICY_NAME"], policy_sha256=policy_sha(), code=code(PLAIN_CODE))); self.ident = {"none": none}; self.tau = None
        if "sup" in self.arms:
            if "UNI_TAU" not in E or float(E["UNI_TAU"]) != float(E["UNI_TAU"]): raise SystemExit("REFUSE: the supervisor arm needs UNI_TAU")
            for k in ("VPGCL_PROPOSE_IMG", "VPGCL_SCORE", "SUPRT_SUBH", "SUPRT_PRIM_CHARGE", "SUPRT_PHYS_PER_STEP", "VIS_SIDE", "VPG_GTLOG"):
                if k in E: raise SystemExit("REFUSE: %s is not part of the recorded identity; unset it" % k)
            self.tau = float(E["UNI_TAU"]); self.mode = E.get("VIS_MODE") or "image"; ad = os.path.abspath(E["CL_ADAPTER"]) if E.get("CL_ADAPTER") else None
            if self.mode not in ("image", "text"): raise SystemExit("REFUSE: VIS_MODE=%s" % self.mode)
            c = code(SUP_CODE); srv = {"tau": repr(self.tau), "vis_mode": self.mode, "vis_side": 384, "adapter": ad, "gate": GV.VERSION, "max_q": GV.MAX_Q, "max_i": GV.MAX_I, "fwd_chunk": FWD, "score_mode": "reward" if ad else "logp",
                                       "propose_img": False, "sha": {os.path.basename(f): c[f] for f in ("closed_loop/serve_vpg_cl.py", "closed_loop/gate_vpg.py", "closed_loop/vis_sup_rtv.py", "pairs/build_pairs_vpg_rt.py", "collect/rt_common.py")}}
            self.adapter = ad; self.ident["sup"] = seal(dict(none, arm="sup", sup_tag=self.stag, plain_ident=none["ident_sha"], tau=repr(self.tau), mode=self.mode, adapter=ad, adapter_sha256=dir_sha(ad) if ad else None, base_model="Qwen3.5-4B", code=c, scorer_code=self.scorer(), server=srv))
        for a, d in self.ident.items(): bind(self.ipath(a), d)
        keys = [(t, c) for c in cfgs for t in tasks]; self.units = [(a, t, c) for a in ("sup", "none") if a in self.arms for t, c in keys]      # a supervisor unit goes first as soon as its plain unit is done
        for u in self.units: self.check(u)

    @staticmethod
    def scorer():
        """The training-side modules that serve_vpg_cl.py imports from libero_pro/sup (they can change under a running project)."""
        d = E.get("CL_SCORER_DIR") or E["INTERJECT_ROOT"] + "/libero_pro/sup"; return {f: fsha(d + "/" + f)[:16] for f in sorted(os.listdir(d)) if f in ("train_sup.py", "sup_tok.py", "sup_common.py", "infer_sup.py")}

    def label(self, a): return "none" if a == "none" else self.stag
    def ipath(self, a): return "%s/ident_%s.json" % (self.root, self.label(a))
    def name(self, u): return "%s.%s.%s" % (self.label(u[0]), u[2], u[1])
    def out(self, u): return "%s/results/%s/%s/%s.jsonl" % (self.root, u[2], self.label(u[0]), u[1])
    def done(self, u): return os.path.exists("%s/done/%s.json" % (self.root, self.name(u)))
    def ready(self, u): return u[0] == "none" or self.done(("none",) + u[1:])

    def check(self, u):
        """Rows of the unit; a row made under another identity is refused."""
        if not os.path.exists(self.out(u)): return []
        rows = []
        for l in open(self.out(u), encoding="utf-8"):
            if not l.endswith("\n") or not l.strip(): continue
            try: rows.append(json.loads(l))
            except ValueError: continue
        want = self.ident[u[0]]["ident_sha"] if u[0] in self.ident else None
        if want and any(r.get("ident_sha") != want for r in rows): raise SystemExit("REFUSE: %s has rows with another identity (%s) than this run (%s)" % (self.out(u), sorted({str(r.get("ident_sha")) for r in rows}), want))
        return rows

    def blocked(self, cl):
        """Supervisor units that wait for a plain unit which another node is still running."""
        w = [u for u in self.units if u[0] == "sup" and not self.done(u) and not self.ready(u)]
        return any(os.path.isdir("%s/claim/%s" % (self.root, self.name(("none",) + u[1:]))) and cl.fresh(self.name(("none",) + u[1:])) for u in w)

    def start(self, u, s, g, log):
        a, t, c = u; o = self.out(u); os.makedirs(os.path.dirname(o), exist_ok=True)
        cmd = [E["PY_ROBOTWIN"], "-u", SR + "/closed_loop/cl_vpg_rt.py", "run", "--task", t, "--config", c, "--arm", a, "--out", o, "--n", str(self.n), "--policy-port", str(self.b + g), "--identity", self.ipath(a),
               "--label", self.label(a), "--expert-cache", "%s/cache/%s.%s.jsonl" % (self.root, t, c), "--max-episodes", str(self.chunk), "--seed0", str(self.seed0), "--img-dir", "%s/img/%s/%s.%s" % (self.root if E.get("CL_KEEP_IMGS") == "1" else N.L, self.label(a), t, c)] + (["--smoke"] if self.set == "train" else [])
        if a == "sup": cmd += ["--sup-port", str(self.b + 20 + s % len(self.sc)), "--loc-port", str(self.b + 30 + s % len(self.lc)), "--pair-with", self.out(("none", t, c)), "--strict"]
        N.close_line("%s/cache/%s.%s.jsonl" % (self.root, t, c)); return N.spawn(cmd, log, N.sim_env(g, **({"VPGCL_ALLOW_EVAL": "1"} if self.set == "official" else {})), E["ROBOTWIN_ROOT"])

    def finish(self, u, rc, txt, last):
        rows = self.check(u); er = sum(bool(r.get("rollout_error")) for r in rows); info = dict(rows=len(rows), success=sum(r["success"] for r in rows), rollout_errors=er, ident_sha=self.ident[u[0]]["ident_sha"])
        if rc or "WORKER_END" not in txt[-3000:]: return "fail", dict(info, rc=rc, log=txt[-400:])
        want = self.n if u[0] == "none" else len(self.check(("none",) + u[1:]))
        if len(rows) < want and not (self.set == "train" and u[0] == "none" and "SMOKE_SEED_RANGE_END" in txt[-3000:]): return "more", info
        if er > self.maxerr: return "fail", dict(info, why="more than %d episodes ended by a simulator exception" % self.maxerr)
        return "done", info


def main():
    b = N.free_base(40); w = CL(b); ld = N.L + "/logs"; os.makedirs(ld, exist_ok=True); ng = int(E["C_NGPU"]); sims = [int(x) for x in E["VC_SIMS"].split(",")]; assert len(sims) == ng, (sims, ng)
    w.sc = [int(x) for x in E["VC_CAND_CARDS"].split(",")]; w.lc = [int(x) for x in E["VC_LOC_CARDS"].split(",")]; srv = [N.policy_server(g, b + g, ld) for g in range(ng)]
    if "sup" in w.arms:
        nl = "%s/nodes/%s" % (w.root, N.JN); os.makedirs(nl, exist_ok=True); x = dict(UNI_TAU=repr(w.tau), VIS_MODE=w.mode, VIS_P=E["INTERJECT_ROOT"] + "/libero_pro", UNI_LOG=nl + "/gate_log.jsonl")
        srv += [N.qwen_server("sup", g, b + 20 + i, ld, ["--adapter", w.adapter] if w.adapter else [], x) for i, g in enumerate(w.sc)] + [N.qwen_server("loc", g, b + 30 + i, ld) for i, g in enumerate(w.lc)]
    slots = [g for k in range(max(sims)) for g in range(ng) if k < sims[g]]
    N.wait_ready(srv); N.say("CL_NODE", N.JN, "set", w.set, "arms", w.arms, "units", len(w.units), "n", w.n, "slots", len(slots), "ident", {a: d["ident_sha"] for a, d in w.ident.items()}, "tau", w.tau)
    rc = N.drive(w, srv, slots); left = [w.name(u) for u in w.units if not w.done(u)]; N.say("CL_NODE_END rc", rc, "units not done", len(left), left[:10]); return rc


if __name__ == "__main__": sys.exit(main())
