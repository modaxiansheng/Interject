"""Scheduler for RoboTwin branch generation on one machine with one or more GPUs (stdlib only; started through render_guard/gx_node.py by collect/run_collect.sh).
drive() is shared with the closed-loop evaluation (cl_node.py). Servers: one policy server per card, VC_CAND_CARDS / VC_LOC_CARDS = cards that carry a Qwen
candidate / localisation server. Simulators: VC_SIMS="4,4,..." per card.
Claims: <data>/claim/<unit>/{owner,hb}; hb holds epoch seconds, refreshed every 30 s; older than VC_TTL_S (900) or "0" (released) = free. done/<unit>.json = finished.
What stops or retries (nothing is silent; every stop below returns non-zero):
  5  a server process died, or a worker reported a dead / hanging / erroring server (exit 42)              -> node stops at once
  6  SIGTERM
  7  a unit failed VC_TRIES (3) times: crash, hang (no change of log and output for VC_HANG_S = 7200 s -> killed), 3 consecutive error rows (-> killed),
     or it still has more than VC_MAX_ERR_ROWS (1) error rows                                              -> unit NOT marked done, node goes on with the others
  8  VC_CARD_ERRS (5) consecutive error rows / failed workers on one card without a good row in between    -> node stops
Resume: start again; error rows are redone, good rows are kept. Several machines that share the output folder may run at the same time.
Environment: see robotwin/env.sh. SR = the folder robotwin/ of the repository."""
import csv, json, os, shutil, signal, socket, subprocess, sys, time

E = os.environ; HERE = os.path.dirname(os.path.abspath(__file__)); SR = os.path.dirname(HERE); L = E["RT_WORK"]
JN = E.get("RT_NODE_NAME", "") + "." + socket.gethostname(); QPY = E["PY_SUP"]; PROCS = []
GEN_ARGS = "--arms cont,retry,rephrase,subgoal,vpregrasp --fail-quota 4 --succ-quota 2 --succ-fallback 1 --maxck 3 --k-main 4 --k-other 2 --verify-cont 1"


def say(*a): print(time.strftime("%F %T"), *a, flush=True)
def is_open(p):
    try: socket.create_connection(("127.0.0.1", p), timeout=5).close(); return True
    except OSError: return False


def free_base(n):
    for b in range(18600 + (os.getpid() % 40) * 100, 32000, 100):
        if not any(is_open(b + i) for i in range(n)): return b
    raise SystemExit("no free ports")


def spawn(cmd, log, env, cwd):
    f = open(log, "ab"); p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, cwd=cwd, start_new_session=True); f.close(); p.log = log; PROCS.append(p); return p


def stop(p, t=10):
    try: os.killpg(p.pid, signal.SIGTERM)
    except OSError: pass
    try: p.wait(t)
    except subprocess.TimeoutExpired: pass
    try: os.killpg(p.pid, signal.SIGKILL)
    except OSError: pass


def policy_server(g, port, logd):
    x = E["XPOLICYLAB_ROOT"]; ov = dict(port=port, host="127.0.0.1", bench_name="RoboTwin", task_name="shared", ckpt_name=E["RT_POLICY_NAME"], env_cfg_type="aloha_agilex", env_cfg="aloha_agilex", seed=0,
                            policy_name="LingBot_VLA_rep", action_type="joint", checkpoint_path=E["RT_CKPT_DIR"] + "/lingbot_rep_view")
    env = dict(E, CUDA_VISIBLE_DEVICES=str(g), QWEN25_PATH=E["RT_CKPT_DIR"] + "/Qwen2.5-VL-3B-Instruct", PYTHONPATH="%s:%s:%s" % (E["XPL_IMPORT_SHIM"], x, SR + "/collect"), RT_XPL=x)
    p = spawn([E["PY_LINGBOT"], SR + "/collect/policy_server_sup.py", "--config_path", x + "/policy/LingBot_VLA_rep/deploy.yml", "--overrides"] + ["%s=%s" % kv for kv in ov.items()],
              "%s/policy_%d.log" % (logd, g), env, x); p.name = "policy%d" % g; p.port = port; return p


def qwen_server(kind, g, port, logd, extra=(), env_extra=None):
    env = {k: v for k, v in E.items() if k != "LD_LIBRARY_PATH"}
    env.update(CUDA_VISIBLE_DEVICES=str(g), PYTHONPATH=E.get("QWEN_PYTHONPATH", ""), LD_LIBRARY_PATH=E.get("QWEN_LD_LIBRARY_PATH", ""),
               OMP_NUM_THREADS="4", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", **(env_extra or {}))
    if kind in ("prop", "sup"): env.setdefault("VIS_MODE", "image"); env.setdefault("VIS_P", E["INTERJECT_ROOT"] + "/libero_pro")
    if kind == "prop": env["UNI_TAU"] = "inf"; env.pop("VPGCL_PROPOSE_IMG", None); env.pop("UNI_LOG", None)      # used for mode propose_cam only (base model, no adapter)
    # "cand" (VC_PROPOSER=objnames) was the older proposer that saw object names; its server is not part of this repository
    f = {"cand": SR + "/collect/c_infer_entry.py", "prop": SR + "/closed_loop/serve_vpg_cl.py", "loc": SR + "/collect/vpg_server.py", "sup": SR + "/closed_loop/serve_vpg_cl.py"}[kind]
    p = spawn([QPY, "-u", f, "--model", E["SUP_MODEL"], "--port", str(port)] + list(extra), "%s/%s_%d.log" % (logd, kind, port), env, SR); p.name = "%s%d" % (kind, g); p.port = port; return p


def proposer(): return E.get("VC_PROPOSER") or "clean"
def cand_server(g, port, logd): return qwen_server("prop" if proposer() == "clean" else "cand", g, port, logd)


def wait_ready(srv, limit=1200):
    t = time.time()
    for p in srv:
        while not is_open(p.port):
            if p.poll() is not None or time.time() - t > limit:
                say("SERVER_FAILED", p.name, open(p.log, errors="replace").read()[-1500:]); shutdown(srv); sys.exit(5)
            time.sleep(3)
    say("SERVERS_READY", [p.name for p in srv], "in %d s" % (time.time() - t), gpu())


def gpu(): return subprocess.run("nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ' | tr '\\n' ';'", shell=True, capture_output=True, text=True).stdout


def shutdown(ps):
    for p in ps:
        if p.poll() is None:
            try: os.killpg(p.pid, signal.SIGTERM)
            except OSError: pass
    for p in ps: stop(p, 5)


def sim_env(g, **kw):
    return dict(E, CUDA_VISIBLE_DEVICES=str(g), RT_ROOT=E["ROBOTWIN_ROOT"], PYTHONPATH=SR + "/collect", OMP_NUM_THREADS="2", TZ=E.get("TZ") or "UTC", PYTHONWARNINGS="ignore::UserWarning", PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", **kw)


def gen(unit, nunit, jobs, out, g, pport, cport, lport, log, args, **kw):
    a = [E["PY_ROBOTWIN"], "-u", SR + "/collect/gen_branches_vpg_c.py", "run", jobs, out, "--policy-port", str(pport)] + (["--loc-port", str(lport)] if lport else [])
    return spawn(a + (["--cand-source", "llm", "--cand-port", str(cport), "--proposer", proposer()] if cport else ["--cand-source", "rule", "--proposer", proposer()]) + args.split(), log, sim_env(g, SUPRT_SHARD="%d/%d" % (unit, nunit), **kw), E["ROBOTWIN_ROOT"])


# ---------------------------------------------------------------- claims
def rd(f):
    try: return open(f).read().strip()
    except OSError: return ""


def wr(f, s):
    t = "%s.%s.%d" % (f, socket.gethostname(), os.getpid()); open(t, "w").write(s); os.replace(t, f)


class Claims:
    def __init__(self, root, ttl): self.r = root; self.ttl = ttl; self.me = JN + ".%d" % os.getpid(); os.makedirs(root + "/claim", exist_ok=True); os.makedirs(root + "/done", exist_ok=True)
    def fresh(self, u):
        d = "%s/claim/%s" % (self.r, u); h = rd(d + "/hb")
        try: return time.time() - (float(h) if h else os.path.getmtime(d)) < self.ttl
        except (OSError, ValueError): return True
    def take(self, u):
        d = "%s/claim/%s" % (self.r, u)
        if os.path.exists("%s/done/%s.json" % (self.r, u)): return False
        try: os.mkdir(d)
        except FileExistsError:
            if self.fresh(u): return False
            lk = d + ".tk"
            try: os.mkdir(lk)
            except FileExistsError:
                try:
                    if time.time() - os.path.getmtime(lk) > 300: os.rmdir(lk)
                except OSError: pass
                return False
            try:
                if self.fresh(u): return False
                say("CLAIM_TAKEOVER unit", u, "from", rd(d + "/owner") or "?"); wr(d + "/owner", self.me); wr(d + "/hb", str(time.time()))
            finally: os.rmdir(lk)
        else: wr(d + "/owner", self.me); wr(d + "/hb", str(time.time()))
        time.sleep(1.5); return rd(d + "/owner") == self.me and not os.path.exists("%s/done/%s.json" % (self.r, u))
    def beat(self, u):
        d = "%s/claim/%s" % (self.r, u)
        if rd(d + "/owner") != self.me: return False
        wr(d + "/hb", str(time.time())); return True
    def release(self, u):
        d = "%s/claim/%s" % (self.r, u)
        if rd(d + "/owner") == self.me: wr(d + "/hb", "0")


def tally(out):
    ok = {}; err = set()
    if os.path.exists(out):
        for l in open(out, encoding="utf-8"):
            try: r = json.loads(l)
            except ValueError: continue
            if "error" in r: err.add(r["id"])
            else: ok[r["id"]] = r
    return ok, err - set(ok)


def close_line(path):      # a worker killed while writing leaves half a line: end it, so that the next row is not glued to it
    if os.path.exists(path) and os.path.getsize(path):
        with open(path, "rb+") as f:
            f.seek(-1, 2)
            if f.read(1) != b"\n": f.write(b"\n")


def rss_mb(pgids):
    s = {}
    for d in os.listdir("/proc"):
        if not d.isdigit(): continue
        try:
            f = open("/proc/%s/stat" % d).read().rsplit(")", 1)[1].split(); g = int(f[2])
            if g in pgids: s[g] = s.get(g, 0) + int(f[21]) * os.sysconf("SC_PAGE_SIZE") // 1048576
        except (OSError, ValueError, IndexError): pass
    return max(s.values(), default=0)


def size(p):
    try: return os.path.getsize(p)
    except OSError: return 0


class Run:
    """One worker process and what it has produced since it was started."""
    def __init__(self, u, p, g, out, log): self.u = u; self.p = p; self.g = g; self.out = out; self.log = log; self.pos = size(out); self.sig = None; self.t = time.time(); self.consec = 0; self.good = 0; self.why = None
    def changed(self):
        s = (size(self.out), size(self.log))
        if s != self.sig: self.sig = s; self.t = time.time()
        return time.time() - self.t
    def rows(self):
        """Complete new rows as a list of True (good) / False (error row)."""
        if size(self.out) <= self.pos: return []
        with open(self.out, "rb") as f: f.seek(self.pos); b = f.read()
        b = b[:b.rfind(b"\n") + 1]; self.pos += len(b); r = []
        for l in b.splitlines():
            try: x = json.loads(l)
            except ValueError: continue
            r.append(not ("error" in x or x.get("rollout_error")))
        return r


# ---------------------------------------------------------------- the node loop (generation and closed loop)
def drive(work, srv, slots):
    """work: units, root, name(u) -> claim name, ready(u), out(u), start(u, slot, card, log) -> Popen, finish(u, rc, log_tail) -> ("done", info) | ("more", info) | ("fail", why), rss_gb, blocked()."""
    root = work.root; nl = "%s/nodes/%s" % (root, JN); os.makedirs(nl, exist_ok=True); ld = L + "/logs"; os.makedirs(ld, exist_ok=True); poll = float(E.get("VC_POLL_S", "5"))
    hang = float(E.get("VC_HANG_S", "7200")); ntry = int(E.get("VC_TRIES", "3")); uerr = int(E.get("VC_UNIT_ERRS", "3")); cerr = int(E.get("VC_CARD_ERRS", "5"))
    if hang < 6000 and E.get("VC_TEST") != "1": raise SystemExit("REFUSE: VC_HANG_S=%g is too close to the longest trunk seen (4303 s)" % hang)
    run = {}; cl = Claims(root, float(E.get("VC_TTL_S", "900"))); tries = {}; t0 = time.time(); flag = {"stop": None}; card = {}; gave = {}; cnt = dict(hang_kills=0, error_rows=0, good_rows=0, failed_workers=0)

    def on_term(*_): flag["stop"] = flag["stop"] or "SIGTERM"
    signal.signal(signal.SIGTERM, on_term); signal.signal(signal.SIGINT, on_term)
    peak = {}; last_b = last_g = 0; n_done = 0; code = 0; mh = float(E.get("VC_MAX_HOURS", "0")); drain = False; logs = lambda u: "%s/unit_%s.log" % (ld, work.name(u))

    def keep_log(u):      # simulator logs are large (planner messages): only the last 200 kB go to the shared disk
        if not os.path.exists(logs(u)): return ""
        with open(logs(u), "rb") as f: f.seek(0, 2); f.seek(max(0, f.tell() - 200000)); s = f.read()
        open("%s/unit_%s.tail.log" % (nl, work.name(u)), "wb").write(s); return s.decode("utf-8", "replace")

    def note_rows(r):
        for good in r.rows():
            if good: r.good += 1; r.consec = 0; card[r.g] = 0; cnt["good_rows"] += 1
            else: r.consec += 1; card[r.g] = card.get(r.g, 0) + 1; cnt["error_rows"] += 1
    try:
        while True:
            dead = [p for p in srv if p.poll() is not None]
            if dead: say("SERVER_DEAD", [(p.name, p.returncode) for p in dead], open(dead[0].log, errors="replace").read()[-1500:]); code = 5; break
            if flag["stop"]: say("STOP", flag["stop"]); code = 6; break
            if time.time() - last_b > 30:
                last_b = time.time()
                for s, r in list(run.items()):
                    if not cl.beat(work.name(r.u)): say("CLAIM_LOST unit", r.u, "-> killed"); stop(r.p); del run[s]
            if time.time() - last_g > 20:
                last_g = time.time()
                for c in gpu().split(";"):
                    if c: i, m, ut = c.split(","); q = peak.setdefault(i, [0, 0, 0]); q[0] = max(q[0], int(m)); q[1] += int(ut); q[2] += 1
            for s, r in list(run.items()):
                ended = r.p.poll() is not None; note_rows(r)
                if not ended:
                    idle = r.changed()
                    if r.consec >= uerr: r.why = "%d consecutive error rows" % r.consec
                    elif idle > hang: r.why = "HANG: log and output unchanged for %d s" % idle; cnt["hang_kills"] += 1
                    elif work.rss_gb and rss_mb({r.p.pid}) > work.rss_gb * 1024: r.why = "RSS over %g GB" % work.rss_gb
                    if not r.why: continue
                    say("KILL unit", r.u, "card", r.g, r.why); stop(r.p); note_rows(r)
                u = r.u; txt = keep_log(u); del run[s]; rc = r.p.returncode
                if rc == 42: say("SERVER_DEAD reported by unit", u, txt[-600:]); code = 5; cl.release(work.name(u)); break
                st, info = ("fail", r.why) if r.why and not (r.why.startswith("RSS") and r.good) else ("more", r.why) if r.why else work.finish(u, rc, txt, tries.get(u, 0) >= ntry)
                if st == "more" and not r.good: st, info = "fail", "worker ended without a new row (%s)" % info
                say("UNIT_EXIT", u, "rc", rc, st, info)
                if st == "done": wr("%s/done/%s.json" % (root, work.name(u)), json.dumps(dict(info, unit=u, node=JN, t=time.time()))); n_done += 1
                elif st == "more": tries[u] -= 1
                else:
                    cnt["failed_workers"] += 1
                    if not r.good and not r.consec: card[r.g] = card.get(r.g, 0) + 1      # crashed / hung before writing any row
                    if tries.get(u, 0) >= ntry: gave[work.name(u)] = str(info)[:300]; say("UNIT_GAVE_UP", u, info, txt[-800:]); code = 7
                cl.release(work.name(u))
            if code == 5: break
            bad = [g for g, n in card.items() if n >= cerr]
            if bad: say("TOO_MANY_ERRORS cards", bad, "consecutive error rows / failed workers", card, "-> node stops"); code = 8; break
            if mh and time.time() - t0 > mh * 3600 and not drain: drain = True; say("MAX_HOURS: no new units")
            if not drain:
                for s, g in enumerate(slots):
                    if s in run: continue
                    busy = [r.u for r in run.values()]; u = next((u for u in work.units if tries.get(u, 0) < ntry and u not in busy and work.ready(u) and cl.take(work.name(u))), None)
                    if u is None: break
                    tries[u] = tries.get(u, 0) + 1; close_line(work.out(u)); run[s] = Run(u, work.start(u, s, g, logs(u)), g, work.out(u), logs(u)); say("START unit", u, "slot", s, "card", g, "try", tries[u])
                    time.sleep(float(E.get("VC_STAGGER_S", "4")))
                    if s % 8 == 7: break
            if not run:
                if not drain and work.blocked(cl): time.sleep(poll * 6); continue
                say("NOTHING_LEFT for this node"); break
            time.sleep(poll)
    finally:
        shutdown([r.p for r in run.values()])
        for r in run.values(): keep_log(r.u); cl.release(work.name(r.u))
        if E.get("VC_KEEP_SERVERS") != "1": shutdown(srv)
        for p in srv: open("%s/%s.tail.log" % (nl, p.name), "w").write(open(p.log, errors="replace").read()[-20000:])
        sm = dict(code=code, units_done=n_done, gave_up=gave, elapsed_s=int(time.time() - t0), gpu_peak_mib_mean_util={k: [v[0], round(v[1] / max(1, v[2]))] for k, v in peak.items()}, **cnt); wr(nl + "/summary.json", json.dumps(sm)); say("NODE_END code", code, json.dumps(sm))
    return code


class Gen:
    rss_gb = 0
    def __init__(self, root, jobs, nunit, units, base, cc, lc, args): self.root = root; self.jobs = jobs; self.nunit = nunit; self.units = units; self.b = base; self.cc = cc; self.lc = lc; self.args = args; self.maxerr = int(E.get("VC_MAX_ERR_ROWS", "1"))
    def name(self, u): return str(u)
    def ready(self, u): return True
    def blocked(self, cl): return False
    def out(self, u): return "%s/out_%d.jsonl" % (self.root, u)
    def start(self, u, s, g, log): return gen(u, self.nunit, self.jobs, self.out(u), g, self.b + g, self.b + 20 + s % len(self.cc), self.b + 30 + s % len(self.lc), log, self.args)

    def finish(self, u, rc, txt, last):
        ok, err = tally(self.out(u)); sk = {}
        for r in ok.values():
            if r.get("skipped"): k = str(r["skipped"])[:60]; sk[k] = sk.get(k, 0) + 1
        info = dict(ok=len(ok), err=sorted(err), branched=sum(bool(r.get("branched")) for r in ok.values()), skipped=sk)
        if rc == 0 and "WORKER_END" in txt[-3000:] and (not err or (last and len(err) <= self.maxerr)): return "done", info
        return "fail", dict(info, rc=rc, log=txt[-300:] if rc else "")


def main():
    root = E["VC_DATA"]; os.makedirs(root, exist_ok=True); src = E["VC_JOBS"]; jobs = root + "/jobs.csv"
    if not os.path.exists(jobs): shutil.copyfile(src, jobs + "." + JN); os.replace(jobs + "." + JN, jobs)
    if open(src).read() != open(jobs).read(): raise SystemExit("REFUSE: %s differs from VC_JOBS" % jobs)
    nunit = 1 + max(int(r["shard"]) for r in csv.DictReader(open(jobs)))
    units = [int(u) for u in E["VC_UNITS"].split(",")] if E.get("VC_UNITS") else list(range(nunit))
    ng = int(E["C_NGPU"]); sims = [int(x) for x in E["VC_SIMS"].split(",")]; assert len(sims) == ng, (sims, ng)
    cc = [int(x) for x in E["VC_CAND_CARDS"].split(",")]; lc = [int(x) for x in E["VC_LOC_CARDS"].split(",")]; args = GEN_ARGS + " " + E.get("VC_GEN_EXTRA", "").replace(",,", " ")
    ld = L + "/logs"; os.makedirs(ld, exist_ok=True)
    b = free_base(40); srv = [policy_server(g, b + g, ld) for g in range(ng)] + [cand_server(g, b + 20 + i, ld) for i, g in enumerate(cc)] + [qwen_server("loc", g, b + 30 + i, ld) for i, g in enumerate(lc)]
    slots = [g for k in range(max(sims)) for g in range(ng) if k < sims[g]]
    wait_ready(srv); say("NODE", JN, "units", len(units), "of", nunit, "slots", len(slots), "proposer", proposer(), "args", args)
    return drive(Gen(root, jobs, nunit, units, b, cc, lc, args), srv, slots)


if __name__ == "__main__": sys.exit(main())
