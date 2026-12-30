"""gx_node.py gen|cl|rule : the schedulers collect/node.py, closed_loop/cl_node.py and controls/r_node.py (imported) with one difference: every simulator worker is
started through gx_worker.py -> g_any.py (ray-tracing guard, identity in every row).
  gen   GX_OUT = name below $RT_DATA. If there is an unfinished older collection without the guard in GX_OLD (default $RT_DATA/gen_unguarded; none in a fresh start), a unit starts from a copy of its complete
        rows there (GX_SEED=0: no copy). VC_UNITS = units (default all), VC_GEN_EXTRA as in node.py.
        Units already done there, or claimed there by a node that is alive, are left out, except GX_FORCE=9,34,35 (units that cannot finish there). GX_REVERSE=1: highest unit first
        (away from machines that still run the older collection from the lowest unit up).
  cl    supervisor arm: CL_* and UNI_TAU as in cl_node.py, CL_ARMS=sup. GX_OUT = name below $RT_RUNS; the plain rows, their done marks and a copy of the expert cache come from GX_PLAIN (default $RT_RUNS/plain).
  rule  RULE_ARMS etc. as in r_node.py. GX_OUT = name below $RT_RUNS; RULE_PLAIN_ROOT defaults to GX_PLAIN."""
import json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); B = os.path.dirname(H); mode = sys.argv[1]; E = os.environ; sys.path[:0] = [B + "/collect", B + "/closed_loop"]; TOP = E["RT_DATA"] if mode == "gen" else E["RT_RUNS"]
import node as N
SCR = ("/gen_branches_vpg_c.py", "/cl_vpg_rt.py", "/rule_rt.py"); ROOT = "%s/%s" % (TOP, E["GX_OUT"]); spawn0 = N.spawn
if not os.path.realpath(ROOT).startswith(os.path.realpath(TOP) + "/") or E["GX_OUT"] in ("plain", "plain_unguarded", "gen_unguarded"): raise SystemExit("REFUSE: GX_OUT=%s" % E["GX_OUT"])


def guarded(cmd):
    if cmd[0] != E["PY_ROBOTWIN"]: return cmd                       # policy and Qwen servers do not render
    i = [i for i, x in enumerate(cmd) if x.endswith(SCR)]
    if len(i) != 1 or i[0] != 2: raise SystemExit("REFUSE: unknown simulator command %s" % cmd[:4])
    return cmd[:2] + [H + "/gx_worker.py"] + cmd[2:]


def copy_once(a, b, whole=False):
    """jsonl: complete lines only (a may still be growing); whole=True: the file as it is (the identity json has no final newline)."""
    if os.path.exists(b) or not os.path.exists(a): return
    os.makedirs(os.path.dirname(b), exist_ok=True); s = open(a, "rb").read(); s = s if whole else s[:s.rfind(b"\n") + 1]; t = "%s.%s.%d" % (b, N.socket.gethostname(), os.getpid()); open(t, "wb").write(s)
    try: os.link(t, b)
    except FileExistsError: pass
    finally: os.unlink(t)


def link_once(a, b):
    os.makedirs(os.path.dirname(b), exist_ok=True)
    try: os.symlink(os.path.realpath(a), b)
    except FileExistsError: pass


N.spawn = lambda cmd, log, env, cwd: spawn0(guarded(cmd), log, env, cwd)
if mode == "gen":
    OLD = E.get("GX_OLD") or E["RT_DATA"] + "/gen_unguarded"; force = {int(x) for x in (E.get("GX_FORCE") or "").split(",") if x}; ttl = 900; E["VC_DATA"] = ROOT; E.setdefault("VC_JOBS", B + "/collect/jobs.csv")

    class Gen(N.Gen):
        def __init__(self, *a): super().__init__(*a); self.units = sorted(self.units, key=lambda u: (u not in force, -u if E.get("GX_REVERSE") == "1" else u))
        def ready(self, u):
            if u in force: return True
            if os.path.exists("%s/done/%d.json" % (OLD, u)): return False
            try: return N.time.time() - float(N.rd("%s/claim/%d/hb" % (OLD, u)) or 0) > ttl
            except ValueError: return True
        def start(self, u, *a):
            if E.get("GX_SEED", "1") == "1": copy_once("%s/out_%d.jsonl" % (OLD, u), self.out(u))
            N.close_line(self.out(u)); return super().start(u, *a)
    N.Gen = Gen; main = N.main
elif mode in ("cl", "rule"):
    P = E.get("GX_PLAIN") or E["RT_RUNS"] + "/plain"
    if not os.path.exists(P + "/ident_none.json"): raise SystemExit("REFUSE: no plain root %s" % P)
    if mode == "rule": sys.path.insert(0, B + "/controls"); E["RULE_ROOT"] = ROOT; E.setdefault("RULE_PLAIN_ROOT", P); import r_node as M; M.N.spawn = N.spawn; main = M.main
    else:
        if E.get("CL_ARMS") != "sup": raise SystemExit("REFUSE: CL_ARMS=sup only (the plain rows exist)")
        import cl_node as M
        E["CL_ROOT"] = ROOT; copy_once(P + "/ident_none.json", ROOT + "/ident_none.json", True)
        for d, _, fs in os.walk(P):
            r = os.path.relpath(d, P)
            for f in fs:
                if r == "done" or r.startswith("results/"): link_once("%s/%s" % (d, f), "%s/%s/%s" % (ROOT, r, f))
                elif r == "cache": copy_once("%s/%s" % (d, f), "%s/cache/%s" % (ROOT, f))
        main = M.main
else: raise SystemExit("mode")
if __name__ == "__main__": os.makedirs(ROOT, exist_ok=True); sys.exit(main())
