"""Plain arm: closed_loop/cl_node.py unchanged (claims, retries, identity, finish rules) with two differences: the worker is started through g_worker.py, and only the units in
G_UNITS (config.task,... or @file) are run. Results go to CL_ROOT below $RT_RUNS. G_SRC (default $RT_RUNS/plain_unguarded) = an older plain run without the guard:
G_SEED=1: a unit starts from a copy of its rows and expert cache there, so it continues where that run stopped. G_SEED=cache: only the expert cache is copied if there is one; this is the
setting for a run from scratch (closed_loop/run_plain.sh)."""
import json, os, shutil, sys
H = os.path.dirname(os.path.abspath(__file__)); B = os.path.dirname(H); sys.path[:0] = [B + "/collect", B + "/closed_loop"]
import node as N
import cl_node as C
TOP = os.environ["RT_RUNS"]; SRC = os.environ.get("G_SRC") or TOP + "/plain_unguarded"; ROOT = os.environ["CL_ROOT"]
if not os.path.abspath(ROOT).startswith(TOP + "/"): raise SystemExit("REFUSE: CL_ROOT must be below %s" % TOP)
U = [tuple(u.split(".")) for u in N.rd(os.environ["G_UNITS"][1:]).split(",")] if os.environ["G_UNITS"][0] == "@" else [tuple(u.split(".")) for u in os.environ["G_UNITS"].split(",")]
spawn0 = N.spawn


def spawn(cmd, log, env, cwd):
    i = next((i for i, x in enumerate(cmd) if x.endswith("/cl_vpg_rt.py")), None)
    return spawn0(cmd if i is None else cmd[:i] + [H + "/g_worker.py"] + cmd[i:], log, env, cwd)


def copy_once(a, b):
    """Complete lines of a, placed at b if b does not exist yet (atomic, safe with several nodes)."""
    if os.path.exists(b) or not os.path.exists(a): return
    os.makedirs(os.path.dirname(b), exist_ok=True); s = open(a, "rb").read(); s = s[:s.rfind(b"\n") + 1]; t = "%s.%s.%d" % (b, N.socket.gethostname(), os.getpid()); open(t, "wb").write(s)
    try: os.link(t, b)
    except FileExistsError: pass
    finally: os.unlink(t)


class CLG(C.CL):
    def __init__(self, base):
        mode = os.environ.get("G_SEED", "1")
        for c, t in U:
            copy_once("%s/cache/%s.%s.jsonl" % (SRC, t, c), "%s/cache/%s.%s.jsonl" % (ROOT, t, c))
            if mode == "1": copy_once("%s/results/%s/none/%s.jsonl" % (SRC, c, t), "%s/results/%s/none/%s.jsonl" % (ROOT, c, t))
        super().__init__(base); self.units = [u for u in self.units if (u[2], u[1]) in U]
        if len(self.units) != len(U): raise SystemExit("REFUSE: %d of %d units known" % (len(self.units), len(U)))
        if mode == "1":
            a = json.load(open(SRC + "/ident_none.json")); b = json.load(open(ROOT + "/ident_none.json"))
            if a != b: raise SystemExit("REFUSE: identity differs from the official run")
        if self.arms != ["none"]: raise SystemExit("REFUSE: plain arm only")


N.spawn = spawn; C.CL = CLG
if __name__ == "__main__": sys.exit(C.main())
