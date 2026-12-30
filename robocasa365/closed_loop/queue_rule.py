"""Queue of the closed loop on one machine, started through queue_fix.py. Output: $INTERJECT_RUNS/robocasa365/<RCV_RUN>/<RCV_ARM>. RCV_RULE=stall_retry|fixed_retry|random_action [RCV_RULE_P RCV_RULE_SEED] runs run_rule.py (RCV_TAU must be plain) with the policy servers only (random_action: + proposer and localiser, never the supervisor).
Without RCV_RULE it runs the unchanged run_rcv.py / serve_rcv.py (plain arm, untrained arm = RCV_ADAPTER=base).
Manager for run_rcv.py / run_rule.py (stdlib), adapted from collect/vqueue.py. One arm per call; several copies on machines that share the output folder may share a run name (claims by mkdir + heartbeat; stale after 15 min).
env: RC_JOB_NAME = name of this copy (default: host name), RC_TMP = folder for temporary images, RCV_RUN RCV_ARM RCV_JOBS RCV_TABLE=train|pilot|official RCV_NSHARD RCV_TAU=plain|<x>|inf|-inf RCV_ADAPTER=base|<dir> VIS_MODE [RCV_AUDIT RCV_WORKERS=6 RCV_XR=2 RCV_HANG_S=3600 RCV_TEST_BONUS RCV_TEST_KILL=sup:60 RCV_MAX_HOURS]
exit: 0 all episodes valid, 3 shards failed twice, 4 a server died (all workers killed), 5 servers did not start, 6 action / gate fault, 7 identity mismatch, 8 stopped or time limit with work left"""
import csv, json, os, re, shutil, signal, subprocess, sys, time
from pathlib import Path
import socket
H = Path(__file__).resolve().parent; RCD = H.parent / "collect"; V = H; E = os.environ; RUN, ARM = E["RCV_RUN"], E["RCV_ARM"]; assert re.fullmatch(r"\w+", RUN) and re.fullmatch(r"\w+", ARM)
O = Path(E["INTERJECT_RUNS"]) / "robocasa365" / RUN / ARM; N = int(E["RCV_NSHARD"]); NG = int(E["C_NGPU"]); XPG = int(E.get("RCV_XR", 2)); WPG = int(E.get("RCV_WORKERS", 6)); JOB = E.get("RC_JOB_NAME") or socket.gethostname(); TAU = E["RCV_TAU"]; SUP = TAU != "plain"; RULE = E.get("RCV_RULE", ""); RND = RULE == "random_action"; assert RULE in ("", "stall_retry", "fixed_retry", "random_action") and not (RULE and SUP); HANG = float(E.get("RCV_HANG_S", 3600)); MAXS = float(E.get("RCV_MAX_HOURS", 0)) * 3600
L = O / "logs" / JOB; IMG = Path(E["RC_TMP"]) / ("rcv_%s_%s" % (RUN, ARM)); AD = E.get("RCV_ADAPTER", "base")
for d in (L, O / "claims", IMG): d.mkdir(parents=True, exist_ok=True)
say = lambda *x: print(time.strftime("%F %T"), "[%s/%s]" % (RUN, ARM), *x, flush=True)


def pong(p):
    with socket.socket() as s: s.settimeout(3); return s.connect_ex(("127.0.0.1", p)) == 0


def kill(p):
    for sig, w in ((signal.SIGTERM, 20), (signal.SIGKILL, 10)):
        if p.poll() is not None: return
        try: os.killpg(p.pid, sig); p.wait(w)
        except (OSError, subprocess.TimeoutExpired): pass


def spawn(c, env, log, cwd):
    e = dict(E); e.pop("CUDA_VISIBLE_DEVICES", None); e.update({k: str(v) for k, v in env.items()})
    with open(log, "a") as f: return subprocess.Popen([str(x) for x in c], cwd=cwd, env=e, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)


def fix_tail(f):
    """a worker killed while writing leaves a last line without newline; close it so that the next record starts on its own line (the broken line is not JSON and is skipped by every reader)."""
    if f.exists() and f.stat().st_size and f.read_bytes()[-1:] != b"\n":
        with open(f, "a") as h: h.write("\n")
        say("closed a half-written last line in", f.name)


def done():
    s = set()
    for f in O.glob("out_*.jsonl"):
        for l in open(f):
            try: r = json.loads(l)
            except ValueError: continue
            if r.get("success") is not None and not r.get("program_error"): s.add(r["id"])
    return s


def claim(k):
    d = O / "claims" / str(k)
    try: d.mkdir()
    except FileExistsError:
        c = L / ".clock"; c.write_text("x")
        try: b = d / "beat"; age = c.stat().st_mtime - (b if b.exists() else d).stat().st_mtime
        except OSError: return None
        if age < 900: return None
        try: d.rename(d.with_name(".stale_%s_%d" % (k, time.time_ns()))); d.mkdir()
        except OSError: return None
        say("took over stale shard", k)
    (d / "owner").write_text(JOB); (d / "beat").write_text("x"); return d


def main():
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(143)); J = Path(E["RCV_JOBS"]); J = J if J.is_absolute() else H / J; T = O / "jobs.csv"
    if not T.exists(): t = O / ("jobs.tmp." + JOB); shutil.copyfile(J, t); os.replace(t, T); (O / "nshard").write_text(str(N))
    if T.read_bytes() != J.read_bytes() or int((O / "nshard").read_text()) != N: sys.exit("REFUSE: job table or shard count differs from the first launch of this run")
    A = json.dumps({"rule": RULE, "p": E.get("RCV_RULE_P") if RND else None, "seed": E.get("RCV_RULE_SEED") if RND else None, "tau": TAU, "adapter": AD if SUP else None}, sort_keys=True); P = O / "arm_params.json"
    if not P.exists(): t = O / ("par.tmp." + JOB); t.write_text(A); os.replace(t, P)
    if P.read_text() != A: sys.exit("REFUSE: arm parameters differ from the first launch of this run / arm: %s now %s (use a new run name)" % (P.read_text(), A))
    R = list(csv.DictReader(open(T))); ids = [{r["id"] for r in R[k::N]} for k in range(N)]; order = sorted(range(N), key=lambda k: -sum(int(r["horizon"]) for r in R[k::N])); live = {}; srv = []; fail = {}; t0 = time.time(); beat = mon = 0; rc = 0; idle = None
    try:
        for g in range(NG):
            q = dict(PYTHONPATH=E.get("VR_OVERLAY", ""), OMP_NUM_THREADS=4, VPG_MODEL=E["VR_QWEN"], UNI_TAU=TAU if SUP else "inf"); X = [("xr", 15881 + g * 8 + x, [E["VR_PY_XR"], "-u", "xr_server.py", "--model", E["SUP_RC_XR_MODEL"], "--port", 15881 + g * 8 + x], {}) for x in range(XPG)]
            if SUP or RND: X += [("cand", 47701 + g, [E["VR_PY_SUP"], "-u", "rc_infer.py", "--model", E["VR_QWEN"], "--port", 47701 + g], q), ("loc", 47801 + g, [E["VR_PY_SUP"], "-u", V / "loc_entry_rc.py", 47801 + g], q)]
            if SUP: X += [("sup", 47901 + g, [E["VR_PY_SUP"], "-u", V / "serve_rcv.py", "--model", E["VR_QWEN"], "--port", 47901 + g] + ([] if AD == "base" else ["--adapter", AD]), q)]
            for nm, p, c, e in X: lg = L / ("%s_%d_%d.log" % (nm, p, int(t0))); srv.append((nm, p, spawn(c, dict(e, CUDA_VISIBLE_DEVICES=g), lg, RCD), lg))
        while not all(pong(p) and "SERVING" in f.read_text(errors="replace") for _, p, _, f in srv):
            bad = [(n, f.read_text(errors="replace")[-1200:]) for n, p, x, f in srv if x.poll() is not None]
            if bad or time.time() - t0 > 1200: say("SERVE_FAILED", bad); return 5
            time.sleep(4)
        say("servers ready in", int(time.time() - t0), "s:", [n for n, *_ in srv]); last = time.time(); seen = {p: last for _, p, _, _ in srv}; D = done(); slots = [(w, g) for w in range(WPG) for g in range(NG)]
        while True:
            tk = E.get("RCV_TEST_KILL", "").split(":")
            if len(tk) == 2 and live and time.time() - min(v[4] for v in live.values()) > int(tk[1]):
                for n, p, x, _ in srv:
                    if n == tk[0] and x.poll() is None: say("TEST: killing", n, p); kill(x)
            if time.time() - last > 30:      # a busy single-threaded server may refuse a port check: only 4 minutes without any success count as dead (a worker's own request has its own timeout)
                last = time.time(); [seen.__setitem__(p, last) for _, p, _, _ in srv if pong(p)]
            down = [(n, p) for n, p, x, _ in srv if x.poll() is not None or time.time() - seen[p] > 240]
            if E.get("RCV_TEST_BLIND") == "1" and down: down = []        # test only: let the worker notice the dead server by itself
            if down: say("SERVER_DEAD", down, "-> stopping all workers, nothing is recorded as finished"); return 4
            for s, (p, k, c, lg, st) in list(live.items()):
                b = O / ("out_%04d.jsonl.beat" % k)
                if p.poll() is None:
                    if time.time() - max(st, b.stat().st_mtime if b.exists() else 0) > HANG + 900: say("HANG shard", k, "-> killed"); kill(p)
                    else: continue
                live.pop(s); shutil.rmtree(c, ignore_errors=True); D = done(); left = len(ids[k] - D); say("shard", k, "exit", p.returncode, "unfinished", left, "in", int(time.time() - st), "s")
                if p.returncode in (3, 4, 7): say("LOUD_STOP by a worker:", [l for l in lg.read_text(errors="replace").splitlines() if "LOUD_STOP" in l or "SERVER_DEAD" in l][-1:], lg); return {3: 4, 4: 6, 7: 7}[p.returncode]
                if left: fail[k] = fail.get(k, 0) + 1
            if time.time() - beat > 60:
                for p, k, c, *_ in live.values(): (c / "beat").write_text("x")
                beat = time.time()
            if (O / "STOP").exists() or (H / "STOP").exists() or (MAXS and time.time() - t0 > MAXS): say("stop file / time limit"); rc = 8; break
            left = [k for k in order if ids[k] - D and fail.get(k, 0) < 2 and k not in [v[1] for v in live.values()]]; free = [s for s in slots if s not in live]
            if left and free:
                for k in left:
                    c = claim(k)
                    if not c: continue
                    D = done()
                    if not ids[k] - D: shutil.rmtree(c, ignore_errors=True); continue
                    fix_tail(O / ("out_%04d.jsonl" % k)); w, g = s = free[0]; lg = L / ("w_%04d.log" % k); cmd = [E["VR_PY_SIM"], "-u", H / "run_rule.py" if RULE else V / "run_rcv.py", "--jobs", T, "--out", O / ("out_%04d.jsonl" % k), "--table", E["RCV_TABLE"], "--shard", "%d/%d" % (k, N), "--img", IMG,
                           "--audit", E.get("RCV_AUDIT", "0") if SUP or RULE else 0, "--xr-port", 15881 + g * 8 + w % XPG]
                    cmd += ["--rule", RULE] if RULE else ["--policy", "sup" if SUP else "plain"]
                    if RND: cmd += ["--cand-port", 47701 + g, "--loc-port", 47801 + g, "--rule-p", E["RCV_RULE_P"], "--rule-seed", E["RCV_RULE_SEED"]]
                    if SUP: cmd += ["--sup-port", 47901 + g, "--cand-port", 47701 + g, "--loc-port", 47801 + g, "--expect-tau=" + str(float(TAU))] + (["--allow-test-bonus"] if E.get("RCV_TEST_BONUS") and E["RCV_TABLE"] == "train" else [])
                    p = spawn(cmd, dict(PYTHONHASHSEED=0, SUP_GPU=g, MUJOCO_EGL_DEVICE_ID=g, OMP_NUM_THREADS=1, SUP_CAND_FALLBACK_OK=0, SUP_IMG=1), lg, L); live[s] = (p, k, c, lg, time.time()); say("start shard", k, "gpu", g, "pid", p.pid); idle = None; break
                else:
                    if not live:
                        idle = idle or time.time(); D = done()
                        if time.time() - idle > 120: say("remaining shards are held by other copies"); rc = 8; break
            elif not live: break
            if time.time() - mon > 120:
                m = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split(); say("monitor live", len(live), "episodes", len(D), "/", len(R), "gpu_mem", m, "elapsed", int(time.time() - t0)); mon = time.time()
            time.sleep(3)
        if rc == 0 and len(done()) < len(R): rc = 3; say("FAILED shards", fail)
        return rc
    finally:
        for p, k, c, *_ in live.values(): kill(p); shutil.rmtree(c, ignore_errors=True)
        for _, _, x, _ in srv: kill(x)
        say("QUEUE_END valid episodes", len(done()), "/", len(R), "elapsed", int(time.time() - t0))


if __name__ == "__main__": x = main(); say("EXIT", x); sys.exit(x)
