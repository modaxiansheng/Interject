"""Launcher core of the collection on one machine (stdlib): starts the servers of every GPU and hands out the shards. Several copies on machines that share the output folder may work on one VR_NAME.
Started through vqueue_fix.py by run_collect.sh. Output folder <out> = $INTERJECT_DATA/robocasa365/$VR_NAME. RC_JOB_NAME = name of this copy (default: host name), RC_TMP = folder for temporary images.
Shard k = rows[k::VR_NSHARD] of <out>/jobs.csv. Claim = mkdir claims/<k> (atomic) + heartbeat every 60 s; a claim without heartbeat for 15 min can be taken over.
Resume: run the same command again; finished trunk ids are skipped (gen_branches_rc done_ids over out_*.jsonl). Images: written to RC_TMP, one tar per shard and copy in <out>/img/.
Any dead / unreachable server -> all workers of this copy are killed, claims released, exit 4. Stop file: <out>/STOP."""
import csv, json, os, re, shutil, signal, socket, subprocess, sys, tarfile, time
from pathlib import Path
H = Path(__file__).resolve().parent; RCD = H; E = os.environ
NAME = E["VR_NAME"]; assert re.fullmatch(r"[A-Za-z0-9_]+", NAME); O = Path(E["INTERJECT_DATA"]) / "robocasa365" / NAME; N = int(E["VR_NSHARD"]); NG = int(E["C_NGPU"]); XPG = int(E.get("VR_XR_PER_GPU", 2)); WPG = int(E.get("VR_WORKERS_PER_GPU", 6))
JOB = E.get("RC_JOB_NAME") or socket.gethostname(); MAXS = float(E.get("VR_MAX_HOURS", 0)) * 3600; IMG = Path(E["RC_TMP"]) / ("vpg_" + JOB)
for d in ("claims", "img", "logs/" + JOB): (O / d).mkdir(parents=True, exist_ok=True)
L = O / "logs" / JOB
say = lambda *x: print(time.strftime("%F %T"), *x, flush=True)


def load_jobs():
    J = Path(E["VR_JOBS"]); J = J if J.is_absolute() else H / J; T = O / "jobs.csv"
    if not T.exists():
        t = O / ("jobs.tmp." + JOB); shutil.copyfile(J, t)
        try: os.link(t, T)
        except FileExistsError: pass
        t.unlink()
    if T.read_bytes() != J.read_bytes(): sys.exit("REFUSE: %s differs from VR_JOBS" % T)
    m = O / "nshard"
    try:
        with open(m, "x") as f: f.write(str(N))
    except FileExistsError:
        if int(m.read_text()) != N: sys.exit("REFUSE: VR_NSHARD differs from the first launch")
    R = list(csv.DictReader(open(T))); sys.path.insert(0, str(RCD)); import rc_common as RC
    hold = set(json.loads((H.parent / "heldout_task_names.json").read_text())); bad = [r["id"] for r in R if r["task"] in hold or r["task"] in RC.TARGET50 or r["split"] != "pretrain" or int(r["ep_seed"]) < 1000000 or RC.seed_is_eval(int(r["ep_seed"]))]
    if bad or len({r["id"] for r in R}) != len(R): sys.exit("REFUSE: held-out / evaluation / duplicate rows: %s" % bad[:5])
    return R


def done():
    s = set()
    for f in O.glob("out_*.jsonl"):
        for l in open(f):
            try: r = json.loads(l)
            except ValueError: continue
            if "error" not in r: s.add(r["id"])
    return s


def pong(p):
    with socket.socket() as s: s.settimeout(3); return s.connect_ex(("127.0.0.1", p)) == 0


def kill(p):
    for sig, w in ((signal.SIGTERM, 20), (signal.SIGKILL, 10)):
        if p.poll() is not None: return
        try: os.killpg(p.pid, sig); p.wait(w)
        except (OSError, subprocess.TimeoutExpired): pass


def claim(k):
    d = O / "claims" / str(k)
    try: d.mkdir()
    except FileExistsError:
        c = O / "logs" / JOB / ".clock"; c.write_text("x"); b = d / "beat"
        try: age = c.stat().st_mtime - (b if b.exists() else d).stat().st_mtime
        except OSError: return None
        if age < 900: return None
        try: d.rename(d.with_name(".stale_%s_%s_%d" % (k, JOB, time.time()))); d.mkdir()
        except OSError: return None
        say("took over stale shard", k)
    (d / "owner").write_text(JOB); (d / "beat").write_text("x"); return d


def release(d):
    try:
        if (d / "owner").read_text() == JOB: shutil.rmtree(d, ignore_errors=True)
    except OSError: pass


def spawn(cmd, env, log, cwd=RCD):
    e = dict(E); e.pop("CUDA_VISIBLE_DEVICES", None); e.update({a: str(b) for a, b in env.items()})
    with open(log, "a") as f: return subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=e, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)


def pack(k, d):
    if any(d.rglob("*")):
        t = O / "img" / ("img_%04d_%s.tar" % (k, JOB)); i = 1
        while t.exists(): t = O / "img" / ("img_%04d_%s_%d.tar" % (k, JOB, i)); i += 1
        with tarfile.open(str(t) + ".tmp", "w") as f: f.add(d, arcname=".")
        os.replace(str(t) + ".tmp", t)
    shutil.rmtree(d, ignore_errors=True)


def main():
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(143)); R = load_jobs(); ids = [{r["id"] for r in R[k::N]} for k in range(N)]; rc = 0; t0 = time.time(); live = {}; srv = []; fail = {}; beat = mon = 0; order = sorted(range(N), key=lambda k: -sum(int(r["horizon"]) for r in R[k::N])); idle = None
    try:
        for g in range(NG):
            ps = [("xr", 15881 + g * 8 + x, [E["VR_PY_XR"], "-u", "xr_server.py", "--model", E["SUP_RC_XR_MODEL"], "--port", 15881 + g * 8 + x], {}) for x in range(XPG)]
            q = dict(PYTHONPATH=E.get("VR_OVERLAY", ""), OMP_NUM_THREADS=4, VPG_MODEL=E["VR_QWEN"])
            ps += [("cand", 47701 + g, [E["VR_PY_SUP"], "-u", "rc_infer.py", "--model", E["VR_QWEN"], "--port", 47701 + g], q), ("loc", 47801 + g, [E["VR_PY_SUP"], "-u", H / "vserve_rc.py", 47801 + g], q)]
            for n, p, c, e in ps: srv.append((n, p, spawn(c, dict(e, CUDA_VISIBLE_DEVICES=g), L / ("%s_%d.log" % (n, p))), L / ("%s_%d.log" % (n, p))))
        while not all(pong(p) and "SERVING" in f.read_text(errors="replace") for _, p, _, f in srv):
            bad = [(n, f.read_text(errors="replace")[-1500:]) for n, p, x, f in srv if x.poll() is not None]
            if bad or time.time() - t0 > 1200: say("SERVE_FAILED", bad); return 5
            time.sleep(5)
        say("servers ready in", int(time.time() - t0), "s"); D = done(); slots = [(w, g) for w in range(WPG) for g in range(NG)]
        while True:
            tk = E.get("VR_TEST_KILL", "").split(":")   # test only: "loc:90" kills that server 90 s after the first worker started
            if len(tk) == 2 and live and time.time() - min(v[4] for v in live.values()) > int(tk[1]):
                for n, p, x, _ in srv:
                    if n == tk[0] and x.poll() is None: say("TEST: killing", n, p); kill(x)
            down = [(n, p) for n, p, x, _ in srv if x.poll() is not None or not pong(p)]
            if down: say("SERVER_DEAD", down, "-> stopping all workers"); return 4
            for s, (p, k, c, im, st) in list(live.items()):
                if p.poll() is None: continue
                pack(k, im); release(c); live.pop(s); D = done(); left = len(ids[k] - D); say("shard", k, "exit", p.returncode, "unfinished", left, "in", int(time.time() - st), "s")
                if p.returncode == 3: say("SERVER_DEAD reported by a worker, see", L / ("w_%04d.log" % k)); return 4
                if left: fail[k] = fail.get(k, 0) + 1
            if time.time() - beat > 60:
                for p, k, c, im, st in live.values(): (c / "beat").write_text("x")
                beat = time.time()
            stop = (O / "STOP").exists(); late = MAXS and time.time() - t0 > MAXS
            if stop: say("STOP file"); break
            free = [s for s in slots if s not in live]; left = [k for k in order if ids[k] - D and fail.get(k, 0) < 2 and k not in [v[1] for v in live.values()]]
            if free and left and not late:
                for k in left:
                    c = claim(k)
                    if not c: continue
                    D = done()
                    if not ids[k] - D: release(c); continue
                    w, g = s = free[0]; im = IMG / str(k); im.mkdir(parents=True, exist_ok=True)
                    env = dict(PYTHONHASHSEED=0, SUP_GPU=g, SUP_SHARD="%d/%d" % (k, N), MUJOCO_EGL_DEVICE_ID=g, OMP_NUM_THREADS=1, SUP_CAND_FALLBACK_OK=0, VPG_PORT=47801 + g, SUP_RC_IMG_ROOT=im, SUP_IMG=1)
                    p = spawn([E["VR_PY_SIM"], "-u", H / "gen_vpg_rc.py", "run", O / "jobs.csv", O / ("out_%04d.jsonl" % k), "--xr-port", 15881 + g * 8 + w % XPG, "--cand-source", "llm", "--cand-port", 47701 + g], env, L / ("w_%04d.log" % k), L)
                    live[s] = (p, k, c, im, time.time()); say("start shard", k, "gpu", g, "pid", p.pid); idle = None; break
                else:
                    if not live:
                        idle = idle or time.time()
                        if time.time() - idle > 120: say("remaining shards are held by other copies"); break
                        D = done()
            elif not live: break
            if time.time() - mon > 120:
                mem = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
                try: ram = int(Path("/sys/fs/cgroup/memory.current").read_text()) >> 30
                except (OSError, ValueError): ram = -1
                say("monitor live", len(live), "trunks_done", len(D), "/", len(R), "gpu_mem", mem, "ram_gb", ram, "elapsed", int(time.time() - t0)); mon = time.time()
            time.sleep(3)
        if any(v >= 2 for v in fail.values()): say("shards failed twice", fail); rc = 3
        return rc
    finally:
        for p, k, c, im, st in live.values(): kill(p); pack(k, im); release(c)
        for _, _, x, _ in srv: kill(x)
        say("QUEUE_END trunks_done", len(done()), "/", len(R), "elapsed", int(time.time() - t0))


if __name__ == "__main__": sys.exit(main())
