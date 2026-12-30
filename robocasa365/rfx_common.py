"""Shared part of the programs that generate branches or run episodes on RoboCasa365 with the corrected renderer.  Nothing here changes what those programs do: it installs render_fix_rc (free fix + exact check) before the first env,
counts, and turns an unrepaired render fault (render_fix_rc.RenderFault, SystemExit 7) into "run this shard again".
  child process : install(); ... ; on RenderFault -> requeue_exit() = line in <out dir>/render_requeue.jsonl + exit code 77 (never 7: in the closed loop 7 already means identity mismatch)
  parent process: supervise() runs the child again (finished episodes / trunks are skipped by the unchanged resume logic), at most RFX_RETRY (default 2) reruns, then LOUD_STOP.
Identity: ident() = version string + sha256 of the fix files and of the files named by the caller; write it into the identity of every record, so that data with and without the fix cannot be mixed.
Per record: render_fix.stats (render_fix_rc.STATS, difference since the previous record of this process, so env build + reset are included), render_fix.stats_process (running totals),
            frame_health_img (frame_health_rc.frame_health on the newest frame of the 3 policy cameras at every policy call, per phase; depth counts taken from the log of the camera localisation: a list "depth_retries" and a reason "why" per decision).
Test switches (quick tests only): RFX_TEST_FAULT=<read number>:<attempts>:<id substring> raises RenderFault after that many reads of the process while the current id contains the substring and
RFX_ATTEMPT < attempts.  RFX_BENCH=1: once per process, at the first env close, 60 reads with and without the check on the live context (ms per read)."""
import hashlib, json, os, subprocess, sys, time
H = os.path.dirname(os.path.abspath(__file__)); RCD = os.path.dirname(H)
VERSION = "render_fix_c1225_v1"; REQUEUE = 77; RETRY = int(os.environ.get("RFX_RETRY", "2")); ATTEMPT = int(os.environ.get("RFX_ATTEMPT", "0"))
PIN = {"render_fix_rc.py": "a641ff068cac5e4c7bd8940068ee53dea765b20a9340d016b3aa1974dc48ae6d", "frame_health_rc.py": "6019a1d9454fbfbb805af1d811f82021fd01c4f7d9a13fcd7765ddeee7fef996"}      # the two files of this folder; a changed file is refused
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
CUR = {}; LAST = {}; TIME = {"read_s": 0.0, "n": 0}; TLAST = {}; ORIG = {}; RFID = {}; BENCH = {}


def ident(extra=()):
    for f, v in PIN.items():
        if sha(os.path.join(H, f)) != v: raise SystemExit("REFUSE: %s is not the pinned fix file" % f)
    RFID.clear(); RFID.update(version=VERSION, check="exact fill + depth range + framebuffer, rebuild <= 2", sha256={f: sha(os.path.join(H, f)) for f in tuple(PIN) + ("rfx_common.py",) + tuple(extra)}); return RFID


class Health:
    def __init__(s): s.reset("main")
    def reset(s, ph): s.c = {}; s.ph = ph
    def phase(s, ph): s.ph = ph

    def measure(s, ps):
        c = s.c.setdefault(s.ph, {"n_policy_calls": 0, "n_bad": 0, "first_bad_call": None, "why": {}})
        try:
            import numpy as np, frame_health_rc as FH
            why = FH.frame_health(rgb={k.split("robot0_")[-1]: np.asarray(q[-1]) for k, q in ps.img.items()})
        except Exception as e: why = ["error:" + repr(e)[:80]]  # noqa: BLE001   counting must never touch the episode
        c["n_policy_calls"] += 1
        if why:
            c["n_bad"] += 1; c["first_bad_call"] = c["first_bad_call"] or c["n_policy_calls"]
            for w in why: k = w.split(":")[0]; c["why"][k] = c["why"].get(k, 0) + 1

    def wrap(s, infer): return lambda ps, instr, seed: (s.measure(ps), infer(ps, instr, seed))[1]


HC = Health()


def install():
    """before the first env. Returns the render_fix_rc module."""
    import render_fix_rc as F
    import robosuite.utils.binding_utils as B
    C = B.MjRenderContext; ORIG["read"] = C.read_pixels; F.install(); chk = ORIG["chk"] = C.read_pixels; t = os.environ.get("RFX_TEST_FAULT", "").split(":")
    force = (int(t[0]), int(t[1]), t[2]) if len(t) == 3 else None

    def read_pixels(self, *a, **k):
        t0 = time.perf_counter(); out = chk(self, *a, **k); TIME["read_s"] += time.perf_counter() - t0; TIME["n"] += 1
        if force and F.STATS["reads"] >= force[0] and ATTEMPT < force[1] and force[2] in str(CUR.get("id")): raise F.RenderFault("forced_test read %d attempt %d id %s" % (F.STATS["reads"], ATTEMPT, CUR.get("id")))
        return out
    C.read_pixels = read_pixels; print("RENDER_FIX_INSTALLED", json.dumps(RFID), "attempt", ATTEMPT, "test_fault", force, flush=True); return F


def delta(cur, last):
    d = {k: round(cur[k] - last.get(k, 0), 4) for k in cur}; last.clear(); last.update(cur); return d


def bench(genv, n=60):
    try:
        ctx = genv.env.sim._render_context_offscreen; w, h, cam, seg = ctx._last; pc = time.perf_counter; r = {"size": [w, h], "n": n}
        for nm, f in (("read_checked_ms", lambda: ORIG["chk"](ctx, w, h, depth=False)), ("read_orig_ms", lambda: ORIG["read"](ctx, w, h, depth=False)), ("read_checked_ms_2", lambda: ORIG["chk"](ctx, w, h, depth=False)),
                      ("read_orig_ms_2", lambda: ORIG["read"](ctx, w, h, depth=False)), ("render_ms", lambda: ctx.render(w, h, cam, seg))):
            t = pc(); [f() for _ in range(n)]; r[nm] = round(1000 * (pc() - t) / n, 4)
        return r
    except Exception as e: return {"error": repr(e)[:200]}  # noqa: BLE001


def finish(rec, F, genv, vpgs):
    """write the counters into the record (called once per trunk / episode, before the unchanged code dumps it)."""
    st = delta(dict(F.STATS), LAST); tm = delta(dict(TIME), TLAST); vs = [v for v in vpgs if isinstance(v, dict) and "depth_retries" in v]
    rec["render_fix"] = dict(RFID, attempt=ATTEMPT, stats=st, stats_process=dict(F.STATS), read_s=tm["read_s"], n_reads_timed=tm["n"])
    rec["frame_health_img"] = {"what": "frame_health_rc.frame_health(rgb) on the newest frame of the 3 policy cameras at every policy call (log only)", "phases": HC.c,
                               "depth": {"n_decide": len(vs), "n_bad_renders": sum(len(v["depth_retries"]) for v in vs), "n_gate_bad_depth": sum(v.get("why") == "bad_depth" for v in vs)}}
    if os.environ.get("RFX_BENCH") == "1" and not BENCH and genv is not None:
        BENCH.update(bench(genv)); rec["render_fix"]["bench"] = dict(BENCH); delta(dict(F.STATS), LAST); delta(dict(TIME), TLAST); print("RFX_BENCH", json.dumps(BENCH), flush=True)
    print("RFX_REC", json.dumps({"id": rec.get("id"), "stats": st, "read_s": tm["read_s"], "health": {k: [v["n_policy_calls"], v["n_bad"]] for k, v in HC.c.items()}, "depth": rec["frame_health_img"]["depth"]}), flush=True)


def requeue_exit(F, outdir):
    line = {"time": time.strftime("%F %T"), "id": CUR.get("id"), "attempt": ATTEMPT, "stats": dict(F.STATS), "host": os.uname().nodename, "shard": os.environ.get("SUP_SHARD") or CUR.get("shard")}
    with open(os.path.join(outdir, "render_requeue.jsonl"), "a") as f: f.write(json.dumps(line) + "\n")
    print("RENDER_REQUEUE", json.dumps(line), flush=True); sys.exit(REQUEUE)


def supervise(script, args, loud_code, marker=None):
    """parent: run the child, again after exit 77, at most RETRY reruns. Returns the exit code for the queue."""
    if marker and os.path.exists(marker): os.remove(marker)
    for i in range(RETRY + 1):
        rc = subprocess.call([sys.executable, "-u", script, "--rfx-child"] + list(args), env=dict(os.environ, RFX_ATTEMPT=str(i)))
        if rc != REQUEUE: return rc if rc >= 0 else 128 - rc
        print("RENDER_REQUEUE_PARENT attempt %d ended with a render fault -> %s" % (i, "rerun" if i < RETRY else "giving up"), flush=True)
    if marker: open(marker, "w").write(time.strftime("%F %T"))
    print("LOUD_STOP code=%d RENDER_FAULT_PERSISTENT: %d attempts of this shard ended with an unrepaired render fault; nothing was recorded for the episode" % (loud_code, RETRY + 1), flush=True); return loud_code
