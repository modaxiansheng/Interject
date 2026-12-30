"""Identity check on one card (needs a finished plain run WITHOUT the guard, G_SRC): finished official episodes are run again by the guarded worker (g_worker.py) from the same seed; steps, action digest, success, physics steps, ... must be equal.
Items = every finished episode of the four pad tasks whose pad is Black (the scenes the guard touches) + 3 consecutive episodes of 16 complete units. PASS writes CHECK_PASS.<code hash>.
Started by run_check.sh, which writes SHA256_guard.txt."""
import hashlib, json, os, sys, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H) + "/collect"); import node as N
E = os.environ; O = E["RT_RUNS"] + "/guard_check"; SRC = E.get("G_SRC") or E["RT_RUNS"] + "/plain_unguarded"; R = "%s/%s" % (O, E["RT_NODE_NAME"]); os.makedirs(R, exist_ok=True); LD = N.L + "/logs"; os.makedirs(LD, exist_ok=True)
K = ("seed", "idx", "steps", "success", "digest", "instruction", "phys", "n_calls", "n_render", "rollout_error"); rd = lambda f: [json.loads(l) for l in open(f) if l.endswith("\n") and l.strip()]
items = []
for c in ("clean", "rand"):
    for t in ("place_mouse_pad", "place_fan", "stamp_seal", "move_stapler_pad"):
        col = {int(r["key"].split("|")[2]): ((r.get("info") or {}).get("info") or {}).get("{B}") for r in rd("%s/cache/%s.%s.jsonl" % (SRC, t, c)) if r["ok"]}
        items += [(c, t, r["idx"], 1, "black") for r in rd("%s/results/%s/none/%s.jsonl" % (SRC, c, t)) if col.get(r["seed"]) == "Black"]
items += [(c, t, 7 + 5 * i, 3, "other") for i, (c, t) in enumerate(u.split(".") for u in N.rd(H + "/units_chk.txt").split(","))]
b = N.free_base(40); srv = [N.policy_server(0, b, LD)]; N.wait_ready(srv); q = list(items); run = []; n = bad = nb = 0; fail = []; t0 = time.time(); print("ITEMS", len(items), sum(i[3] for i in items), "episodes", flush=True)
while q or run:
    while q and len(run) < 4:
        it = q.pop(0); c, t, i, k, kind = it; old = rd("%s/results/%s/none/%s.jsonl" % (SRC, c, t)); d = "%s/chk/%s.%s.%d" % (N.L, c, t, i); os.makedirs(d); o = d + "/r.jsonl"; ca = d + "/cache.jsonl"
        open(o, "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in old[:i])); open(ca, "w").write(open("%s/cache/%s.%s.jsonl" % (SRC, t, c)).read())
        cmd = [E["PY_ROBOTWIN"], "-u", H + "/g_worker.py", N.SR + "/closed_loop/cl_vpg_rt.py", "run", "--task", t, "--config", c, "--arm", "none", "--out", o, "--n", "100", "--policy-port", str(b), "--identity", SRC + "/ident_none.json", "--label", "none", "--expert-cache", ca, "--max-episodes", str(k), "--seed0", "100000", "--img-dir", d]
        p = N.spawn(cmd, d + "/log", N.sim_env(0, VPGCL_ALLOW_EVAL="1"), E["ROBOTWIN_ROOT"]); run.append((p, it, old, o, d, time.time())); time.sleep(3)
    for x in list(run):
        p, it, old, o, d, t1 = x
        if p.poll() is None and time.time() - t1 < 900: continue
        run.remove(x); N.stop(p); new = rd(o)[it[2]:]
        if len(new) != it[3]: fail.append(it); print("INCOMPLETE", it, "rc", p.returncode, N.rd(d + "/log")[-600:], flush=True)
        for r in new:
            w = old[r["idx"]]; df = {k: (w[k], r[k]) for k in K if w[k] != r[k]}; n += 1; nb += it[4] == "black"; bad += bool(df); print("EP", it[4], it[0], it[1], "idx", r["idx"], "seed", r["seed"], "steps", r["steps"], "digest", r["digest"], "SAME" if not df else "DIFF %s" % df, "rollout_s %s -> %s" % (w["t_rollout"], r["t_rollout"]), r["render_guard"]["shader_sha"], flush=True)
    time.sleep(1)
N.shutdown(srv); ok = not bad and not fail and nb > 0; print("CHECK", "PASS" if ok else "FAIL", "episodes", n, "with a black pad", nb, "different", bad, "incomplete", fail, "wall_s %d" % (time.time() - t0), flush=True)
if ok: open("%s/CHECK_PASS.%s" % (O, hashlib.sha256(open(O + "/SHA256_guard.txt", "rb").read()).hexdigest()[:12]), "w").write("%s episodes=%d black=%d\n" % (E["RT_NODE_NAME"], n, nb))
sys.exit(0 if ok else 1)
