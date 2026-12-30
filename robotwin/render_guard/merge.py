"""merge.py : read-only merge of the RoboTwin 2.0 official plain baseline (LingBot-VLA, 50 tasks x {clean, rand} x 100 episodes) from two places. No source file is changed.
Only needed if a plain run without the guard stopped at a hang and the remaining units were finished by g_node.py with G_SEED=1; a plain run made with the guard from the start needs no merge.
  official  G_SRC (default $RT_RUNS/plain_unguarded)   units finished by the worker with SAPIEN's installed "rt" shader
  fix       MERGE_FIX (default $RT_RUNS/plain_fix)     units of units11.txt: complete copy of the official rows made before the hang, then new rows by the same worker with the guarded shader
Both have the same plain identity (ident_none.json, ident_sha in every row). Rows made with the guard carry row["render_guard"]; index.csv has it as guard = 1.
Writes to MERGE_OUT (default $RT_RUNS/merged): plain/ (a plain root in the runner's own layout: links to the sources, usable as GX_PLAIN and RULE_PLAIN_ROOT), index.csv, summary.csv, summary.json,
guard_rows.csv, checks.json, SHA256_sources.txt. Stops without writing if any check fails.   --partial: only print the state."""
import csv, glob, hashlib, json, math, os, sys
E = os.environ; H = os.path.dirname(os.path.abspath(__file__)); M = E.get("MERGE_OUT") or E["RT_RUNS"] + "/merged"; OFF = E.get("G_SRC") or E["RT_RUNS"] + "/plain_unguarded"; FIX = E.get("MERGE_FIX") or E["RT_RUNS"] + "/plain_fix"
U11 = [tuple(u.split(".")) for u in open(H + "/units11.txt").read().strip().split(",")]; partial = "--partial" in sys.argv; bad = []; warn = []
raw = lambda f: [l for l in open(f, encoding="utf-8") if l.endswith("\n") and l.strip()] if os.path.exists(f) else []
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
K = ("seed", "idx", "steps", "success", "digest", "instruction", "phys", "n_calls", "n_render", "rollout_error", "ident_sha")


def wilson(k, n, z=1.959963984540054):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return c - h, c + h


idn = json.load(open(OFF + "/ident_none.json"))
if idn != json.load(open(FIX + "/ident_none.json")): bad.append("identity files differ")
units = sorted((c, os.path.basename(f)[:-6]) for c in ("clean", "rand") for f in glob.glob("%s/results/%s/none/*.jsonl" % (OFF, c)))
if len(units) != 100 or len({t for _, t in units}) != 50: bad.append("units %d" % len(units))
idx = []; src = {}; tab = {}; prefix = {}; over = {}
for c, t in units:
    r = "%s/none/%s.jsonl" % (c, t); fx = (c, t) in U11; root = FIX if fx else OFF; f = root + "/results/" + r; L = raw(f); R = [json.loads(l) for l in L]; u = "%s.%s" % (c, t); src[u] = root
    if not os.path.exists("%s/done/none.%s.json" % (root, u)): bad.append(u + " has no done mark")
    if len(R) != 100 or [x["idx"] for x in R] != list(range(len(R))): bad.append("%s rows %d or idx order" % (u, len(R)))
    # official seed rule: seeds from 100000 upwards, a seed is used exactly if the expert check passed
    ca = {}
    for l in raw("%s/cache/%s.%s.jsonl" % (root, t, c)): x = json.loads(l); ca[int(x["key"].split("|")[2])] = x["ok"]
    want = []; s = 100000
    while len(want) < len(R) and s in ca:
        if ca[s]: want.append(s)
        s += 1
    if [x["seed"] for x in R] != want: bad.append(u + " seeds are not the first seeds that pass the expert check")
    for x in R:
        g = x.get("render_guard"); idx.append([t, c, x["idx"], x["seed"], int(x["success"]), x["steps"], x["digest"], "fix" if fx else "official", int(g is not None), g["shader_sha"] if g else "19f4f8cdd31ce35f", x["ident_sha"], x["time"]])
        if x["ident_sha"] != idn["ident_sha"] or x["identity"] != idn: bad.append("%s idx %d identity" % (u, x["idx"]))
        if x["rollout_error"] or x["arm"] != "none" or x["n_interv"] or x["cap"] < x["steps"] or (not x["success"] and x["steps"] != x["cap"]): bad.append("%s idx %d rollout_error %r steps %d cap %d success %s" % (u, x["idx"], x["rollout_error"], x["steps"], x["cap"], x["success"]))
        if g is not None and not fx: bad.append(u + " guard in an official file")
    if fx:
        n0 = next((i for i, x in enumerate(R) if "render_guard" in x), len(R)); O = raw(OFF + "/results/" + r)
        if any("render_guard" not in x for x in R[n0:]): bad.append(u + " unguarded row after the resume")
        if L[:n0] != O[:n0] or len(O) < n0: bad.append(u + " copied rows differ from the official file")
        prefix[u] = n0; ov = [(json.loads(a), b) for a, b in zip(O[n0:], R[n0:])]; df = [b["seed"] for a, b in ov if any(a[k] != b[k] for k in K)]; over[u] = [len(ov), df]
        if df: bad.append("%s official and guarded rows differ at seeds %s" % (u, df))
    tab[(t, c)] = (sum(x["success"] for x in R), len(R), sum("render_guard" in x for x in R))
S = lambda sel: tuple(map(sum, zip(*[v for k, v in tab.items() if sel(k)])))
tot = {"clean": S(lambda k: k[1] == "clean"), "rand": S(lambda k: k[1] == "rand"), "all": S(lambda k: True)}
out = {n: dict(success=k, episodes=n_, rate=round(k / n_, 6), wilson95=[round(x, 6) for x in wilson(k, n_)], guarded_rows=g) for n, (k, n_, g) in tot.items()}
chk = dict(units=len(units), rows=len(idx), copied_rows_identical_to_official=prefix, rows_made_by_both=over, problems=bad)
print(json.dumps(out)); print(json.dumps({k: v for k, v in chk.items() if k != "problems"})); print("problems", len(bad), bad[:12])
if partial or bad: sys.exit(1 if bad else 0)
P = M + "/plain"
for c, t in units:
    u = "%s.%s" % (c, t); a = src[u]
    for x in ("results/%s/none/%s.jsonl" % (c, t), "cache/%s.%s.jsonl" % (t, c), "done/none.%s.json" % u):
        d = P + "/" + x; os.makedirs(os.path.dirname(d), exist_ok=True)
        if os.path.islink(d): os.unlink(d)
        os.symlink(os.path.relpath(a + "/" + x, os.path.dirname(d)), d)
open(P + "/ident_none.json", "w").write(open(OFF + "/ident_none.json").read())
def wr(f, h, rows):
    with open(M + "/" + f, "w", newline="") as o: w = csv.writer(o); w.writerow(h); w.writerows(rows)
hd = ["task", "config", "idx", "seed", "success", "steps", "digest", "source", "guard", "rt_shader_sha", "ident_sha", "time"]; wr("index.csv", hd, idx); wr("guard_rows.csv", hd, [r for r in idx if r[8]])
rows = []
for t in sorted({t for t, _ in tab}):
    for c in ("clean", "rand", "both"):
        k, n, g = tab[(t, c)] if c != "both" else tuple(a + b for a, b in zip(tab[(t, "clean")], tab[(t, "rand")])); lo, hi = wilson(k, n); rows.append([t, c, k, n, round(k / n, 4), round(lo, 4), round(hi, 4), g])
for c in ("clean", "rand", "all"): k, n, g = tot[c]; lo, hi = wilson(k, n); rows.append(["TOTAL", c, k, n, round(k / n, 6), round(lo, 6), round(hi, 6), g])
wr("summary.csv", ["task", "config", "success", "episodes", "rate", "wilson95_lo", "wilson95_hi", "rows_with_guard"], rows)
gd = next(json.loads(l)["render_guard"] for l in raw("%s/results/%s/none/%s.jsonl" % ((FIX,) + U11[0])) if '"render_guard"' in l)
json.dump(dict(total=out, plain_identity=idn, identities={"official": dict(rows=sum(not r[8] for r in idx), rt_shader_sha="19f4f8cdd31ce35f", worker="cl_vpg_rt.py"), "guard": dict(rows=sum(r[8] for r in idx), worker="the same cl_vpg_rt.py started through g_worker.py", render_guard=gd)}, note="Wilson intervals treat episodes as independent; tasks are fixed"), open(M + "/summary.json", "w"), indent=1)
json.dump(chk, open(M + "/checks.json", "w"), indent=1)
open(M + "/SHA256_sources.txt", "w").write("".join("%s  %s\n" % (sha("%s/%s" % (src[u], x)), os.path.relpath("%s/%s" % (src[u], x), M)) for u in src for c, t in [u.split(".")] for x in ("results/%s/none/%s.jsonl" % (c, t), "cache/%s.%s.jsonl" % (t, c))))
print("WRITTEN")
