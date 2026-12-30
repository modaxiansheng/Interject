"""How often does an intervention help and how often does it hurt?  Statistics on stored branches only; nothing is trained.  The rules below were written down before the results were seen.
Usage: python experiments/when_to_interrupt/effects.py <output folder> [LP] [RC] [RT]          default: LP
Input:  LP (LIBERO-PRO)   $INTERJECT_DATA/{gen_vis2,gen_visr}/out_*.jsonl and $INTERJECT_DATA/split_v1.json
        RC (RoboCasa365)  $INTERJECT_DATA/robocasa365/gen_vpg/out_*.jsonl          RT (RoboTwin 2.0)  $INTERJECT_DATA/robotwin/gen_vpg/out_*.jsonl
Output: <output folder>/exp1_states.jsonl (one line per checkpoint), exp1_summary.json, and the table on stdout.
- Success = success_in_cap.  Only repeats j = 0, 1 of every action.  Every candidate text counts as one action.  A vpregrasp that was not really executed is no action
  (LP, RC, RT: executed is not true; RC: copied_from_cont; RT: exec_skipped).
- better / worse / same: sign of (mean success of the two repeats) - (mean of the two continue repeats).  "1v1" compares single runs: action j0 with continue j1 and the other way round;
  its noise reference is continue j0 against continue j1.
- Stall trigger: checkpoint.trigger == "stall"; all others are "grid" (fixed intervals).
- Gain of the best action ("cross"): one repeat chooses the best of all actions, continue included (ties: continue first, else the mean of the tied actions); the other repeat measures
  chosen - continue; mean of both directions.  "naive" takes the best two-repeat mean and is too high.
- Weights: every trunk by the natural share of successes and failures.  LP: successful trunks share 0.5888 (plain policy, full evaluation), failed ones 0.4112.  RC: successful trunks were
  kept with probability succ_keep = 0.34, so their weight is 1 / 0.34.  RT: trunks with a checkpoint / branched trunks, separately for successes and failures.  Unweighted results are printed too.
- Intervals: 95%, 2000 bootstrap draws of the tasks."""
import argparse, json, glob, collections, os, random, hashlib
ap = argparse.ArgumentParser(description="Effect of every intervention against continue, from stored branches."); ap.add_argument("out", help="output folder"); ap.add_argument("bench", nargs="*", help="LP (default), RC, RT")
o = ap.parse_args(); OUT = o.out; BENCH = o.bench or ["LP"]
if not set(BENCH) <= {"LP", "RC", "RT"}: ap.error("bench must be LP, RC or RT")
C = (os.environ.get("INTERJECT_DATA") or os.path.join(os.environ.get("INTERJECT_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")) + "/"
os.makedirs(OUT, exist_ok=True)
def rd(p):
    R = {}; dup = 0
    for f in sorted(glob.glob(C + p)):
        for l in open(f):
            if l.endswith("\n"):
                r = json.loads(l)
                if r.get("error"): continue
                if r["id"] in R: dup += 1
                R.setdefault(r["id"], r)
    return list(R.values()), dup
SJ = json.load(open(C + "split_v1.json")) if "LP" in BENCH else {"hold": []}; HOLD = set(SJ["hold"])      # only LIBERO-PRO has this split file
val = lambda i: int(hashlib.sha256(i.encode()).hexdigest()[:8], 16) % 4 == 0
def lp_task(r): return r["suite"].split("_")[1] + ":" + str(r["task"])
def load(b):
    if b == "LP":
        R, d = rd("gen_vis[2r]/out_*.jsonl"); X = [r for r in R if r.get("branches")]; ok = lambda r: bool(r["trunk_success_in_cap"])
        ns = sum(map(ok, X)); W = {True: .5888 / ns, False: .4112 / (len(X) - ns)}
        sp = lambda r: "heldout" if lp_task(r) in HOLD else (SJ["split"].get(r["id"]) or ("val" if val(r["id"]) else "train"))
        ex = lambda b: (b.get("vpg") or {}).get("executed") is True
        return X, d, ok, W, sp, lp_task, ex
    if b == "RC":
        R, d = rd("robocasa365/gen_vpg/out_*.jsonl"); X = [r for r in R if r.get("branches")]
        ex = lambda b: (b.get("vpg") or {}).get("executed") is True and not b.get("copied_from_cont")
        return X, d, lambda r: bool(r["trunk_success_in_cap"]), {True: 1 / .34, False: 1.}, lambda r: "val" if val(r["id"]) else "train", lambda r: r["task_name"], ex
    R, d = rd("robotwin/gen_vpg/out_*.jsonl"); ok = lambda r: bool(r["trunk_success"]); X = [r for r in R if r.get("branches")]
    A = collections.Counter(ok(r) for r in R if "trunk_success" in r and (r.get("n_ck_candidates") or 0) > 0); B = collections.Counter(map(ok, X))
    ex = lambda b: (b.get("vpg") or {}).get("executed") is True and not b.get("exec_skipped")
    return X, d, ok, {k: A[k] / B[k] if B[k] else 0 for k in (True, False)}, lambda r: "val" if val(r["id"]) else "train", lambda r: r["task"], ex
def states(b):
    X, d, ok, W, sp, tk, ex = load(b); S = []; bad = 0
    for r in X:
        by = collections.defaultdict(dict)
        for x in r["branches"]:
            if x.get("j") in (0, 1) and not x.get("skipped") and (x["arm"] != "vpregrasp" or ex(x)): by[(x["ck"], x["arm"], x["ci"])][x["j"]] = int(bool(x["success_in_cap"]))
        for c in r["checkpoints"]:
            a = {k[1:]: (v[0], v[1]) for k, v in by.items() if k[0] == c["step"] and len(v) == 2}
            if ("cont", 0) not in a: bad += 1; continue
            S.append(dict(bench=b, id=r["id"], task=tk(r), split=sp(r), ck=c["step"], trig=c["trigger"], stalled=c.get("stalled"), trunk_ok=ok(r), w=W[ok(r)], abandoned=bool(r.get("abandoned_after_ck")), acts={"%s#%d" % k: v for k, v in a.items()}))
    return S, dict(bench=b, trunks=len(X), dup_ids=d, trunk_ok=sum(map(ok, X)), weights={str(k): v for k, v in W.items()}, states=len(S), no_continue=bad, abandoned=sum(bool(r.get("abandoned_after_ck")) for r in X))
def feats(s):
    c0, c1 = s["acts"]["cont#0"]; F = {"cont_rate": (c0 + c1) / 2, "cont_any": float(c0 or c1), "cont_both": float(c0 and c1), "cont_disagree": float(c0 != c1)}
    alt = {k: v for k, v in s["acts"].items() if not k.startswith("cont")}; g = collections.defaultdict(list)
    for k, v in alt.items(): g[k.split("#")[0]].append(v); g["ANY(avg)"].append(v)
    for a, L in g.items():
        df = [(x + y - c0 - c1) / 2 for x, y in L]; n = len(L)
        F[a + "|diff"] = sum(df) / n; F[a + "|better"] = sum(x > 0 for x in df) / n; F[a + "|worse"] = sum(x < 0 for x in df) / n; F[a + "|same"] = sum(x == 0 for x in df) / n
        F[a + "|flip_up1"] = sum((x > c1) + (y > c0) for x, y in L) / (2 * n); F[a + "|flip_dn1"] = sum((x < c1) + (y < c0) for x, y in L) / (2 * n)
    F["noise|flip1"] = float(c0 != c1) / 2
    G = []
    for i in (0, 1):
        m = max(v[i] for v in s["acts"].values()); top = [v for v in s["acts"].values() if v[i] == m]
        G.append(0. if s["acts"]["cont#0"][i] == m else sum(v[1 - i] for v in top) / len(top) - s["acts"]["cont#0"][1 - i])
    F["best_gain_cross"] = sum(G) / 2; F["best_gain_naive"] = max((v[0] + v[1]) / 2 for v in s["acts"].values()) - F["cont_rate"]
    return F
def summ(S, weighted=True, nb=2000):
    if not S: return {"n": 0}
    T = collections.defaultdict(list)
    for s in S: T[s["task"]].append((s["w"] if weighted else 1., feats(s)))
    keys = sorted({k for t in T.values() for _, f in t for k in f}); ts = sorted(T)
    P = {t: {k: (sum(w * f[k] for w, f in T[t] if k in f), sum(w for w, f in T[t] if k in f)) for k in keys} for t in ts}; rng = random.Random(0); bo = {k: [] for k in keys}
    for _ in range(nb):
        q = collections.Counter(rng.choices(ts, k=len(ts)))
        for k in keys:
            d = sum(n * P[t][k][1] for t, n in q.items())
            if d: bo[k].append(sum(n * P[t][k][0] for t, n in q.items()) / d)
    o = {"n": len(S), "tasks": len(ts), "trunks": len({s["id"] for s in S})}
    for k in keys:
        v = sorted(bo[k]); d = sum(P[t][k][1] for t in ts); o[k] = [round(sum(P[t][k][0] for t in ts) / d, 4), round(v[int(.025 * len(v))], 4), round(v[int(.975 * len(v)) - 1], 4), sum(k in f for t in ts for _, f in T[t])]
    return o
res = {}
with open(OUT + "/exp1_states.jsonl", "w") as fo:
    for b in BENCH:
        S, meta = states(b); [fo.write(json.dumps(s) + "\n") for s in S]; res[b] = {"meta": meta}
        for sp in ["all"] + sorted({s["split"] for s in S}):
            for tr in ("all", "stall", "grid"):
                Q = [s for s in S if (sp == "all" or s["split"] == sp) and (tr == "all" or s["trig"] == tr)]; res[b][sp + "/" + tr] = summ(Q)
                if sp == "all": res[b][sp + "/" + tr + "/unweighted"] = summ(Q, False, 500)
json.dump(res, open(OUT + "/exp1_summary.json", "w"), indent=1)
for b in res:
    print("\n#####", b, res[b]["meta"])
    for k, o in res[b].items():
        if k == "meta" or not o.get("n"): continue
        print("--", k, "n", o["n"], "tasks", o["tasks"]); f = lambda x: "%.3f[%.3f,%.3f]" % tuple(o[x][:3]) if x in o else "-"
        print("   cont_rate", f("cont_rate"), "any", f("cont_any"), "disagree", f("cont_disagree"), "| best gain cross", f("best_gain_cross"), "naive %.3f" % o["best_gain_naive"][0])
        if "unweighted" in k: continue
        for a in ("ANY(avg)", "retry", "rephrase", "subgoal", "vpregrasp"):
            if a + "|diff" in o: print("   %-10s n%-5d diff %s better %.3f worse %.3f same %.3f | 1v1 up %.3f dn %.3f noise %.3f" % (a, o[a + "|diff"][3], f(a + "|diff"), o[a + "|better"][0], o[a + "|worse"][0], o[a + "|same"][0], o[a + "|flip_up1"][0], o[a + "|flip_dn1"][0], o["noise|flip1"][0]))
