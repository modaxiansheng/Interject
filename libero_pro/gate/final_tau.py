"""Threshold of the final LIBERO-PRO supervisor (adapter f2_s0 of the transfer experiment).  The rule in words: docs/threshold_rule.md.
Usage: python libero_pro/gate/final_tau.py selftest | run      (run: once, after experiments/transfer has written its result)
The rule replaces item 3 of the transfer experiment's plan ("tau from its own scores on fold 2's 8 left-out tasks by the same rule").  The change was made while 0 of the
12 runs of that experiment were finished and before any result of it existed.
WHY   the old rule takes the best of many thresholds: with exactly no effect it gives a finite tau in 51-55% of simulated worlds (600 worlds, real task / trunk / checkpoint structure), not 5%; the new one in 7-8%.
NEW   1. The decision of the transfer experiment comes first and is unchanged: not justified -> tau = inf.
      2. justified -> tau from the seed-0 scores of all four folds pooled (32 tasks, each scored by the model that did not train on it), tasks resampled, 500 draws, and the bound must hold for all thresholds together:
         bound(t) = value(t) - q95 over draws of max over t of (bootstrap value - value); the t with the largest bound, which must be > 0, else inf.
      3. adapter: f2_s0, as named before.
Same outcomes (repeats 0, 1), weights and margin as experiments/transfer/analyze.py, whose functions are imported.  The old rule's tau is printed beside it, reported only.
LIMITS  tau comes from four models and is applied to one; their margin scales may differ.  The adapters' epoch was chosen on validation trunks of their own training tasks, never on the tasks used here.
Files   input: $INTERJECT_RUNS/transfer/{result.json, FROZEN.txt, data/, runs/f<F>_s0/out.jsonl}; output: $INTERJECT_RUNS/final_tau/final_tau.json.
        Both folders need a FROZEN.txt (lines of sha256sum: hash, path) written before the results exist; run stops if a listed file has changed."""
import json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get("INTERJECT_ROOT") or os.path.dirname(os.path.dirname(H)); RUNS = os.environ.get("INTERJECT_RUNS") or os.path.join(ROOT, "runs")
N = os.path.join(RUNS, "final_tau"); L = os.path.join(RUNS, "transfer"); sys.path[:0] = [os.path.join(ROOT, "experiments", "transfer"), H]
import numpy as np, analyze as AN, lto_common as C  # noqa: E402
INF = float("inf")
same = lambda a, b: a[0] == b[0] and abs(a[1] - b[1]) < 1e-9      # same tau; the bound may differ in the last digits (order of summation)


def both(q, n=500):
    """-> {"pointwise": (tau, bound), "simultaneous": (tau, bound)}"""
    u, ix = np.unique(q.task, return_inverse=True); D = AN.draws(len(u), n); T = [-INF] + sorted(set(q.M[q.M > -INF].tolist())); V = np.stack([np.bincount(ix, q.w * AN.at(q.G, AN.first(q.M > t)), len(u)) for t in T])
    B = D @ V.T; val = V.sum(1); k = int(.05 * n); r = {}
    for nm, b in (("pointwise", np.sort(B, 0)[k]), ("simultaneous", val - np.sort((B - val).max(1))[n - 1 - k])):
        best = (0.0, INF)
        for t, x in zip(T, b):
            if x > best[0] + 1e-12: best = (float(x), t)
        r[nm] = (best[1], best[0])
    return r


def run():
    out = N + "/final_tau.json"
    if os.path.exists(out): raise SystemExit("exists: done once")
    for d, f in ((L, L + "/FROZEN.txt"), (N, N + "/FROZEN.txt")):
        for l in open(f):
            if C.sha(os.path.join(d, l.split()[1])) != l.split()[0]: raise SystemExit("%s differs from %s" % (l.split()[1], f))
    if not os.path.exists(L + "/result.json"): raise SystemExit("the result of the transfer experiment does not exist yet: " + L + "/result.json")
    res = json.load(open(L + "/result.json")); j = [res[k] for k in ("justified",) if k in res] or ([res["primary"]["justified"]] if isinstance(res.get("primary"), dict) and "justified" in res["primary"] else [])
    if not j:
        if res.get("decision") not in (AN.decision(dict(justified=True)), AN.decision(dict(justified=False))): raise SystemExit("cannot read the decision of the transfer experiment")
        j = [res["decision"] == AN.decision(dict(justified=True))]
    b = json.load(open(L + "/data/base_rate.json"))["base"]; F = C.folds(); Q = {}
    for f in C.FOLDS: o = AN.rows_with_flag(L + "/runs/f%d_s0/out.jsonl" % f, L + "/data/f%d/states_out.jsonl" % f); C.guard(o, F[f], "out"); Q[f] = AN.Ep(o, b)
    q = AN.cat([Q[f] for f in C.FOLDS]); assert len(set(q.task)) == 32; new = both(q); old = both(Q[2])["pointwise"]; assert same(old, AN.find_tau(Q[2]))
    r = dict(lto_justified=bool(j[0]), tau=str(new["simultaneous"][0] if j[0] else INF), adapter="f2_s0", pooled=dict((k, [str(v[0]), v[1]]) for k, v in new.items()), old_rule_reported_only=[str(old[0]), old[1]], tasks=32, states=int((q.M > -INF).sum()))
    json.dump(r, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out); print(json.dumps(r, indent=1))


def selftest():
    r = np.random.default_rng(5); fin = {"pointwise": 0, "simultaneous": 0}
    def ep(eff):
        n = 160; q = AN.Ep(); q.ids = [str(i) for i in range(n)]; q.task = np.array(["t%02d" % (i % 32) for i in range(n)]); z = r.random((n, 2)) < .4; q.M = np.where(z, 1., -1.) * (eff > 0) + r.normal(0, .5, (n, 2)); q.G = (r.binomial(2, .4 + eff * z) - r.binomial(2, .4, (n, 2))) / 2; q.w = np.full(n, 1 / n); return q
    for i in range(200):
        q = ep(0.); x = both(q, 200)
        if i < 10: y = AN.find_tau(q, n=200); assert same(x["pointwise"], y), (x, y)
        # brute force of the simultaneous bound on a few worlds, written differently
        if i < 5:
            u = sorted(set(q.task)); D = AN.draws(len(u), 200); T = [-INF] + sorted(set(q.M.ravel().tolist())); per = []
            for t in T:
                v = {k: 0. for k in u}
                for e in range(len(q.ids)):
                    for c in range(2):
                        if q.M[e, c] > t: v[q.task[e]] += q.w[e] * q.G[e, c]; break
                per.append([v[k] for k in u])
            dev = sorted(max(sum(d[a] * p[a] for a in range(len(u))) - sum(p) for p in per) for d in D); bd = [sum(p) - dev[199 - 10] for p in per]; m = max(bd); tau = T[bd.index(m)] if m > 1e-12 else INF
            assert tau == x["simultaneous"][0] and (tau == INF or abs(m - x["simultaneous"][1]) < 1e-9), (tau, m, x)
        for k in fin: fin[k] += x[k][0] < INF
    assert fin["simultaneous"] <= 24 and all(both(ep(.4), 200)["simultaneous"][0] < INF for _ in range(20)); print("no effect, finite of 200:", fin); print("FINAL_TAU_SELFTEST_PASS")


if __name__ == "__main__": {"run": run, "selftest": selftest}[sys.argv[1]]()
