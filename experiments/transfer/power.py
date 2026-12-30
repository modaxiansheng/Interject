"""NOTE  Kept as the record of the power table in PROTOCOL.md.  It was written for analyze.py before the review added the two perturbation families of state-blind rules; with the released
analyze.py it stops with "'Ep' object has no attribute 'pert'".
Approximate power of the deciding rule (analyze.primary), CPU.  power.py run_ SIMS_PER_SKILL PROCS  -> logs/power.txt.   Uses stored branch OUTCOMES of the 32 training tasks only; no model score.
World: trunks resampled within task; true success of an action ~ Beta(k + .5, n - k + .5) from all its repeats; two new repeats drawn.  Model: with probability q (skill) a state's margins follow its
true success differences, otherwise those of a random other state (so action-type averages are always known), + 0.15 noise; q varies by task (sd 0.2); 60% of the state-level luck is common to the 3 seeds.
These noise levels are ASSUMPTIONS (the "mid" setting of ../training_signal/power_cv.py); real training noise has not been measured."""
import json, os, sys
import numpy as np
import analyze as A, lto_common as C
from scipy.special import ndtr
BASE = json.load(open(C.H + "/data/base_rate.json"))["base"]; X = {}; NS = 7


def load():
    for f in C.FOLDS:
        by = {}
        for x in C.read(C.H + "/data/f%d/states_out.jsonl" % f): by.setdefault(x["meta"]["id"], []).append(x)
        ids = sorted(by); n = len(ids); k = np.zeros((n, 3, NS)); m = np.zeros((n, 3, NS)); ty = np.full((n, 3, NS), -1); tr = np.full((n, 3), -1); st = np.full((n, 3), -1)
        for e, i in enumerate(ids):
            for c, x in enumerate(sorted(by[i], key=lambda x: x["meta"]["ck"])):
                tr[e, c] = x["meta"]["trigger"] == "stall"; st[e, c] = "(looks stalled)" in x["messages"][-1]["content"]
                for a, y in enumerate(x["actions"]): m[e, c, a] = y["n_all"]; k[e, c, a] = round(y["p_all"] * y["n_all"]); ty[e, c, a] = A.ACTS.index(json.loads(y["text"])["action"])
        X[f] = dict(k=k, m=m, ty=ty, tr=tr, st=st, ok=np.array([by[i][0]["meta"]["official_success"] for i in ids]), task=np.array([by[i][0]["meta"]["task_key"] for i in ids]))


def sim(a):
    q0, sd = a; r = np.random.default_rng([sd, int(100 * q0)]); O = {}; TG = {}
    for f in C.FOLDS:
        x = X[f]; ix = np.concatenate([r.choice(np.where(x["task"] == t)[0], (x["task"] == t).sum()) for t in np.unique(x["task"])]); k, m, ty = x["k"][ix], x["m"][ix], x["ty"][ix]; h = m > 0; n = len(ix)
        p = np.where(h, r.beta(k + .5, m - k + .5), 0); y = r.binomial(2, p) / 2; d = p - p[..., :1]; g = y - y[..., :1]; h[..., 0] = False; full = d[h.sum(-1) >= NS - 1]; zc = r.normal(size=(n, 3)); tq = {t: r.normal() * .2 for t in np.unique(x["task"])}; B = np.full((n, 3, 5), np.nan)
        with np.errstate(all="ignore"):
            import warnings; warnings.simplefilter("ignore")
            for a_ in range(5): B[..., a_] = np.nanmean(np.where(ty == a_, g, np.nan), -1)
        for s in C.SEEDS:
            q = np.clip(q0 + np.array([tq[t] for t in x["task"][ix]]), 0, 1)[:, None] if q0 > 0 else 0.; inf = ndtr(np.sqrt(.6) * zc + np.sqrt(.4) * r.normal(size=(n, 3))) < q
            mg = np.where(inf[..., None], d, full[r.integers(len(full), size=(n, 3))]) + .15 * r.normal(size=d.shape); mg = np.where(h, mg, -np.inf); j = mg.argmax(-1); tk = lambda v: np.take_along_axis(v, j[..., None], -1)[..., 0]
            e = A.Ep(); e.ids = ["%d|%d" % (f, i) for i in range(n)]; e.M = tk(mg); e.G = tk(g); e.B = B; e.trig = x["tr"][ix]; e.stall = x["st"][ix]; e.ok = x["ok"][ix]; e.task = x["task"][ix]; e.PC = y[..., 0]; O[f, s] = e.setw(BASE); TG[f, s] = tk(d)
    P = A.primary(O, 500); true = np.mean([sum(float((O[f, s].w * A.at(TG[f, s], A.gain(O[f, s], P["taus"][f, s])[1])).sum()) for f in C.FOLDS) / 4 for s in C.SEEDS])
    return q0, true, P["gain"][0], P["gain"][1] > 0, P["justified"], P["bar"], sum(t == A.INF for t in P["taus"].values())


if __name__ == "__main__":
    from multiprocessing import Pool
    n = int(sys.argv[2]); load(); L = []
    with Pool(int(sys.argv[3])) as pl: R = np.array(pl.map(sim, [(q, s) for q in (0, .2, .3, .4, .5, .6, .8, 1.) for s in range(n)], chunksize=2), float)
    for q in sorted(set(R[:, 0])): x = R[R[:, 0] == q]; L.append("skill %.1f sims %d | true pooled gain %+.1f points | estimate %+.1f (sd %.1f) | lower bound > 0: %.2f | JUSTIFIED %.2f | bar %.1f | tau=inf %.1f of 12" % (q, len(x), 100 * x[:, 1].mean(), 100 * x[:, 2].mean(), 100 * x[:, 2].std(), x[:, 3].mean(), x[:, 4].mean(), 100 * x[:, 5].mean(), x[:, 6].mean()))
    open(C.H + "/logs/power.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L)); print("POWER_OK")
