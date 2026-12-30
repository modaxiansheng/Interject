"""Power of the reading rule of the 5-fold cross-test, by simulation (CPU, no model score).  Engine: power_sim/ (common.py, truth.py, policy.py).
It uses the REAL fold split (folds.json), the REAL validation trunks of every fold (a trunk keeps its
label; trunks of the 8 original tasks by sha256(id) % 4 == 0), episode weights INSIDE each fold (base 0.52), the 185 new trunks as test data of fold 1 only, the real
shared-instruction flags, and the final rule in its order: (a) fewer than 10 of 15 runs of AR or of BR with tau < inf -> undecided; (b) upper task bound < 2 points -> no support;
(c) support if task bound > 0, fold-level t bound > 0, BR gain > 0, difference > 0 without shared-instruction trunks, >= 2 of 3 seeds positive; (d) undecided.
World: trunks resampled within task from the 810 real ones (so fold and validation sizes vary around the real ones); true success per action from the 8-class
truth model; 2 new repeats per action.  Policy with skill q sees the true table of differences with probability |q|, else the table of a random other checkpoint; q of a run
on a task = q0 + st*N(group,task) + sf*N(group,fold) + ss*N(group,fold,seed), a share rho of the fold and seed variances common to the 5 folds.  The three noise levels are
assumptions: the size of training noise has not been measured.
Before the first use: python power_sim/fit_truth.py.   usage: power_cv.py SIMS_PER_SEED [procs]   -> power_cv.json, power_cv.txt in $INTERJECT_RUNS/training_signal/power"""
import sys, os, json, csv, pickle, hashlib
H = os.path.dirname(os.path.abspath(__file__)); S2 = os.path.join(H, "power_sim"); sys.path.insert(0, S2)
import numpy as np
from scipy.special import ndtr
from common import load, weights, WORK
import truth
from policy import BOOT, find_tau
BASE = .52; T4 = 2.7764451051977987
CFG = {"low": (0.1, 0.03, 0.08, 0.0, 0.0), "mid": (0.2, 0.08, 0.15, 0.3, 0.0), "high": (0.35, 0.2, 0.25, 0.5, 0.1)}      # st sf ss rho gap (see above)
QS = {"a02": (0.2, [0.2, 0.3, 0.4, 0.5, 0.6, 0.75]), "a05": (0.5, [0.5, 0.6, 0.7, 0.8, 1.0])}
D = load(); O, m, arm, task, ok, sp, ts, ids, info = [D[k] for k in ("O", "m", "arm", "task", "ok", "sp", "ts", "ids", "info")]
draw = truth.sampler(pickle.load(open(WORK + "/power/fit8.pkl", "rb")), m.shape)
F = json.load(open(H + "/folds.json"))["fold"]; g5 = np.array([F[t] - 1 for t in ts]); hv = np.array([int(hashlib.sha256(i.encode()).hexdigest()[:8], 16) % 4 == 0 for i in ids])
VAL = np.stack([(g5[task] != f) & ((sp == "val") | ((sp == "test_unseen") & hv)) for f in range(5)], 1)      # trunk x fold: validation trunk of that fold
norm = lambda t: " ".join(t.lower().split()).rstrip(".")
def ins(x): l = x["messages"][-1]["content"].split("\n")[0]; a = 'Task instruction given to the policy: "'; assert l.startswith(a) and l.endswith('"'); return norm(l[len(a):-1])
INS = [ins(info[e][0]) for e in range(len(ids))]; SH = np.array([INS[e] in {INS[j] for j in range(len(ids)) if g5[task[j]] != g5[task[e]]} for e in range(len(ids))])      # instruction also in the fold's train / val
PL = [(ts.index("%s:%d" % (r["suite"].split("_")[1], int(r["task"]))), r["official_success"] == "1") for r in csv.DictReader(open(H + "/heldout_jobs.csv"))]
def pool(t, o): q = np.where((task == t) & (ok == o))[0]; return q if len(q) else np.where(task == t)[0]
PP = [pool(*x) for x in PL]; by = [np.where(task == t)[0] for t in range(40)]; T, K_ = m.shape[1:]; take = lambda x, j: np.take_along_axis(x, j[..., None], -1)[..., 0]


def sims(a):
    nz, al, sd, n = a; st, sf, ss, rho, gap = CFG[nz]; qA, QB = QS[al]; rng = np.random.default_rng([sd, list(CFG).index(nz), list(QS).index(al)]); keys = [("A", qA)] + [("B", q) for q in QB]; R = []; nS = np.sqrt
    def score(d, mm, q, z, DON):
        k = len(d); inf = ndtr(z) < np.abs(q)[:, None]; don = rng.integers(0, len(DON), (k, T)); b = np.where(inf[..., None], d * np.sign(q)[:, None, None], DON[don]) + .15 * rng.normal(size=d.shape); b[~mm] = -np.inf; b[..., 0] = -np.inf; j = b.argmax(-1); return take(b, j), j
    for _ in range(n):
        ix = np.concatenate([rng.choice(b, len(b)) for b in by] + [[rng.choice(p) for p in PP]]).astype(int); N0 = len(task); new = np.arange(len(ix)) >= N0; tk = task[ix]; tk[N0:] = [p[0] for p in PL]
        p = np.concatenate([draw(rng)[ix[:N0]], draw(rng)[ix[N0:]]]); mm = m[ix]; oo = ok[ix]; y = rng.binomial(2, p) / 2; d = np.where(mm, p - p[..., :1], 0); dy = np.where(mm, y - y[..., :1], 0); DON = d[:N0][mm[:N0][..., 0]]
        zc = rng.normal(size=mm.shape[:2]); zg = {g: rng.normal(size=mm.shape[:2]) for g in "AB"}; zs = {(g, s): rng.normal(size=mm.shape[:2]) for g in "AB" for s in range(3)}
        eT = {g: st * rng.normal(size=40) for g in "AB"}; eF = {g: sf * (nS(rho) * rng.normal() + nS(1 - rho) * rng.normal(size=5)) for g in "AB"}; eS = {g: ss * (nS(rho) * rng.normal(size=(1, 3)) + nS(1 - rho) * rng.normal(size=(5, 3))) for g in "AB"}
        ev = {k: np.zeros((3, len(ix))) for k in keys}; tr = {k: np.zeros((3, len(ix))) for k in keys}; tau = {k: np.full((5, 3), np.inf) for k in keys}; fo = g5[tk]; w = np.zeros(len(ix)); w2 = np.zeros(len(ix)); sh = SH[ix]; nv = []
        for f in range(5):
            te = np.where(fo == f)[0]; va = np.where(VAL[ix, f] & ~new)[0]; wv = weights(oo[va], BASE); C = BOOT(rng, len(va)); w[te] = weights(oo[te], BASE); t2 = te[~sh[te]]; w2[t2] = weights(oo[t2], BASE); nv.append(len(va))
            for k in keys:
                g, q0 = k
                for s in range(3):
                    z = nS(.3) * zc + nS(.3) * zg[g] + nS(.4) * zs[g, s]; q = np.clip(q0 + eT[g] + eF[g][f] + eS[g][f, s], -1, 1)
                    mg, j = score(d[va], mm[va], np.clip(q + gap, -1, 1)[tk[va]], z[va], DON); t, _ = find_tau(mg, take(dy[va], j), wv, C, 60); tau[k][f, s] = t
                    if t < np.inf: mg, j = score(d[te], mm[te], q[tk[te]], z[te], DON); a_ = mg > t; fi = a_.argmax(1); an = a_.any(1); r = np.arange(len(te)); jj = j[r, fi]; ev[k][s, te] = np.where(an, dy[te, fi, jj], 0); tr[k][s, te] = np.where(an, d[te, fi, jj], 0)
        M = rng.multinomial(40, np.full(40, 1 / 40), 1000); W = M @ np.bincount(tk, w, 40); fa = int((tau["A", qA] < np.inf).sum()); rec = []
        for q0 in QB:
            e = ev["B", q0] - ev["A", qA]; diff = e.mean(0); lo, hi = np.percentile(M @ np.bincount(tk, w * diff, 40) / W, [2.5, 97.5]); fd = np.array([(w * diff)[fo == h].sum() / w[fo == h].sum() for h in range(5)])
            rec.append([float(diff @ w / w.sum()), float(lo), float(hi), float(ev["B", q0].mean(0) @ w / w.sum()), float(tr["A", qA].mean(0) @ w / w.sum()), float(tr["B", q0].mean(0) @ w / w.sum()), int(((e @ w) > 1e-12).sum()), fa, int((tau["B", q0] < np.inf).sum()),
                        float(fd.mean() - T4 * fd.std(ddof=1) / 5 ** .5), float(diff @ w2 / w2.sum())] + [len(ix), int(new.sum())] + nv)
        R.append(rec)
    return nz, al, R


if __name__ == "__main__":
    from multiprocessing import Pool
    n = int(sys.argv[1]); procs = int(sys.argv[2]) if len(sys.argv) > 2 else 12; jobs = [(nz, al, sd, n) for nz in CFG for al in QS for sd in (1, 2, 3)]; out = {}; L = []
    with Pool(procs) as pl:
        for nz, al, R in pl.imap_unordered(sims, jobs): out.setdefault(nz + "_" + al, []).extend(R)
    I = lambda x, X, Y: float(np.interp(x, X, Y)) if x <= X[-1] else float("nan")
    def mde(x, p):
        for i in range(1, len(x)):
            if p[i] >= .8 and p[i - 1] < .8: return "%.1f" % (x[i - 1] + (x[i] - x[i - 1]) * (.8 - p[i - 1]) / (p[i] - p[i - 1]))
        return ">%.1f" % x[-1]
    L.append("real split: validation trunks per fold %s, test trunks per fold (fold 1 with the 185 new) %s, test trunks with a shared instruction per fold (old trunks) %s" % (VAL.sum(0).tolist(), [int((g5[task] == f).sum()) + (185 if f == 0 else 0) for f in range(5)], [int(SH[g5[task] == f].sum()) for f in range(5)]))
    res = {}
    for k in sorted(out, key=lambda k: (k[-3:], ["low", "mid", "high"].index(k[:-4]))):
        X = np.array(out[k]); d, lo, hi, gb, tA, tB, ps, fa, fb, flo, ns = np.moveaxis(X[..., :11], -1, 0); x = 100 * (tB - tA).mean(0); x[0] = 0.; x = np.maximum.accumulate(x)
        und_a = (fa < 10) | (fb < 10); no = ~und_a & (hi < .02); c = dict(task=lo > 0, fold=flo > 0, gain=gb > 0, shared=ns > 0, seeds=ps >= 2); sup = ~und_a & ~no & np.all(list(c.values()), 0); und = ~(sup | no)
        old = (lo > 0) & (hi >= .02) & (gb > 0) & (ps >= 2)      # the task interval alone (rule of the first design on 40 tasks), for comparison
        r = dict(sims=len(X), true_diff_points=[round(float(v), 2) for v in x], gain_AR_points=round(float(100 * tA.mean()), 2), support=sup.mean(0).tolist(), no_support=no.mean(0).tolist(), undecided=und.mean(0).tolist(), undecided_by_tau_rule=und_a.mean(0).tolist(),
                 false_support_at_0=float(sup[:, 0].mean()), false_support_at_0_task_interval_only=float(old[:, 0].mean()), smallest_difference_with_80pct_support=mde(x, sup.mean(0)), with_task_interval_only=mde(x, old.mean(0)),
                 support_at_2_3_5=[round(I(v, x, sup.mean(0)), 3) for v in (2, 3, 5)], no_support_at_2_3_5=[round(I(v, x, no.mean(0)), 3) for v in (2, 3, 5)], runs_tau_below_inf_AR=round(float(fa.mean()), 1), runs_tau_below_inf_BR=[round(float(v), 1) for v in fb.mean(0)],
                 sd_of_estimate_at_0_points=round(float(100 * d[:, 0].std()), 2), mean_validation_trunks_per_fold=[round(float(v), 1) for v in X[:, 0, 13:].mean(0)], support_blocked_only_by={n: round(float((~und_a & ~no & ~v & np.all([u for q, u in c.items() if q != n], 0)).mean(0)[0]), 3) for n, v in c.items()})
        res[k] = r
        L.append("%-9s sims %d AR gain %.1f | true diff 0: support %.3f (task interval only %.3f) no support %.2f undecided %.2f (by the tau rule %.2f) | support / no support at 2, 3, 5 points: %s / %s | smallest difference with 80%% support %s (task interval only %s) | runs with tau<inf AR %.1f BR %s | sd of estimate %.1f"
                 % (k, r["sims"], r["gain_AR_points"], r["false_support_at_0"], r["false_support_at_0_task_interval_only"], r["no_support"][0], r["undecided"][0], r["undecided_by_tau_rule"][0], r["support_at_2_3_5"], r["no_support_at_2_3_5"], r["smallest_difference_with_80pct_support"], r["with_task_interval_only"], r["runs_tau_below_inf_AR"], r["runs_tau_below_inf_BR"], r["sd_of_estimate_at_0_points"]))
        L.append("          true diff %s support %s undecided-by-tau %s" % (r["true_diff_points"], [round(v, 2) for v in r["support"]], [round(v, 2) for v in r["undecided_by_tau_rule"]]))
    json.dump(res, open(WORK + "/power/power_cv.json", "w"), indent=1); open(WORK + "/power/power_cv.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L)); print("POWER_CV_OK")
