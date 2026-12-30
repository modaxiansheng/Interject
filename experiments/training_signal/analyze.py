"""Training-signal experiment, analysis: 5-fold cross-test over the 40 base tasks.  Fixed before any full training and before any trained adapter was scored on a test state (PROTOCOL.md).
analyze.py selftest | analyze.py run <runs dir> <out.json>          (run: once, on all 51 finished runs; refuses otherwise)
Working directory: $INTERJECT_RUNS/training_signal (data/, FROZEN.txt, HELDOUT.txt).
Groups: AR = one action per state with outcome labels; BR = two actions of the same state, contrastive loss; BRo = the data of BR with the loss of AR; C, D = all data (fold 1 only).
The first part of this file is the analysis of the first design, which had fold 1 only (8 held-out tasks): analyse(), verdict_first_design().  It also supplies the validation metric
during training, tau, and the fold-by-fold results.  The second part, from pooled() on, is the 5-fold analysis.
Per run: tau* from ALL validation states of its own fold by the calibrate.py rule (candidates -inf and every margin; largest trunk-bootstrap 5% bound; must be > 0, else inf).
GAIN at tau*: per episode success(chosen) - success(continue) at the first checkpoint whose top margin is above tau (one intervention per episode), 0 if none; success = repeats j=0,1.
POOLED (pooled()): each of the 40 tasks is scored by the 3 models (seeds) of the fold that did not train on it; a group's episode value = mean of its 3 seeds.
  Weights: calibrate.py inside each fold with base 0.52 (the fold's successful test trunks share 0.52, its failed ones 0.48; fold 1 = 61 old + 185 new trunks together).
  So every fold weighs 1 and the pooled gain = mean of the 5 fold gains; fold sizes do not enter.
  Task interval: 2000 draws of the 40 TASKS with replacement (not folds, trunks or states), tau fixed, same draws for all groups, percentiles 2.5 / 97.5.
  Fold-level interval: d_f = BR - AR of fold f (seed mean, weights above); mean(d) -/+ t(0.975, 4) * SD(d) / sqrt(5), t = 2.7764, SD with n - 1.  Its centre equals the pooled difference.
PRIMARY  BR - AR at tau*, reading fixed in verdict(): support / no support / undecided.  SECONDARY, never in the verdict: BRo - AR, BR - BRo (higher / lower / not resolved by the task interval);
  each fold alone and fold 1 with the analysis and rule of the first design (incl. D - C); tasks and seeds resampled together; pairwise balanced accuracy "continue or this intervention"
  against always-continue (0.5); gain at tau = 0; intervention and harm rates.
SENSITIVITY (pooled): outcomes from all repeats; base weight 0.5888; without test trunks whose instruction also occurs in their fold's train / val states; without the 185 new trunks."""
import collections, json, math, os, random, sys
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get("INTERJECT_ROOT") or os.path.dirname(os.path.dirname(H)); RUNS = os.environ.get("INTERJECT_RUNS") or os.path.join(ROOT, "runs"); WORK = os.path.join(RUNS, "training_signal")
sys.path.insert(0, os.path.join(ROOT, "libero_pro", "gate"))
import numpy as np, uni_gate  # noqa: E402
if "pregrasp" not in uni_gate.ALLOWED: uni_gate.ALLOWED = uni_gate.ALLOWED + ("pregrasp",)
import calibrate as CAL  # noqa: E402
INF = float("inf"); BASE = 0.52; RATES = (.05, .1, .2, .3, .5, 1.0); NB = 2000


def load(f, key="p"):
    R = [json.loads(l) for l in open(f) if l.endswith("\n")]
    for r in R:
        for a in r["actions"]: a["p"] = a[key]
    return R


def find_tau(X, n=500):
    """The selection loop of calibrate.main (that function only prints).  calibrate.ci redraws the same 500 trunk samples for every tau (seed 0),
    so the draws are made once here; selftest compares the result with calibrate.main."""
    by = {}
    for x in X: by.setdefault(x[0], []).append(x)
    k = list(by); rng = random.Random(0); C = np.stack([np.bincount(rng.choices(range(len(k)), k=len(k)), minlength=len(k)) for _ in range(n)]).astype(float); best = (0.0, INF)
    for t in [-INF] + sorted({x[2] for x in X if x[2] > -INF}):
        lo = float(np.sort(C @ np.array([CAL.value(by[i], t) for i in k]))[int(.05 * n)])
        if lo > best[0] + 1e-12: best = (lo, t)
    return best[1], best[0]


def accuracy(R):
    h = []; hd = []
    for r in R:
        s = [x - y for x, y in zip(r["la"], r["lb"])]; p = [a["p"] for a in r["actions"]]; j = max(range(len(s)), key=lambda i: (s[i], -i)); h.append(p[j] == max(p))
        if min(p) != max(p): hd.append(p[j] == max(p))
    return sum(h) / len(h), (sum(hd) / len(hd) if hd else None), len(h), len(hd)


def val_metrics(f):
    R = load(f); X = CAL.prep(R, BASE, "reward"); a = accuracy(R); return dict(n=len(R), gain_tau0=CAL.value(X, 0.0), gain_always=CAL.value(X, -INF), top1=a[0], top1_differing=a[1])


class Run:
    """Held-out scores of one run, as arrays per episode and per (state, action) item."""
    def __init__(self, R, base=BASE):
        self.R = R; X = CAL.prep(R, base, "reward"); task = {r["meta"]["id"]: r["meta"]["task_key"] for r in R}; by = collections.defaultdict(list)
        for x in X: by[x[0]].append(x)
        self.ids = sorted(by); self.w = np.array([by[i][0][1] for i in self.ids]); self.task = [task[i] for i in self.ids]; self.tr = [sorted(by[i], key=lambda x: x[7]) for i in self.ids]
        self.im, self.iy, self.it = [], [], []
        for r in R:
            s = [x - y for x, y in zip(r["la"], r["lb"])]; c = next(i for i, a in enumerate(r["actions"]) if json.loads(a["text"])["action"] == "continue")
            for i, a in enumerate(r["actions"]):
                if i != c: self.im.append(s[i] - s[c]); self.iy.append(a["p"] > r["actions"][c]["p"]); self.it.append(r["meta"]["task_key"])
        self.im = np.array(self.im); self.iy = np.array(self.iy); self.top = np.array([max(x[2] for x in t) for t in self.tr])

    def act(self, tau):
        """per episode: gain, intervened?"""
        g = np.zeros(len(self.ids)); a = np.zeros(len(self.ids))
        for k, t in enumerate(self.tr):
            for x in t:
                if x[2] > tau: g[k] = x[3]; a[k] = 1; break
        return g, a

    def tau_for_rate(self, r):
        """Smallest threshold whose weighted share of episodes with an intervention is <= r."""
        if r >= 1: return -INF
        o = np.argsort(-self.top, kind="stable"); cum = 0.0; tot = self.w.sum(); t = INF
        for k in range(len(o)):
            cum += self.w[o[k]]
            if cum / tot > r + 1e-12: return self.top[o[k]]
        return -INF


def auc(m, y, w=None):
    """P(margin of a better item > margin of a not-better item), ties 1/2, optional item multiplicities."""
    w = np.ones(len(m)) if w is None else w; o = np.argsort(m, kind="stable"); m, y, w = m[o], y[o], w[o]; P = (w * y).sum(); N = (w * ~y).sum()
    if P == 0 or N == 0: return float("nan")
    _, inv = np.unique(m, return_inverse=True); ng = np.bincount(inv, w * ~y); pg = np.bincount(inv, w * y); return float((pg * (np.cumsum(ng) - ng / 2)).sum() / (P * N))


def analyse(runs, val, base=BASE, tau=None, nb=NB):
    """runs / val: {(group, seed): score rows}.  Returns the result dict."""
    Q = {k: Run(R, base) for k, R in runs.items()}; k0 = next(iter(Q)); ts = sorted(set(Q[k0].task))
    for k, q in Q.items():
        if (q.ids, q.task) != (Q[k0].ids, Q[k0].task): raise SystemExit("runs were not scored on the same held-out states: %s" % (k,))
    rng = np.random.default_rng(0); M = np.stack([np.bincount(rng.integers(0, len(ts), len(ts)), minlength=len(ts)) for _ in range(nb)]).astype(float)
    M = np.vstack([np.ones(len(ts)), M])      # row 0 = the real sample
    ti = {t: i for i, t in enumerate(ts)}; E = np.array([ti[t] for t in Q[k0].task]); O = {}; taus = {}
    def ratio(num, den):      # per-episode numerators / denominators -> value for every draw
        d = M @ np.bincount(E, den, len(ts)); n = M @ np.bincount(E, num, len(ts)); return np.divide(n, d, out=np.zeros_like(n), where=d > 0)
    for k, q in Q.items():
        t = taus[k] = find_tau(CAL.prep(val[k], base, "reward"))[0] if tau is None else tau[k]; o = O[k] = {}; IT = np.array([ti[x] for x in q.it])
        for nm, u in [("tau*", t), ("tau0", 0.0)] + [("rate%g" % r, q.tau_for_rate(r)) for r in RATES]:
            g, a = q.act(u); o["gain@" + nm] = ratio(q.w * g, q.w); o["rate@" + nm] = ratio(q.w * a, q.w); o["harm@" + nm] = ratio(q.w * (g < 0), q.w)
            if nm in ("tau*", "tau0"): o["harm_per_intervention@" + nm] = ratio(q.w * (g < 0), q.w * a)
        o["auc"] = np.array([auc(q.im, q.iy, m[IT]) for m in M]); o["best_action_acc"] = np.full(len(M), accuracy(q.R)[0]); d = accuracy(q.R)[1]; o["best_action_acc_differing"] = np.full(len(M), np.nan if d is None else d)
    ci = lambda v: [round(float(v[0]), 4)] + [round(float(x), 4) for x in np.nanpercentile(v[1:], [2.5, 97.5])]
    res = dict(tasks=len(ts), episodes=len(E), states=len(Q[k0].R), items=len(Q[k0].im), items_better=int(Q[k0].iy.sum()), tau={"%s_s%s" % k: v for k, v in taus.items()}, runs={"%s_s%s" % k: {n: ci(v) for n, v in o.items()} for k, o in O.items()}, groups={}, diffs={})
    G = {}
    for g in sorted({k[0] for k in Q}): G[g] = {n: np.mean([O[k][n] for k in O if k[0] == g], 0) for n in O[k0]}; res["groups"][g] = {n: ci(v) for n, v in G[g].items()}
    for x, y in (("BR", "AR"), ("BRo", "AR"), ("BR", "BRo"), ("D", "C"), ("D", "BR"), ("D", "AR")):
        if x in G and y in G: res["diffs"][x + "-" + y] = {n: ci(G[x][n] - G[y][n]) for n in G[x]}
    res["interval"] = {n: "%s higher" % n.split("-")[0] if v["gain@tau*"][1] > 0 else "%s higher" % n.split("-")[1] if v["gain@tau*"][2] < 0 else "not resolved" for n, v in res["diffs"].items()}
    return res


MIN_GAIN = 0.02      # differences below 2 points of success count as "practically the same" (fixed before any held-out score)
SENS = ("sens_all_repeats", "sens_base_0.5888", "sens_no_shared_instruction", "sens_old_states", "sens_new_states")


def verdict_first_design(res):
    """The reading rule of the first design (fold 1 only), kept unchanged; here it is applied to fold 1 alone and only reported.  -> (verdict, reasons).  Only "support" may be reported as support."""
    m = res["main"]; d = m["diffs"]["BR-AR"]["gain@tau*"]; g = m["groups"]["BR"]["gain@tau*"][0]; ns = res["sens_no_shared_instruction"]["diffs"]["BR-AR"]["gain@tau*"][0]
    sd = [m["runs"]["BR_s%d" % s]["gain@tau*"][0] - m["runs"]["AR_s%d" % s]["gain@tau*"][0] for s in (0, 1, 2)]; why = dict(diff=d, gain_BR=g, diff_no_shared_instruction=ns, diff_by_seed=[round(x, 4) for x in sd])
    if all(m["tau"]["%s_s%d" % (a, s)] == INF for a in ("AR", "BR") for s in (0, 1, 2)): return "undecided", dict(why, note="no run of either group ever intervenes (all tau = inf): neither signal gave a usable supervisor")
    if d[2] < MIN_GAIN: return "no support", dict(why, note="AR is better" if d[2] < 0 else "an advantage of 2 points or more is excluded")
    ok = {"interval above 0": d[1] > 0, "BR itself gains": g > 0, "same sign without shared instructions": ns > 0, "at least 2 of 3 seeds positive": sum(x > 0 for x in sd) >= 2}
    return ("support" if all(ok.values()) else "undecided"), dict(why, conditions=ok)


def fake(rng, tasks, per, skill, tag, truth=None):
    """Synthetic scores: margin of a = skill * (p_a - p_cont) + noise.  Same outcomes for every run with the same truth."""
    R = []; T = ["continue", "retry"] + ["rephrase"] * 2 + ["subgoal"]
    for t in (["t%d" % i for i in range(tasks)] if isinstance(tasks, int) else tasks):
        for e in range(per):
            i = "%s|%s|e%d" % (tag, t, e); ok = truth.setdefault((i, "ok"), bool(rng.random() < .5))
            for ck in (60, 120):
                p = truth.setdefault((i, ck), [float(rng.random() < (.6 if ok else .25)) for _ in T]); s = [skill * (q - p[0]) + rng.normal() if k else 0. for k, q in enumerate(p)]
                R.append(dict(key="states_val.jsonl|%d" % len(R), meta=dict(id=i, ck=ck, official_success=ok, task_key=t), la=s, lb=[0.] * len(T), actions=[dict(text=json.dumps({"action": a, "instruction": str(k)} if k > 1 else {"action": a}), p=q, p_all=q) for k, (a, q) in enumerate(zip(T, p))]))
    return R


def selftest():
    def row(i, ck, task, ok, p, s): return dict(key="states_val.jsonl|0", meta=dict(id=i, ck=ck, official_success=ok, task_key=task), la=[x + 7 for x in s], lb=[7.] * len(s), actions=[dict(text=json.dumps(a), p=q, p_all=q) for a, q in zip(({"action": "continue"}, {"action": "retry"}, {"action": "pregrasp", "object": "x"}), p)])
    # by hand: weights .52/1 for the one success trunk, .48/2 for each of the two failure trunks
    R = [row("a", 60, "t0", True, [1, 0, 1], [0, 2, 1]), row("a", 120, "t0", True, [0, 1, 0], [0, 9, 0]),      # first checkpoint fires: 0-1 = -1; the later +1 must be ignored
         row("b", 60, "t1", False, [0, .5, 1], [0, 1, 3]), row("c", 60, "t1", False, [0, 1, 0], [0, -1, -2])]      # b: pregrasp +1;  c: no action at tau 0
    q = Run(R); g, a = q.act(0.0); assert abs((q.w * g).sum() - (-.52 + .24)) < 1e-12 and abs((q.w * a).sum() - .76) < 1e-12 and abs(CAL.value(CAL.prep(R, BASE, "reward"), 0.) - (q.w * g).sum()) < 1e-12
    g, a = q.act(2.5); assert abs((q.w * g).sum() - (.52 + .24)) < 1e-12      # tau 2.5: a fires at 120 (+1), b fires (+1)
    r = analyse({("A", 0): R}, {}, tau={("A", 0): 0.0}, nb=50)["runs"]["A_s0"]; assert r["gain@tau*"][0] == -.28 and r["harm@tau*"][0] == .52 and r["harm_per_intervention@tau*"][0] == round(.52 / .76, 4)
    # items (margin, better): a60 (2,0)(1,0); a120 (9,1)(0,0); b (1,1)(3,1); c (-1,1)(-2,0) -> positives 9,1,3,-1; negatives 2,1,0,-2: wins 4 + 2.5 + 4 + 1 = 11.5 of 16
    assert r["auc"][0] == round(11.5 / 16, 4) and accuracy(R)[0] == .5, (r["auc"], accuracy(R)); assert auc(np.array([1., 1.]), np.array([True, False])) == .5
    rng = np.random.default_rng(1); th = {}; tv = {}; run_ = lambda sk, sd: fake(np.random.default_rng(sd), 8, 14, sk, "h", th); fake(rng, 8, 14, 0, "h", th); fake(rng, 32, 6, 0, "v", tv); val_ = lambda sk, sd: fake(np.random.default_rng(100 + sd), 32, 6, sk, "v", tv)
    big = analyse({(g, s): run_(k, 10 * s + (g == "BR")) for g, k in (("AR", 0), ("BR", 6)) for s in range(3)}, {(g, s): val_(k, 10 * s + (g == "BR")) for g, k in (("AR", 0), ("BR", 6)) for s in range(3)}, nb=500)
    print("planted BR >> AR: diff", big["diffs"]["BR-AR"]["gain@tau*"], "auc A", big["groups"]["AR"]["auc"][0], "auc B", big["groups"]["BR"]["auc"][0], "tau", big["tau"]); assert big["interval"]["BR-AR"] == "BR higher" and abs(big["groups"]["AR"]["auc"][0] - .5) < .08 and big["groups"]["BR"]["auc"][0] > .95
    rev = analyse({(g, s): run_(k, 10 * s + (g == "BR")) for g, k in (("AR", 6), ("BR", 0)) for s in range(3)}, {}, tau={(g, s): 0. for g in ("AR", "BR") for s in range(3)}, nb=500); assert rev["interval"]["BR-AR"] == "AR higher", rev["diffs"]
    X = {("AR", s): run_(2, s) for s in range(3)}; X.update({("BR", s): run_(2, s) for s in range(3)}); same = analyse(X, {}, tau={k: 0. for k in X}, nb=200); assert all(v == [0., 0., 0.] for n, v in same["diffs"]["BR-AR"].items() if v[0] == v[0]) and same["interval"]["BR-AR"] == "not resolved"
    bad = val_(-6, 3); t, lo = find_tau(CAL.prep(bad, BASE, "reward"), 200); assert t == INF and lo == 0.0; q = Run(run_(2, 0)); assert q.act(INF)[1].sum() == 0
    zero = [dict(r, la=list(r["lb"])) for r in run_(0, 0)]; assert find_tau(CAL.prep(zero, BASE, "reward"), 100)[0] in (INF, -INF) and Run(zero).act(0.)[1].sum() == 0      # untrained adapter: no action at tau 0
    for r in (.1, .3): assert (q.w * q.act(q.tau_for_rate(r))[1]).sum() <= r + 1e-9
    # verdict rule
    def vd(d, g=.05, ns=.05, seeds=(.05, .05, .05), tau=0.): return verdict_first_design({"main": dict(diffs={"BR-AR": {"gain@tau*": d}}, groups={"BR": {"gain@tau*": [g, 0, 0]}}, tau={"%s_s%d" % (a, s): tau for a in ("AR", "BR") for s in range(3)}, runs={"%s_s%d" % (a, s): {"gain@tau*": [seeds[s] if a == "BR" else 0., 0, 0]} for a in ("AR", "BR") for s in range(3)}), "sens_no_shared_instruction": dict(diffs={"BR-AR": {"gain@tau*": [ns, 0, 0]}})})[0]
    assert vd([.05, .01, .09]) == "support" and vd([.05, -.01, .09]) == "undecided" and vd([.05, .01, .09], ns=-.01) == "undecided" and vd([.05, .01, .09], g=0.) == "undecided" and vd([.05, .01, .09], seeds=(.2, -.01, -.01)) == "undecided"
    assert vd([0, -.015, .015]) == "no support" and vd([-.05, -.09, -.01]) == "no support" and vd([.01, .005, .019]) == "no support" and vd([0, 0, 0], tau=INF) == "undecided"
    # tau against the real calibrate.main printout
    import io, contextlib, tempfile
    for sk in (6, 1, -6):
        v = fake(np.random.default_rng(7), 16, 4, sk, "v", {}); fd, f = tempfile.mkstemp(); os.close(fd); open(f, "w").write("".join(json.dumps(r) + "\n" for r in v)); sys.argv = ["x", f, str(BASE), "states_val"]; b = io.StringIO()
        with contextlib.redirect_stdout(b): CAL.main()
        os.remove(f); l = b.getvalue().split("\n")[0]; t = find_tau(CAL.prep(v, BASE, "reward"))[0]; assert "tau* %s value" % t in l, (t, l); print("same tau as calibrate.main: skill", sk, "tau", t)
    print("ANALYZE_FIRST_DESIGN_SELFTEST_PASS")



# ---------------------------------------------------------------- 5-fold cross-test (fixed before any full training and any test score) ----------------------------------------------------------------
T975_4 = 2.7764451051977987      # 97.5% point of Student's t with 4 degrees of freedom (5 folds)
CV_GROUPS = ("AR", "BR", "BRo"); CV_PAIRS = (("BR", "AR"), ("BRo", "AR"), ("BR", "BRo")); FOLDS = (1, 2, 3, 4, 5); SEEDS3 = (0, 1, 2)
CV_SENS = ("sens_all_repeats", "sens_base_0.5888", "sens_no_shared_instruction", "sens_without_new_trunks")


def pair_items(R):
    """Untied (state, intervention) items of one run: is the sign of s(a) - s(continue) the sign of success(a) - success(continue)?  -> correct, intervention better, weight 1 / untied items of the state, task."""
    c_, u_, w_, t_ = [], [], [], []
    for r in R:
        s = [x - y for x, y in zip(r["la"], r["lb"])]; c = next(i for i, a in enumerate(r["actions"]) if json.loads(a["text"])["action"] == "continue"); pc = r["actions"][c]["p"]
        un = [i for i, a in enumerate(r["actions"]) if i != c and a["p"] != pc]
        for i in un: up = r["actions"][i]["p"] > pc; c_.append(((s[i] - s[c]) > 0) == up); u_.append(up); w_.append(1 / len(un)); t_.append(r["meta"]["task_key"])
    return np.array(c_, float), np.array(u_, bool), np.array(w_), t_


def pooled(runs, val, fold_tasks, base=BASE, tau=None, nb=NB, keep=None, groups=CV_GROUPS):
    """runs / val: {(group, fold, seed): score rows of that fold's test states / of the chosen validation point}; fold_tasks: {fold: its 8 test tasks}.
    Every task is scored by the models trained without it (its fold).  Episode weights: calibrate.py inside each fold (successful trunks of the fold share `base`,
    failed trunks 1 - base), so every fold has total weight 1 and the pooled value is the plain mean of the five fold values, whatever the fold sizes.
    Intervals: the 40 tasks are resampled (not folds, trunks or states), tau fixed, the same draws for every group.  keep(fold, trunk id): optional filter."""
    folds = sorted(fold_tasks); assert len(folds) == 5; ts = sorted(t for f in folds for t in fold_tasks[f]); ti = {t: i for i, t in enumerate(ts)}; assert len(ts) == len(ti) == sum(len(fold_tasks[f]) for f in folds)
    tf = np.array([next(f for f in folds if t in fold_tasks[f]) for t in ts]); Q = {}; taus = {}; E = []; FO = []; W = []; off = {}
    for f in folds:
        ks = [(g, f, s) for g in groups for s in SEEDS3]
        for k in ks:
            Q[k] = Run([r for r in runs[k] if keep is None or keep(f, r["meta"]["id"])], base)
            if (Q[k].ids, Q[k].task) != (Q[ks[0]].ids, Q[ks[0]].task): raise SystemExit("runs of fold %s were not scored on the same test states: %s" % (f, k))
            if set(Q[k].task) - set(fold_tasks[f]): raise SystemExit("%s: scored on a task of another fold" % (k,))
            taus[k] = find_tau(CAL.prep(val[k], base, "reward"))[0] if tau is None else tau[k]
        q = Q[ks[0]]; off[f] = len(E); E += [ti[t] for t in q.task]; FO += [f] * len(q.ids); W += list(q.w)
    E = np.array(E); FO = np.array(FO); W = np.array(W); nt = len(ts); rng = np.random.default_rng(0)
    M = np.vstack([np.ones(nt), np.stack([np.bincount(rng.integers(0, nt, nt), minlength=nt) for _ in range(nb)]).astype(float)])      # row 0 = the real sample
    def per(u):      # {(g, s): per-episode gain, acted, harmed} at threshold rule u(k)
        o = {}
        for g in groups:
            for s in SEEDS3:
                x = [Q[g, f, s].act(u((g, f, s))) for f in folds]; o[g, s] = (np.concatenate([a for a, _ in x]), np.concatenate([b for _, b in x]))
        return o
    bt = lambda v: np.bincount(E, v, nt); Wt = bt(W); den = M @ Wt
    ratio = lambda num: np.divide(M @ bt(num), den, out=np.zeros(len(M)), where=den > 0); ci = lambda v: [round(float(v[0]), 4)] + [round(float(x), 4) for x in np.nanpercentile(v[1:], [2.5, 97.5])]
    A = {"tau*": per(lambda k: taus[k]), "tau0": per(lambda k: 0.0)}; gm = lambda nm, g: np.mean([A[nm][g, s][0] for s in SEEDS3], 0)
    res = dict(tasks=nt, episodes=len(E), states=sum(len(Q[groups[0], f, 0].R) for f in folds), episodes_by_fold={str(f): int((FO == f).sum()) for f in folds}, weight_by_fold={str(f): round(float(W[FO == f].sum()), 6) for f in folds},
               tau={"%s_f%s_s%s" % k: v for k, v in taus.items()}, tau_finite={g: [sum(taus[g, f, s] < INF for f in folds for s in SEEDS3), len(folds) * len(SEEDS3)] for g in groups}, groups={}, diffs={}, fold_level={}, seed_diffs={}, tasks_and_seeds={}, pairwise={})
    G = {}
    for g in groups:
        G[g] = {}
        for nm in A:
            G[g]["gain@" + nm] = ratio(W * gm(nm, g)); G[g]["rate@" + nm] = ratio(W * np.mean([A[nm][g, s][1] for s in SEEDS3], 0)); G[g]["harm@" + nm] = ratio(W * np.mean([A[nm][g, s][0] < 0 for s in SEEDS3], 0))
        res["groups"][g] = {n: ci(v) for n, v in G[g].items()}
        res["groups"][g]["gain@tau*_by_fold"] = [round(float((W * gm("tau*", g))[FO == f].sum() / max(W[FO == f].sum(), 1e-300)), 4) for f in folds]
        res["groups"][g]["gain@tau*_by_seed"] = [round(float(ratio(W * A["tau*"][g, s][0])[0]), 4) for s in SEEDS3]
    r2 = np.random.default_rng(1); SI = {(g, f): r2.integers(0, 3, (len(M), 3)) for g in groups for f in folds}      # tasks and seeds together: seeds redrawn per group and fold
    def ts_boot(g):
        tot = np.zeros((len(M), nt))
        for f in folds: N = np.stack([bt(W * A["tau*"][g, s][0] * (FO == f)) for s in SEEDS3]); tot += N[SI[g, f]].mean(1)
        v = np.divide((M * tot).sum(1), den, out=np.zeros(len(M)), where=den > 0); v[0] = ratio(W * gm("tau*", g))[0]; return v
    for x, y in CV_PAIRS:
        if x not in groups or y not in groups: continue
        n = x + "-" + y; res["diffs"][n] = {q: ci(G[x][q] - G[y][q]) for q in G[x]}; d = W * (gm("tau*", x) - gm("tau*", y))
        fd = np.array([d[FO == f].sum() / W[FO == f].sum() if W[FO == f].sum() > 0 else np.nan for f in folds]); mu = float(fd.mean()); sd = float(fd.std(ddof=1)); h = T975_4 * sd / len(fd) ** .5
        res["fold_level"][n] = dict(fold_differences=[round(float(v), 4) for v in fd], mean=round(mu, 4), sd=round(sd, 4), interval=[round(mu - h, 4), round(mu + h, 4)], rule="mean of the 5 fold differences -/+ t(0.975, 4 df) * SD / sqrt(5); every fold counts once")
        res["seed_diffs"][n] = [round(float(ratio(W * (A["tau*"][x, s][0] - A["tau*"][y, s][0]))[0]), 4) for s in SEEDS3]; res["tasks_and_seeds"][n] = ci(ts_boot(x) - ts_boot(y))
    res["interval"] = {n: "%s higher" % n.split("-")[0] if v["gain@tau*"][1] > 0 else "%s lower" % n.split("-")[0] if v["gain@tau*"][2] < 0 else "not resolved" for n, v in res["diffs"].items()}
    res["by_task"] = {t: dict(fold=int(tf[ti[t]]), episodes=int((E == ti[t]).sum()), weight=round(float(Wt[ti[t]]), 5), **{g: round(float(bt(W * gm("tau*", g))[ti[t]] / Wt[ti[t]]), 4) if Wt[ti[t]] > 0 else None for g in groups}) for t in ts}
    # pairwise: continue or this intervention?  balanced accuracy over untied items, each checkpoint weight 1; "always continue" has balanced accuracy 0.5 by construction
    PW = {}
    for g in groups:
        c = []; u = []; w = []; t = []
        for f in folds:
            x = [pair_items(Q[g, f, s].R) for s in SEEDS3]; assert all(len(y[0]) == len(x[0][0]) for y in x); c.append(np.mean([y[0] for y in x], 0)); u.append(x[0][1]); w.append(x[0][2]); t += x[0][3]
        c, u, w = map(np.concatenate, (c, u, w)); IT = np.array([ti[q] for q in t], int); b = lambda v: M @ np.bincount(IT, v, nt); a1, b1, a0, b0 = b(w * u * c), b(w * u), b(w * ~u * c), b(w * ~u)
        dv = lambda p, q: np.divide(p, q, out=np.full(len(M), np.nan), where=q > 0); PW[g] = dict(bal=(dv(a1, b1) + dv(a0, b0)) / 2, acc=dv(a1 + a0, b1 + b0), cont=dv(b0, b1 + b0), n=(len(c), int(u.sum()), float(w.sum())))
        res["pairwise"][g] = dict(items=PW[g]["n"][0], items_intervention_better=PW[g]["n"][1], checkpoints=round(PW[g]["n"][2]), balanced_accuracy=ci(PW[g]["bal"]), balanced_accuracy_minus_always_continue=ci(PW[g]["bal"] - .5),
                                  accuracy=ci(PW[g]["acc"]), accuracy_of_always_continue=ci(PW[g]["cont"]), accuracy_minus_always_continue=ci(PW[g]["acc"] - PW[g]["cont"]))
    for x, y in CV_PAIRS:
        if x in PW and y in PW: res["pairwise"][x + "-" + y] = dict(balanced_accuracy=ci(PW[x]["bal"] - PW[y]["bal"]), accuracy=ci(PW[x]["acc"] - PW[y]["acc"]))
    return res


def verdict(res):
    """The fixed reading of the primary comparison BR - AR (PROTOCOL.md).  -> (verdict, reasons).  Only "support" may be reported as support; BRo never enters."""
    m = res["main"]; d = m["diffs"]["BR-AR"]["gain@tau*"]; fl = m["fold_level"]["BR-AR"]; g = m["groups"]["BR"]["gain@tau*"][0]; ns = res["sens_no_shared_instruction"]["diffs"]["BR-AR"]["gain@tau*"][0]; sd = m["seed_diffs"]["BR-AR"]; fin = m["tau_finite"]
    why = dict(diff=d, fold_level=fl, gain_BR=g, diff_no_shared_instruction=ns, diff_by_seed=sd, runs_with_tau_below_inf={k: "%d of %d" % tuple(fin[k]) for k in ("AR", "BR")})
    few = [k for k in ("AR", "BR") if 3 * fin[k][0] < 2 * fin[k][1]]
    if few: return "undecided", dict(why, note="fewer than two thirds of the runs of %s have a tau below inf: that group did not give a usable supervisor, so neither support nor no support can be read" % " and ".join(few))
    if d[2] < MIN_GAIN: return "no support", dict(why, note="AR is better" if d[2] < 0 else "an advantage of 2 points or more is excluded")
    ok = {"task interval above 0": d[1] > 0, "fold-level interval above 0": fl["interval"][0] > 0, "BR itself gains": g > 0, "difference above 0 without shared instructions": ns > 0, "at least 2 of 3 seeds positive": sum(x > 0 for x in sd) >= 2}
    return ("support" if all(ok.values()) else "undecided"), dict(why, conditions=ok)


def need_runs(): return [(g, f, s) for g in CV_GROUPS for f in FOLDS for s in SEEDS3] + [(g, 1, s) for g in ("C", "D") for s in SEEDS3]


def run(d, out, root=WORK):
    """Once, on all 51 runs.  d: runs directory; out: result file; root: working directory with data/, FROZEN.txt and HELDOUT.txt (another one only in selftest)."""
    import hashlib
    need = need_runs(); f_ = lambda k: "%s/%s_f%d_s%d" % ((d,) + k); rd = lambda f: [json.loads(l) for l in open(f)]
    if os.path.exists(out): raise SystemExit("%s exists: the analysis is done once" % out)
    miss = [k for k in need if not os.path.exists(f_(k) + "/DONE")]
    if miss: raise SystemExit("runs not finished (the analysis is done once, on all %d runs): %d missing, first %s" % (len(need), len(miss), miss[:6]))
    for man in ("FROZEN.txt", "HELDOUT.txt"):
        for l in filter(None, open(root + "/" + man).read().split("\n")):
            if hashlib.sha256(open(os.path.join(root, l.split()[1]), "rb").read()).hexdigest() != l.split()[0]: raise SystemExit("%s differs from %s" % (l.split()[1], man))
    flag = json.load(open(root + "/data/heldout_flags.json")); key = lambda m: (m["id"], m["ck"]); want = {}; wval = {}; fold_tasks = {}
    for f in FOLDS:
        T = rd(root + "/data/f%d/states_test.jsonl" % f) + (rd(root + "/data/f1/states_ho_new.jsonl") if f == 1 else []); want[f] = sorted(key(s["meta"]) for s in T); fold_tasks[f] = sorted({s["meta"]["task_key"] for s in T})
        wval[f] = sorted(key(s["meta"]) for s in rd(root + "/data/f%d/states_val.jsonl" % f)); assert set(flag[str(f)]) == {i for i, _ in want[f]}
    ep = {}; TE = {}; VA = {}
    for k in need:
        tm = json.load(open(f_(k) + "/train_meta.json")); ep[k] = json.load(open(f_(k) + "/best.json"))["best"]
        if (tm["group"], tm["fold"], tm["seed"]) != k or tm["steps"] != 558 or tm["evals"] != [30, 60, 120, 186, 372, 558]: raise SystemExit("%s: not a full run of this group, fold and seed" % (k,))
        for p in ("p", "p_all"):
            TE[p, k] = load(f_(k) + "/test.jsonl", p) + (load(f_(k) + "/heldout_new.jsonl", p) if k[1] == 1 else []); VA[p, k] = load(f_(k) + "/val_e%d.jsonl" % ep[k]["eval"], p)
            if sorted(key(r["meta"]) for r in TE[p, k]) != want[k[1]]: raise SystemExit("%s: test scores do not match the frozen test states" % (k,))
            if sorted(key(r["meta"]) for r in VA[p, k]) != wval[k[1]]: raise SystemExit("%s: validation scores do not match the fold's validation states" % (k,))
    cv = [k for k in need if k[0] in CV_GROUPS]; sub = lambda p: ({k: TE[p, k] for k in cv}, {k: VA[p, k] for k in cv}, fold_tasks); res = dict(design="5-fold cross-test over 40 base tasks; primary BR - AR; see PROTOCOL.md")
    res["main"] = pooled(*sub("p")); res["sens_all_repeats"] = pooled(*sub("p_all")); res["sens_base_0.5888"] = pooled(*sub("p"), base=.5888)
    res["sens_no_shared_instruction"] = pooled(*sub("p"), keep=lambda f, i: not flag[str(f)][i]); res["sens_without_new_trunks"] = pooled(*sub("p"), keep=lambda f, i: not i.startswith("ho|"))
    res["verdict"], res["verdict_reasons"] = verdict(res); m = res["main"]
    res["secondary_BRo"] = {n: dict(diff=m["diffs"][n]["gain@tau*"], label=m["interval"][n], note="secondary; never part of the verdict") for n in ("BRo-AR", "BR-BRo")}
    res["chosen_validation_step"] = {"%s_f%d_s%d" % k: v["step"] for k, v in ep.items()}; res["by_fold"] = {}
    for f in FOLDS:      # each fold alone, with the analysis of the first design (interval over its 8 tasks)
        ks = [k for k in need if k[1] == f]; res["by_fold"][str(f)] = analyse({(k[0], k[2]): TE["p", k] for k in ks}, {(k[0], k[2]): VA["p", k] for k in ks})
    ks = [k for k in need if k[1] == 1]; F1 = {}
    for nm, p, base, kp in (("main", "p", BASE, lambda i: True), ("sens_all_repeats", "p_all", BASE, lambda i: True), ("sens_base_0.5888", "p", .5888, lambda i: True), ("sens_no_shared_instruction", "p", BASE, lambda i: not flag["1"][i]),
                            ("sens_old_states", "p", BASE, lambda i: not i.startswith("ho|")), ("sens_new_states", "p", BASE, lambda i: i.startswith("ho|"))):
        F1[nm] = analyse({(k[0], k[2]): [r for r in TE[p, k] if kp(r["meta"]["id"])] for k in ks}, {(k[0], k[2]): VA[p, k] for k in ks}, base)
    F1["reading_by_the_rule_of_the_first_design"], F1["reasons"] = verdict_first_design(F1); F1["note"] = "fold 1 alone = the first design (8 held-out tasks, 61 old + 185 new trunks).  Reported only; it never changes the verdict above."; res["fold1_first_design"] = F1
    tmp = out + ".tmp"; json.dump(res, open(tmp, "w"), indent=1); os.replace(tmp, out); pt = lambda v: "%+.2f [%+.2f, %+.2f]" % tuple(100 * x for x in v)
    print("POOLED tasks %(tasks)d episodes %(episodes)d states %(states)d" % m, "episodes by fold", m["episodes_by_fold"]); print("runs with tau below inf", m["tau_finite"], "| chosen steps", res["chosen_validation_step"])
    for g in CV_GROUPS: print("group", g, "gain@tau*", pt(m["groups"][g]["gain@tau*"]), "by fold", m["groups"][g]["gain@tau*_by_fold"], "by seed", m["groups"][g]["gain@tau*_by_seed"], "| rate", m["groups"][g]["rate@tau*"][0], "harm", m["groups"][g]["harm@tau*"][0], "| gain@tau0", pt(m["groups"][g]["gain@tau0"]), "| balanced pairwise accuracy", m["pairwise"][g]["balanced_accuracy"])
    for n in m["diffs"]: print("diff", n, "points", pt(m["diffs"][n]["gain@tau*"]), "| fold level", m["fold_level"][n]["fold_differences"], "interval", m["fold_level"][n]["interval"], "| by seed", m["seed_diffs"][n], "| tasks and seeds", pt(m["tasks_and_seeds"][n]), "| pairwise balanced accuracy", m["pairwise"][n]["balanced_accuracy"], "|", m["interval"][n])
    for nm in CV_SENS: print(nm, "tasks %(tasks)d episodes %(episodes)d" % res[nm], {n: pt(v["gain@tau*"]) for n, v in res[nm]["diffs"].items()})
    for f in FOLDS: print("fold", f, "alone:", {n: pt(v["gain@tau*"]) for n, v in res["by_fold"][str(f)]["diffs"].items()})
    print("fold 1 by the rule of the first design (reported only):", F1["reading_by_the_rule_of_the_first_design"], "| D-C", pt(F1["main"]["diffs"]["D-C"]["gain@tau*"]), F1["main"]["interval"]["D-C"])
    print("SECONDARY (never part of the verdict)", json.dumps(res["secondary_BRo"])); print("VERDICT", res["verdict"], json.dumps(res["verdict_reasons"]))


def selftest_cv():
    import shutil, tempfile
    # 1. every branch of the verdict rule
    def vd(d=(.05, .01, .09), fl=.005, g=.05, ns=.05, seeds=(.05, .05, .05), fin=(15, 15)):
        return verdict({"main": dict(diffs={"BR-AR": {"gain@tau*": list(d)}}, fold_level={"BR-AR": dict(interval=[fl, .1])}, groups={"BR": {"gain@tau*": [g, 0, 0]}}, seed_diffs={"BR-AR": list(seeds)}, tau_finite={"AR": [fin[0], 15], "BR": [fin[1], 15]}),
                        "sens_no_shared_instruction": dict(diffs={"BR-AR": {"gain@tau*": [ns, 0, 0]}})})
    assert vd()[0] == "support" and vd(fin=(10, 10))[0] == "support"
    assert vd(fin=(9, 15))[0] == vd(fin=(15, 9))[0] == vd(fin=(0, 0))[0] == "undecided" and "AR" in vd(fin=(9, 15))[1]["note"]      # (a) comes first ...
    assert vd(d=(0, -.015, .015), fin=(9, 15))[0] == "undecided" and vd(d=(-.05, -.09, -.01), fin=(15, 9))[0] == "undecided"      # ... and also blocks "no support"
    assert vd(d=(0, -.015, .015))[0] == vd(d=(-.05, -.09, -.01))[0] == vd(d=(.01, .005, .019))[0] == "no support" and vd(d=(-.05, -.09, -.01))[1]["note"] == "AR is better"      # (b), also when the interval is above 0 but below 2 points
    assert vd(d=(.05, -.01, .09))[0] == vd(fl=-.001)[0] == vd(fl=0.)[0] == vd(g=0.)[0] == vd(ns=0.)[0] == vd(ns=-.01)[0] == vd(seeds=(.2, -.01, -.01))[0] == vd(seeds=(.2, 0., 0.))[0] == "undecided"      # (c): each condition alone, then (d)
    assert [k for k, v in vd(fl=-.001)[1]["conditions"].items() if not v] == ["fold-level interval above 0"] and vd(d=(.05, .0001, .02))[0] == "support" and vd(d=(.01, .0001, .0199))[0] == "no support"
    # 2. pooled numbers by hand: fold f has one task, one successful trunk (weight .52) and failed trunks (.48 shared); AR never acts, BR intervenes on failed trunks
    def row(i, task, ok, p, s): return dict(key="x|0", meta=dict(id=i, ck=60, official_success=ok, task_key=task), la=list(s), lb=[0.] * len(s), actions=[dict(text=json.dumps(a), p=q, p_all=q) for a, q in zip(({"action": "continue"}, {"action": "retry"}), p)])
    gains = {1: [1, 1, 0], 2: [1], 3: [0], 4: [-1], 5: [1]}; runs = {}; ft = {f: ["t%d" % f] for f in FOLDS}      # fold 1 has 3 failed trunks: each weighs .16
    for f in FOLDS:
        for s in SEEDS3:
            for g in CV_GROUPS:
                sc = 1. if g == "BR" else -1.; runs[g, f, s] = [row("f%d|ok" % f, "t%d" % f, True, [1, 1], [0, -1])] + [row("f%d|x%d" % (f, j), "t%d" % f, False, [0, 1] if v == 1 else [1, 0] if v == -1 else [0, 0], [0, sc]) for j, v in enumerate(gains[f])]
    r = pooled(runs, {}, ft, tau={k: 0. for k in runs}, nb=200); fd = [.48 * 2 / 3, .48, 0., -.48, .48]; mu = sum(fd) / 5; sd = (sum((x - mu) ** 2 for x in fd) / 4) ** .5
    assert r["weight_by_fold"] == {str(f): 1. for f in FOLDS} and r["episodes"] == 12 and r["tau_finite"]["AR"] == [15, 15]
    assert r["fold_level"]["BR-AR"]["fold_differences"] == [round(x, 4) for x in fd] and r["diffs"]["BR-AR"]["gain@tau*"][0] == round(mu, 4) == r["fold_level"]["BR-AR"]["mean"] and r["groups"]["AR"]["gain@tau*"] == [0., 0., 0.]
    assert abs(r["fold_level"]["BR-AR"]["interval"][0] - (mu - 2.7764 * sd / 5 ** .5)) < 2e-4 and r["seed_diffs"]["BR-AR"] == [round(mu, 4)] * 3 and r["diffs"]["BRo-AR"]["gain@tau*"] == [0., 0., 0.] and r["interval"] == {"BR-AR": "not resolved" if r["diffs"]["BR-AR"]["gain@tau*"][1] <= 0 else "BR higher", "BRo-AR": "not resolved", "BR-BRo": r["interval"]["BR-BRo"]}
    assert r["by_task"]["t1"]["BR"] == round(.48 * 2 / 3, 4) and r["by_task"]["t4"] == dict(fold=4, episodes=2, weight=1., AR=0., BR=-.48, BRo=0.)
    # pairwise: untied items = failed trunks with v != 0 (4 with the intervention better, 1 with continue better); BR always says "intervene": 4 right, 1 wrong -> balanced (1 + 0) / 2; AR the reverse
    assert r["pairwise"]["BR"]["items"] == 5 and r["pairwise"]["BR"]["balanced_accuracy"][0] == .5 == r["pairwise"]["AR"]["balanced_accuracy"][0] and r["pairwise"]["BR"]["accuracy"][0] == .8 and r["pairwise"]["AR"]["accuracy"][0] == .2 == r["pairwise"]["AR"]["accuracy_of_always_continue"][0]
    k2 = pooled(runs, {}, ft, tau={k: 0. for k in runs}, nb=50, keep=lambda f, i: not (f == 1 and i.endswith("x2")))["fold_level"]["BR-AR"]["fold_differences"]; assert k2[0] == .48 and k2[1:] == [round(x, 4) for x in fd[1:]]      # filter: weights are recomputed inside the fold
    ti = pooled(runs, {}, ft, tau={k: (INF if k[0] == "AR" and k[1] > 1 else 0.) for k in runs}, nb=50)["tau_finite"]; assert ti["AR"] == [3, 15] and ti["BR"] == [15, 15]
    # 3. the whole run() on a synthetic experiment directory: planted BR >> AR, AR >> BR, no usable supervisor; refusal on unfinished runs and on a second analysis
    tmp = tempfile.mkdtemp(prefix="selftest_cv_"); dump = lambda f, R: (os.makedirs(os.path.dirname(f), exist_ok=True), open(f, "w").write("".join(json.dumps(x) + "\n" for x in R)))
    try:
        ftk = {f: ["f%dt%d" % (f, j) for j in range(8)] for f in FOLDS}; th = {}; rng = np.random.default_rng(3); TEST = {}; VAL = {}; NEW = fake(rng, ftk[1], 4, 0, "ho|n", th); flags = {}
        for f in FOLDS:
            TEST[f] = fake(rng, ftk[f], 6, 0, "te%d" % f, th); VAL[f] = fake(rng, [t for q in FOLDS if q != f for t in ftk[q]], 3, 0, "va%d" % f, th); st = lambda R: [dict(meta=r["meta"], actions=r["actions"]) for r in R]
            dump(tmp + "/data/f%d/states_test.jsonl" % f, st(TEST[f])); dump(tmp + "/data/f%d/states_val.jsonl" % f, st(VAL[f])); flags[str(f)] = {r["meta"]["id"]: r["meta"]["id"].endswith("e0") for r in TEST[f] + (NEW if f == 1 else [])}
        dump(tmp + "/data/f1/states_ho_new.jsonl", st(NEW)); json.dump(flags, open(tmp + "/data/heldout_flags.json", "w")); open(tmp + "/FROZEN.txt", "w").write(""); open(tmp + "/HELDOUT.txt", "w").write("")
        def world(name, skill):
            d = tmp + "/" + name
            for n, k in enumerate(need_runs()):
                g, f, s = k; o = "%s/%s_f%d_s%d" % (d, g, f, s); sk = skill[g]; q = np.random.default_rng(1000 * n + 7)
                dump(o + "/test.jsonl", fake(q, ftk[f], 6, sk, "te%d" % f, th)); dump(o + "/val_e2.jsonl", fake(q, [t for x in FOLDS if x != f for t in ftk[x]], 3, sk, "va%d" % f, th))
                if f == 1: dump(o + "/heldout_new.jsonl", fake(q, ftk[1], 4, sk, "ho|n", th))
                json.dump(dict(best=dict(eval=2, step=60)), open(o + "/best.json", "w")); json.dump(dict(group=g, fold=f, seed=s, steps=558, evals=[30, 60, 120, 186, 372, 558]), open(o + "/train_meta.json", "w")); open(o + "/DONE", "w").close()
            return d
        import io, contextlib
        def go(name, skill):
            d = world(name, skill); b = io.StringIO()
            with contextlib.redirect_stdout(b): run(d, d + "/result.json", tmp)
            return json.load(open(d + "/result.json")), d
        a, d = go("w_support", dict(AR=1.5, BR=8, BRo=1.5, C=3, D=3)); m = a["main"]; print("planted BR >> AR:", a["verdict"], m["diffs"]["BR-AR"]["gain@tau*"], "fold level", m["fold_level"]["BR-AR"]["interval"], "tau below inf", m["tau_finite"], "| BRo-AR", a["secondary_BRo"]["BRo-AR"]["label"], "| BR-BRo", a["secondary_BRo"]["BR-BRo"]["label"])
        assert a["verdict"] == "support" and all(a["verdict_reasons"]["conditions"].values()) and a["secondary_BRo"]["BR-BRo"]["label"] == "BR higher" and m["episodes"] == 5 * 48 + 32 and a["sens_without_new_trunks"]["episodes"] == 240 and a["sens_no_shared_instruction"]["episodes"] == 5 * 40 + 24
        assert abs(sum(m["fold_level"]["BR-AR"]["fold_differences"]) / 5 - m["diffs"]["BR-AR"]["gain@tau*"][0]) < 2e-4 and m["pairwise"]["BR"]["balanced_accuracy"][0] > .9 and set(a["by_fold"]) == set("12345") and "D-C" in a["fold1_first_design"]["main"]["diffs"] and "D-C" not in a["by_fold"]["2"]["diffs"]
        assert a["fold1_first_design"]["main"]["tasks"] == 8 and a["fold1_first_design"]["sens_new_states"]["episodes"] == 32 and a["fold1_first_design"]["reading_by_the_rule_of_the_first_design"] in ("support", "undecided", "no support")
        for bad in ("exists", "not finished"):      # a second analysis; then an unfinished run
            if bad == "not finished": os.remove(d + "/result.json"); os.remove(d + "/BRo_f5_s2/DONE")
            try: run(d, d + "/result.json", tmp); raise AssertionError("run() did not refuse")
            except SystemExit as e: assert bad in str(e), e; print("refused:", str(e)[:110])
        open(d + "/BRo_f5_s2/DONE", "w").close(); R = [json.loads(l) for l in open(d + "/AR_f3_s1/test.jsonl")]; dump(d + "/AR_f3_s1/test.jsonl", R[:-1])
        try: run(d, d + "/result.json", tmp); raise AssertionError("run() accepted an incomplete score file")
        except SystemExit as e: assert "do not match the frozen test states" in str(e); print("refused:", str(e)[:110])
        a, _ = go("w_reverse", dict(AR=8, BR=1.5, BRo=8, C=3, D=3)); print("planted AR >> BR:", a["verdict"], a["main"]["diffs"]["BR-AR"]["gain@tau*"], a["secondary_BRo"]["BRo-AR"]["label"], a["secondary_BRo"]["BR-BRo"]["label"]); assert a["verdict"] == "no support" and a["verdict_reasons"]["note"] == "AR is better" and a["secondary_BRo"]["BR-BRo"]["label"] == "BR lower"
        a, _ = go("w_useless", dict(AR=-6, BR=-6, BRo=-6, C=-6, D=-6)); print("no usable supervisor:", a["verdict"], a["main"]["tau_finite"]); assert a["verdict"] == "undecided" and "tau below inf" in a["verdict_reasons"]["note"] and a["main"]["diffs"]["BR-AR"]["gain@tau*"] == [0., 0., 0.]
        a, _ = go("w_onlyBR", dict(AR=-6, BR=8, BRo=3, C=3, D=3)); print("AR never usable, BR good:", a["verdict"], a["main"]["tau_finite"], a["main"]["diffs"]["BR-AR"]["gain@tau*"]); assert a["verdict"] == "undecided" and "AR" in a["verdict_reasons"]["note"]
    finally: shutil.rmtree(tmp)
    print("ANALYZE_CV_SELFTEST_PASS")


if __name__ == "__main__":
    if sys.argv[1] == "selftest": selftest(); selftest_cv()
    elif sys.argv[1] == "run": run(*sys.argv[2:4])
    else: raise SystemExit("analyze.py selftest | analyze.py run <runs dir> <out.json>")
