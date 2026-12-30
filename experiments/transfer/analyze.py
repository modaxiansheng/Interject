"""Leave-tasks-out test of the pilot recipe inside the 32 training tasks: the analysis, fixed before any training.
analyze.py selftest | analyze.py run        (run: once, on all 12 finished runs -> $INTERJECT_RUNS/transfer/result.json; refuses otherwise)
The pilot is the first image supervisor trained on all 32 tasks (run folder lpv2_image).  Plan: PROTOCOL.md.
Notation: OUT[f,s] = scores of fold f's 8 left-out tasks (all states) by the model of fold f, seed s, which never saw them; VAL[f,s] = scores of the validation trunks (all states) of its own 24 tasks.
score = logp(adapter) - logp(base); margin = best non-continue action minus continue (uni_gate.choose with pregrasp allowed, as in the pilot).
Gain of an episode at tau = success(chosen) - success(continue) at the first checkpoint whose margin is above tau; 0 if none (one intervention per episode).
Success = mean of repeats j = 0 and 1, which every action has whatever the outcome was (repeats 2, 3 exist only where the first two repeats made the state look interesting).
Episode weights = calibrate.py inside each fold: the fold's successful trunks share `base`, its failed ones 1 - base; base = plain success of the 32 training tasks (data/base_rate.json).  Every fold weighs 1.
tau rule = calibrate.py: candidates -inf and every margin; the largest 5% bootstrap bound of the value, which must be > 0, else inf (never intervene); 500 draws, seed 0.  Here TASKS are resampled.
PRIMARY   tau[f,s] = tau rule on OUT[g,s] of the other three folds g; gain on OUT[f,s]; pooled over the 32 tasks, mean of the 3 seeds; 95% interval from 2000 draws of the 32 tasks, tau fixed.
BLIND     rules that see neither task nor state content: one action always; one action per trigger (grid / stall); one action per "looks stalled" flag in the prompt (continue is an option everywhere);
          and, added after the review and before any training, one action per perturbation type, and one per perturbation type x stalled flag.
          For fold f each family's rule is the one with the highest value on the other three folds.  Two candidate texts of one type: their mean.  Bar = the best pooled gain of the five families, and 0.
DECISION  a new closed-loop pilot is justified only if the lower bound > 0 AND the pooled gain > the bar.  Otherwise this recipe gets tau = inf on new tasks.
Everything else is reported and never decides.
REPEATS   Out of task, tau (and the blind rule) come from other tasks than the ones assessed, so no outcome is used both to choose and to assess and repeats 0, 1 can serve both.
          In task the same trunks choose and assess; three versions: apparent (optimistic); tau chosen without the assessed task; tau chosen on repeat 0 and assessed on repeat 1, then swapped, averaged.
          The checkpoint was also chosen on these trunks (with all repeats), so even the last two remain slightly optimistic."""
import collections, json, math, os, random, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(os.environ.get("INTERJECT_ROOT") or os.path.dirname(os.path.dirname(H)), "libero_pro", "gate")]
import numpy as np, uni_gate, lto_common as C  # noqa: E402
H = C.H      # working directory
if "pregrasp" not in uni_gate.ALLOWED: uni_gate.ALLOWED = uni_gate.ALLOWED + ("pregrasp",)
INF = float("inf"); NB = 2000; ACTS = ("continue", "retry", "pregrasp", "rephrase", "subgoal"); FAMILIES = ("constant", "trigger", "stalled", "perturbation", "perturbation_stalled"); PERT = ("lan", "object", "swap", "task"); FINAL = (2, 0); RUNS = [(f, s) for s in C.SEEDS for f in C.FOLDS]


class Ep:
    """Score rows of one model on a set of tasks, as arrays [episode, checkpoint]."""
    def __init__(self, R=None, base=None):
        if R is None: return
        by = collections.defaultdict(list)
        for r in R: by[r["meta"]["id"]].append(r)
        self.ids = sorted(by); n = len(self.ids); K = max(map(len, by.values())); z = lambda v, *s: np.full((n, K) + s, v, float)
        self.M, self.G, self.G0, self.G1, self.GA, self.PC = z(-INF), z(0), z(0), z(0), z(0), z(np.nan); self.B = z(np.nan, 5); self.trig = np.full((n, K), -1); self.stall = np.full((n, K), -1); self.act = np.full((n, K), 0); self.ok = np.zeros(n, bool); self.task = []
        for e, i in enumerate(self.ids):
            rs = sorted(by[i], key=lambda r: r["meta"]["ck"]); self.ok[e] = bool(rs[0]["meta"]["official_success"]); self.task.append(rs[0]["meta"]["task_key"])
            for k, r in enumerate(rs):
                A = [json.loads(a["text"]) for a in r["actions"]]; s = [x - y for x, y in zip(r["la"], r["lb"])]; j, m = uni_gate.choose(A, s, -INF); c = next(q for q, a in enumerate(A) if a["action"] == "continue"); a, b = r["actions"][j], r["actions"][c]
                if m is not None: self.M[e, k] = m
                g = lambda x, h: float(np.mean(h(x)) - np.mean(h(b))); o = lambda x: x["o2"]
                self.G[e, k] = g(a, o); self.G0[e, k] = a["o2"][0] - b["o2"][0]; self.G1[e, k] = a["o2"][1] - b["o2"][1]; self.GA[e, k] = a["p_all"] - b["p_all"]; self.PC[e, k] = np.mean(b["o2"]); self.act[e, k] = ACTS.index(A[j]["action"]); self.trig[e, k] = int(r["meta"]["trigger"] == "stall"); self.stall[e, k] = int(r["meta"]["stalled_text"])
                for q, nm in enumerate(ACTS):
                    v = [g(x, o) for x, d in zip(r["actions"], A) if d["action"] == nm]
                    if v: self.B[e, k, q] = np.mean(v)
        self.task = np.array(self.task); self.fold = np.zeros(n, int); self.pert = np.array([PERT.index(i.split("|")[1].rsplit("_", 1)[1]) for i in self.ids]); self.setw(base)

    def setw(self, base): ns = self.ok.sum(); nf = (~self.ok).sum(); self.w = np.where(self.ok, base / max(ns, 1), (1 - base) / max(nf, 1)) if ns and nf else np.full(len(self.ok), 1 / len(self.ok)); return self

    def sub(self, m):      # keeps the weights
        o = Ep()
        for k, v in self.__dict__.items(): o.__dict__[k] = v[m] if isinstance(v, np.ndarray) else [x for x, q in zip(v, m) if q]
        return o


def cat(L):
    o = Ep(); K = max(x.M.shape[1] for x in L); fill = dict(M=-INF, PC=np.nan, B=np.nan, trig=-1, stall=-1)
    for k, v in L[0].__dict__.items():
        if isinstance(v, list): o.__dict__[k] = [y for x in L for y in x.__dict__[k]]
        elif v.ndim == 1: o.__dict__[k] = np.concatenate([x.__dict__[k] for x in L])
        else: o.__dict__[k] = np.concatenate([np.pad(x.__dict__[k], [(0, 0), (0, K - x.M.shape[1])] + [(0, 0)] * (v.ndim - 2), constant_values=fill.get(k, 0)) for x in L])
    return o


def first(F): return np.where(F.any(1), F.argmax(1), -1)      # first firing checkpoint or -1
def at(X, k): return np.where(k >= 0, X[np.arange(len(k)), np.maximum(k, 0)], 0.0)
def gain(q, tau, G="G"): k = first(q.M > tau); return at(getattr(q, G), k), k


def draws(n, nb, seed=0): r = random.Random(seed); return np.stack([np.bincount(r.choices(range(n), k=n), minlength=n) for _ in range(nb)]).astype(float)


def find_tau(q, unit="task", G="G", n=500):
    """-> (tau, bound).  unit "task" (this analysis) or "id" (the original trunk bootstrap)."""
    lab = q.task if unit == "task" else np.array(q.ids); u, ix = np.unique(lab, return_inverse=True); D = draws(len(u), n); best = (0.0, INF); X = getattr(q, G)
    for t in [-INF] + sorted(set(q.M[q.M > -INF].tolist())):
        v = np.sort(D @ np.bincount(ix, q.w * at(X, first(q.M > t)), len(u)))[int(.05 * n)]
        if v > best[0] + 1e-12: best = (float(v), t)
    return best[1], best[0]


def blind_gain(q, fam, rule):
    """rule: action index per cell.  Fires at the first checkpoint whose cell's action is not continue and exists there.
    perturbation families: rule = one such rule per perturbation type, "constant" or "stalled" inside the type."""
    if fam.startswith("perturbation"): return np.select([q.pert == p for p in range(4)], [blind_gain(q, "stalled" if fam.endswith("stalled") else "constant", rule[p]) for p in range(4)], 0.0)
    cell = {"constant": np.where(q.trig >= 0, 0, -1), "trigger": q.trig, "stalled": q.stall}[fam]; a = np.where(cell >= 0, np.array(rule)[np.maximum(cell, 0)], 0); v = np.take_along_axis(q.B, a[..., None], 2)[..., 0]
    return at(np.nan_to_num(v), first((a > 0) & ~np.isnan(v)))


def fit_blind(q, fam):
    if fam.startswith("perturbation"): return tuple(fit_blind(q.sub(q.pert == p), "stalled" if fam.endswith("stalled") else "constant") for p in range(4))      # the value adds up over types, so each is fitted alone
    best = None
    for r in ([(a,) for a in range(5)] if fam == "constant" else [(a, b) for a in range(5) for b in range(5)]):
        v = float((q.w * blind_gain(q, fam, r)).sum())
        if best is None or v > best[0] + 1e-12: best = (v, r)      # ties: the earlier rule; "continue" comes first
    return best[1]


class Boot:
    def __init__(self, tasks, nb): self.t = {t: i for i, t in enumerate(sorted(set(tasks)))}; n = len(self.t); r = np.random.default_rng(0); self.D = np.vstack([np.ones(n), np.stack([np.bincount(r.integers(0, n, n), minlength=n) for _ in range(nb)])]).astype(float)
    def ix(self, task): return np.array([self.t[x] for x in task], int)
    def ratio(self, task, w, x): i = self.ix(task); n = len(self.t); a = self.D @ np.bincount(i, w * x, n); b = self.D @ np.bincount(i, w, n); return np.divide(a, b, out=np.full(len(a), np.nan), where=b > 0)


def ci(v): return [round(float(v[0]), 5)] + [round(float(x), 5) for x in np.nanpercentile(v[1:], [2.5, 97.5])]


def auc_fail(q, w, first_only=False):
    """P(margin where continue fails > margin where it succeeds); a state counts 1 - p as failure and p as success (p = mean of 2 repeats)."""
    ok = ~np.isnan(q.PC) & (q.M > -INF)
    if first_only: ok[:, 1:] = False
    e, k = np.nonzero(ok); m, p, w = q.M[e, k], q.PC[e, k], w[e]; _, i = np.unique(m, return_inverse=True); P = np.bincount(i, w * (1 - p)); N = np.bincount(i, w * p)
    return float((P * (np.cumsum(N) - N / 2)).sum() / (P.sum() * N.sum())) if P.sum() * N.sum() > 0 else float("nan")


def primary(OUT, nb=NB):
    """OUT: {(f, s): Ep} with weights set.  The deciding numbers only."""
    taus = {}; rules = {}; pool = {}; bt = None; per = []; bl = {}
    for s in C.SEEDS:
        for f in C.FOLDS: taus[f, s] = find_tau(cat([OUT[g, s] for g in C.FOLDS if g != f]))[0]
        q = pool[s] = cat([OUT[f, s] for f in C.FOLDS]); per.append(np.concatenate([gain(OUT[f, s], taus[f, s])[0] for f in C.FOLDS]))
    q = pool[0]; bt = Boot(q.task, nb); G = np.mean(per, 0); v = bt.ratio(q.task, q.w, G)
    for fam in FAMILIES:
        g = []
        for f in C.FOLDS: rules[fam, f] = fit_blind(cat([OUT[x, 0] for x in C.FOLDS if x != f]), fam); g.append(blind_gain(OUT[f, 0], fam, rules[fam, f]))
        bl[fam] = np.concatenate(g)
    b = {k: bt.ratio(q.task, q.w, x) for k, x in bl.items()}; bar = max([0.0] + [float(x[0]) for x in b.values()])
    lo, hi = np.percentile(v[1:], [2.5, 97.5]); c = {"lower bound above 0": bool(lo > 0), "gain above the best state-blind rule": bool(v[0] > bar + 1e-9)}
    return dict(gain=ci(v), bar=round(bar, 5), conditions=c, justified=all(c.values()), taus=taus, rules=rules, pool=pool, per=per, bt=bt, blind=b, G=G)


def decision(p): return "A new closed-loop pilot is justified" if p["justified"] else "This recipe gets tau = inf on new tasks; no new closed-loop pilot"


def analyse(OUT, VAL, bases, nb=NB):
    base, fbase = bases; [q.setw(base) for q in list(OUT.values()) + list(VAL.values())]; p = primary(OUT, nb); bt, pool, taus = p["bt"], p["pool"], p["taus"]; pct = lambda v: ci(v); key = lambda f, s: "f%d_s%d" % (f, s); num = lambda t: t if abs(t) < INF else str(t)
    res = dict(decision=decision(p), justified=p["justified"], conditions=p["conditions"], pooled_gain=p["gain"], best_state_blind_gain=p["bar"], tasks=len(bt.t), episodes=len(pool[0].ids), states=int((~np.isnan(pool[0].PC)).sum()), base=base)
    res["tau"] = {key(*k): num(t) for k, t in taus.items()}; res["runs_with_tau_inf"] = sum(t == INF for t in taus.values()); q = pool[0]; ex = res["reported_never_deciding"] = {}
    ex["gain_by_seed"] = [pct(bt.ratio(q.task, q.w, g)) for g in p["per"]]; ex["gain_by_fold"] = {f: round(float((q.w * p["G"])[np.isin(q.task, sorted(set(OUT[f, 0].task)))].sum()), 5) for f in C.FOLDS}
    ex["state_blind"] = {k: dict(gain=pct(v), rule_by_fold={f: [[ACTS[b] for b in a] if isinstance(a, tuple) else ACTS[a] for a in p["rules"][k, f]] for f in C.FOLDS}) for k, v in p["blind"].items()}; ex["gain_minus_best_state_blind_family"] = {k: pct(bt.ratio(q.task, q.w, p["G"]) - v) for k, v in p["blind"].items()}
    # the paper may write "better than the state-blind rules" only if the lower bound of gain minus EVERY family is above 0; the decision uses the point estimate only
    ex["better_than_every_state_blind_family_with_interval"] = all(v[1] > 0 for v in ex["gain_minus_best_state_blind_family"].values())
    ex["margin_scale_out_of_task"] = {key(f, s): [round(float(x), 3) for x in np.percentile(z.M[z.M > -INF], [10, 50, 90, 100])] for (f, s), z in OUT.items()}      # tau is moved between models: 10 / 50 / 90 % and largest margin of each
    ft, fb = find_tau(OUT[FINAL]); ex["final_model"] = dict(run=key(*FINAL), tau_from_its_own_left_out_tasks=num(ft), bound=round(fb, 5), tasks=len(set(OUT[FINAL].task)), note="named before training as the model of the LIBERO-PRO closed-loop experiment; used only if this test justifies a pilot; tau is chosen and valued on the same 8 tasks, so its value is optimistic")
    # the same scores with other thresholds
    def pooled(tau, G="G"): return bt.ratio(q.task, q.w, np.mean([np.concatenate([gain(OUT[f, s], tau(f, s), G)[0] for f in C.FOLDS]) for s in C.SEEDS], 0))
    tw = {k: find_tau(v)[0] for k, v in VAL.items()}; to = {k: find_tau(v, "id")[0] for k, v in VAL.items()}
    ex["within_task_tau_used_out_of_task"] = dict(tasks_resampled=pct(pooled(lambda f, s: tw[f, s])), trunks_resampled_as_in_the_pilot=pct(pooled(lambda f, s: to[f, s])), tau_tasks={key(*k): num(t) for k, t in tw.items()}, tau_trunks={key(*k): num(t) for k, t in to.items()}, runs_with_tau_inf=[sum(t == INF for t in x.values()) for x in (tw, to)])
    ex["gain_at_tau_0"] = pct(pooled(lambda f, s: 0.0)); ex["gain_always_intervene"] = pct(pooled(lambda f, s: -INF)); ex["assessed_with_all_repeats"] = pct(pooled(lambda f, s: taus[f, s], "GA"))
    # breakdown: contribution to the pooled gain (they add up), interventions, up / down; averaged over seeds
    def cells(name):
        O = {}
        for s in C.SEEDS:
            for f in C.FOLDS:
                z = OUT[f, s]; g, k = gain(z, taus[f, s]); r = np.arange(len(k)); lab = {"action": lambda i: ACTS[z.act[i, k[i]]], "stalled": lambda i: "stalled" if z.stall[i, k[i]] else "not stalled", "trigger": lambda i: "stall" if z.trig[i, k[i]] else "grid", "checkpoint": lambda i: "first" if k[i] == 0 else "later"}[name]
                for i in r[k >= 0]: o = O.setdefault(lab(i), [0, 0, 0, 0]); o[0] += z.w[i] * g[i] / 12; o[1] += 1 / 3; o[2] += (g[i] > 0) / 3; o[3] += (g[i] < 0) / 3
        return {n: dict(gain=round(float(o[0]), 5), interventions=round(o[1], 1), up=round(o[2], 1), down=round(o[3], 1)) for n, o in sorted(O.items())}
    ex["by"] = {n: cells(n) for n in ("action", "stalled", "trigger", "checkpoint")}
    # AUC of the margin for "continue fails": inside each model (margin scales may differ), then the mean over the 12 models
    def aucs(S, fo):
        L = []
        for k, z in S.items(): i = bt.ix(z.task); L.append([auc_fail(z, d[i], fo) for d in bt.D[:301]])
        return np.nanmean(np.array(L), 0)
    a = {(n, fo): aucs(S, fo) for n, S in (("out_of_task", OUT), ("in_task", VAL)) for fo in (False, True)}; ex["auc_margin_for_continue_failure"] = {"%s%s" % (n, "_first_checkpoint_only" if fo else ""): pct(v) for (n, fo), v in a.items()}; ex["auc_in_task_minus_out_of_task"] = pct(a["in_task", False] - a["out_of_task", False])
    # in-task gain of the same models on the validation trunks of their own 24 tasks
    I = collections.defaultdict(list); tc = {}
    for k, z in VAL.items():
        lo = np.zeros(len(z.ids)); t0, t1 = find_tau(z, G="G0")[0], find_tau(z, G="G1")[0]
        for t in sorted(set(z.task)): m = z.task == t; lo[m] = gain(z, find_tau(z.sub(~m))[0])[0][m]
        for n, g in (("apparent", gain(z, tw[k])[0]), ("tau_without_the_assessed_task", lo), ("tau_on_one_repeat_assessed_on_the_other", (gain(z, t0, "G1")[0] + gain(z, t1, "G0")[0]) / 2), ("at_the_primary_tau", gain(z, taus[k])[0])): I[n].append(bt.ratio(z.task, z.w, g))
    I = {n: np.nanmean(v, 0) for n, v in I.items()}; ov = bt.ratio(q.task, q.w, p["G"]); ex["in_task_gain"] = {n: pct(v) for n, v in I.items()}
    ex["generalisation_gap"] = dict(same_tau=pct(I["at_the_primary_tau"] - ov), each_with_its_own_tau=pct(I["tau_without_the_assessed_task"] - ov))
    # other base rates: weights, taus and blind rules all recomputed
    ex["sensitivity"] = {}
    for n, b in [("base_0.52", {f: .52 for f in C.FOLDS})] + ([("base_of_each_fold", fbase)] if fbase else []): [z.setw(b[f]) for (f, s), z in OUT.items()]; r = primary(OUT, nb); ex["sensitivity"][n] = dict(gain=r["gain"], bar=r["bar"], would_be_justified=r["justified"])
    [z.setw(base) for z in OUT.values()]; ex["by_task"] = {t: round(float(np.average(p["G"][q.task == t], weights=q.w[q.task == t])), 4) for t in sorted(bt.t)}
    return res


def rows_with_flag(scores, states):
    """Joins the stalled flag of the prompt to the score rows and checks that they are exactly the frozen states."""
    S = C.read(states); R = [json.loads(l) for l in open(scores)]; b = os.path.basename(states)
    if sorted(r["key"] for r in R) != sorted("%s|%d" % (b, i) for i in range(len(S))): raise SystemExit("%s: not exactly the frozen states" % scores)
    for r in R:
        x = S[int(r["key"].split("|")[-1])]
        if r["actions"] != x["actions"] or (r["meta"]["id"], r["meta"]["ck"]) != (x["meta"]["id"], x["meta"]["ck"]) or len(r["la"]) != len(r["actions"]) or not all(map(math.isfinite, r["la"] + r["lb"])): raise SystemExit("%s: row %s differs from its state" % (scores, r["key"]))
        r["meta"]["stalled_text"] = "(looks stalled)" in x["messages"][-1]["content"]
    return R


def run(root=H, frozen=True):
    out = root + "/result.json"; d = root + "/runs/f%d_s%d"
    if os.path.exists(out): raise SystemExit("result.json exists: the analysis is done once")
    miss = [k for k in RUNS if not os.path.exists(d % k + "/DONE")]
    if miss: raise SystemExit("runs not finished: %s" % miss)
    for l in open(root + "/FROZEN.txt") if frozen else []:
        if C.sha(os.path.join(root, l.split()[1])) != l.split()[0]: raise SystemExit("%s differs from FROZEN.txt" % l.split()[1])
    if frozen: [C.check_fold(f) for f in C.FOLDS]
    F = C.folds(); OUT = {}; VAL = {}; b = json.load(open(root + "/data/base_rate.json")); pa = json.load(open(C.PILOT + "/train_meta.json"))["args"] if frozen else None; ep = {}
    for f, s in RUNS:
        m = json.load(open(d % (f, s) + "/train_meta.json"))["args"]
        if m["seed"] != s or not m["data"].endswith("/data/f%d" % f) or (pa and any(m.get(k) != pa.get(k) for k in set(m) | set(pa) if k not in ("data", "out", "seed"))): raise SystemExit("f%d_s%d was not trained with the pilot recipe on its fold" % (f, s))
        ep["f%d_s%d" % (f, s)] = json.load(open(d % (f, s) + "/best_val.json"))["epoch"]
        o = rows_with_flag(d % (f, s) + "/out.jsonl", root + "/data/f%d/states_out.jsonl" % f); v = rows_with_flag(d % (f, s) + "/val.jsonl", root + "/data/f%d/states_val.jsonl" % f)
        C.guard(o, F[f], "out"); C.guard(v, {t for g in C.FOLDS if g != f for t in F[g]}, "val"); OUT[f, s] = Ep(o, b["base"]); VAL[f, s] = Ep(v, b["base"])
    r = analyse(OUT, VAL, (b["base"], {int(k): v for k, v in b["by_fold"].items()})); r["chosen_epoch"] = ep; json.dump(r, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out); print(json.dumps(r, indent=1)); print("DECISION:", r["decision"]); return r


# ---------------------------------------------------------------- synthetic data
def world(seed, kind, per=20):
    """States of 32 tasks x 4 perturbations with a planted structure of the outcomes.  -> {fold: rows without scores}, the true success table"""
    r = np.random.default_rng(seed); F = C.folds(); S = {f: [] for f in C.FOLDS}; T = {}; sw = ("spatial", "object", "goal", "10")
    names = [{"action": "continue"}, {"action": "retry"}, {"action": "rephrase", "instruction": "a"}, {"action": "rephrase", "instruction": "b"}, {"action": "subgoal", "instruction": "c"}, {"action": "pregrasp", "object": "x"}]
    for f in C.FOLDS:
        for t in F[f]:
            cell = {p: r.choice([-.35, .35], size=6) for p in range(4)}
            for e in range(per):
                p = e % 4; ok = bool(r.random() < .45); i = "syn|libero_%s_%s|t%s|s%d|e%d|r0" % (t.split(":")[0], ("lan", "object", "swap", "task")[p], t.split(":")[1], e, e)
                for ck in (60, 120):
                    st = bool(r.random() < .3); c = .75 if ok else .2; bad = r.random() < .5
                    if kind == "lookup": q = [c] + [np.clip(c + cell[p][a], 0, 1) for a in range(1, 6)]      # which action helps depends only on task and perturbation
                    elif kind == "blind": q = [c] + [np.clip(c - .3, 0, 1)] * 4 + [np.clip(c + (.4 if st else -.3), 0, 1)]      # pregrasp helps exactly when stalled, in every task
                    else: c = .1 if bad else .9; q = [c, .5, .1, .1, .1, .7]      # what helps depends on the state (bad or not)
                    T[i, ck] = q; o = r.random((6, 2)) < np.array(q)[:, None]
                    S[f].append(dict(messages=[dict(role="user", content="(looks stalled)" if st else "")], informative=True, actions=[dict(text=json.dumps(n), arm=n["action"], p=float(x.mean()), o2=[int(y) for y in x], p_all=float(x.mean()), n_all=2) for n, x in zip(names, o)],
                                     meta=dict(id=i, ck=ck, trigger="stall" if st else "grid", suite=i.split("|")[1], task=int(t.split(":")[1]), task_key=t, official_success=ok, split="val" if e % 4 == 3 else "train")))
                    S[f][-1]["cell"] = cell[p]
    return S, T


def score(S, T, kind, seed, trained):
    """Synthetic model scores.  kind: none = noise; signal = true gain + noise; lookup = the table of its cell for a trained task, of a random other cell otherwise; blind = pregrasp iff stalled (two constants)."""
    r = np.random.default_rng(seed); cells = {}; R = []; pool = [x["cell"] for f in S for x in S[f]]
    out = []
    for f in S:
        for x in S[f]:
            m = x["meta"]; q = T[m["id"], m["ck"]]; k = (m["task_key"], m["suite"])
            if kind == "signal": s = [6 * (a - q[0]) + r.normal() for a in q]
            elif kind == "lookup": c = x["cell"] if f in trained else cells.setdefault(k, pool[r.integers(len(pool))]); s = [0.] + [20 * v + r.normal() for v in c[1:]]
            elif kind == "blind": s = [0., -9., -9., -9., -9., 5. if m["trigger"] == "stall" else -5.]
            else: s = [r.normal() * 3 for _ in q]
            out.append((f, dict(meta={a: b for a, b in m.items()}, actions=x["actions"], la=[v + 3 for v in s], lb=[3.] * len(s), stalled=m["trigger"] == "stall")))
    return out


def synth(seed, data_kind, score_kind, base=.6):
    S, T = world(seed, data_kind); OUT = {}; VAL = {}
    for f, s in RUNS:
        Z = score(S, T, score_kind, 1000 * seed + 10 * f + s, [g for g in C.FOLDS if g != f]); [r["meta"].__setitem__("stalled_text", r["stalled"]) for _, r in Z]
        OUT[f, s] = Ep([r for g, r in Z if g == f], base); VAL[f, s] = Ep([r for g, r in Z if g != f and r["meta"]["split"] == "val"], base)
    return S, OUT, VAL


def selftest():
    import calibrate as CAL, contextlib, io, shutil, tempfile
    # 1. against the original code: value and tau (trunk bootstrap) of calibrate.py on the same rows
    S, T = world(5, "state")
    for kind, sd in (("signal", 1), ("none", 2)):
        R = [dict(r, key="x|0") for f, r in score(S, T, kind, sd, []) if f in (2, 3)]; [r["meta"].__setitem__("stalled_text", False) for r in R]; X = CAL.prep(R, .6, "reward"); q = Ep(R, .6)
        for t in (-INF, 0., 2.): assert abs(CAL.value(X, t) - (q.w * gain(q, t)[0]).sum()) < 1e-9
        f = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False); f.write("".join(json.dumps(r) + "\n" for r in R)); f.close(); sys.argv = ["x", f.name, ".6", "x"]; b = io.StringIO()
        with contextlib.redirect_stdout(b): CAL.main()
        os.remove(f.name); q0 = cat([q]); o = np.argsort([[r["meta"]["id"] for r in R].index(i) for i in q.ids]); q0 = q.__class__(); q0.__dict__.update({k: (v[o] if isinstance(v, np.ndarray) else [v[i] for i in o]) for k, v in q.__dict__.items()})
        import random as _r; u = list(dict.fromkeys(r["meta"]["id"] for r in R)); assert q0.ids == u; D = draws(len(u), 500); best = (0., INF)      # same draws as calibrate.ci (order of first appearance)
        for t in [-INF] + sorted(set(q0.M[q0.M > -INF].tolist())):
            v = np.sort(D @ (q0.w * gain(q0, t)[0]))[25]
            if v > best[0] + 1e-12: best = (v, t)
        assert "tau* %s value" % best[1] in b.getvalue().split("\n")[0], (best, b.getvalue()); print("same value and tau as calibrate.main:", kind, best[1])
    # 2. by hand: first firing checkpoint only; blind rules; weights
    mk = lambda i, ck, t, ok, st, ms, os_: dict(meta=dict(id=i, ck=ck, task_key=t, official_success=ok, trigger="stall" if st else "grid", stalled_text=st), la=[0.] + ms, lb=[0.] * 3, actions=[dict(text=json.dumps(n), o2=o, p_all=sum(o) / 2) for n, o in zip(({"action": "continue"}, {"action": "retry"}, {"action": "pregrasp", "object": "x"}), os_)])
    q = Ep([mk("h|libero_goal_lan|a", 120, "t", True, True, [9., 0.], [[0, 0], [1, 1], [0, 0]]), mk("h|libero_goal_lan|a", 60, "t", True, False, [2., 1.], [[1, 1], [0, 1], [1, 1]]), mk("h|libero_goal_swap|b", 60, "u", False, True, [-1., 3.], [[0, 0], [0, 0], [1, 0]])], .6)
    assert q.w.tolist() == [.6, .4] and gain(q, 0.)[0].tolist() == [-.5, .5] and gain(q, 2.5)[0].tolist() == [1., .5] and gain(q, INF)[1].tolist() == [-1, -1] and gain(q, 0., "G0")[0].tolist() == [-1., 1.] and gain(q, 0., "G1")[0].tolist() == [0., 0.]
    assert blind_gain(q, "trigger", (0, 1)).tolist() == [1., 0.] and blind_gain(q, "constant", (1,)).tolist() == [-.5, 0.] and blind_gain(q, "stalled", (0, 2)).tolist() == [0., .5] and blind_gain(q, "constant", (3,)).tolist() == [0., 0.]
    assert q.pert.tolist() == [0, 2] and blind_gain(q, "perturbation", ((1,), (0,), (2,), (0,))).tolist() == [-.5, .5] and fit_blind(q, "perturbation") == ((0,), (0,), (2,), (0,)) and fit_blind(q, "perturbation_stalled") == ((0, 1), (0, 0), (0, 2), (0, 0)) and blind_gain(q, "perturbation_stalled", fit_blind(q, "perturbation_stalled")).tolist() == [1., .5]
    assert abs(auc_fail(q, np.ones(2)) - (0 + 0) - 1.) < 1e-9      # failure states margins 9 and 3, success state margin 2
    # 3. planted worlds
    def show(n, r): e = r["reported_never_deciding"]; print("%-12s justified=%s gain %s bar %s tau=inf %d/12 | in-task apparent %s, gap %s | AUC out %s in %s" % (n, r["justified"], r["pooled_gain"], r["best_state_blind_gain"], r["runs_with_tau_inf"], e["in_task_gain"]["apparent"][0], e["generalisation_gap"]["each_with_its_own_tau"][0], e["auc_margin_for_continue_failure"]["out_of_task"][0], e["auc_margin_for_continue_failure"]["in_task"][0]))
    Z = {}
    for n, dk, sk in (("signal", "state", "signal"), ("no signal", "state", "none"), ("task lookup", "lookup", "lookup"), ("state-blind", "blind", "blind")):
        S, O, V = synth(1, dk, sk); r = Z[n] = analyse(O, V, (.6, {f: .55 for f in C.FOLDS}), 500); show(n, r); e = r["reported_never_deciding"]; assert abs(sum(x["gain"] for x in e["by"]["action"].values()) - r["pooled_gain"][0]) < 2e-4 and abs(sum(e["gain_by_fold"].values()) / 4 - r["pooled_gain"][0]) < 2e-4
    assert Z["signal"]["justified"] and not any(Z[n]["justified"] for n in ("no signal", "task lookup", "state-blind"))
    assert Z["task lookup"]["reported_never_deciding"]["in_task_gain"]["tau_without_the_assessed_task"][1] > .05 and Z["task lookup"]["reported_never_deciding"]["generalisation_gap"]["each_with_its_own_tau"][1] > 0      # looks good in task, does not transfer
    assert Z["state-blind"]["pooled_gain"][1] > 0 and Z["state-blind"]["best_state_blind_gain"] >= Z["state-blind"]["pooled_gain"][0] - 1e-9      # a real gain that a state-blind rule also reaches does not pass
    for dk, sk in (("state", "none"), ("lookup", "lookup")):
        k = [primary(synth(100 + i, dk, sk)[1], 400) for i in range(40)]; n = sum(x["justified"] for x in k); print("repeated worlds", sk, ": justified in %d of 40, mean gain %.4f" % (n, np.mean([x["gain"][0] for x in k]))); assert n <= 4
    # 4. run() on files; refusals; held-out guard
    os.makedirs(H + "/tmp", exist_ok=True); d = tempfile.mkdtemp(prefix="selftest_", dir=H + "/tmp"); dump = lambda f, R: (os.makedirs(os.path.dirname(f), exist_ok=True), open(f, "w").write("".join(json.dumps(x) + "\n" for x in R)))
    def refuses(word):
        try: run(d, False)
        except SystemExit as e: assert word in str(e), e; print("refused:", str(e)[:90]); return
        raise AssertionError("not refused: " + word)
    try:
        S, T = world(1, "state"); os.makedirs(d + "/data"); json.dump(dict(base=.6, by_fold={f: .6 for f in C.FOLDS}), open(d + "/data/base_rate.json", "w"))
        for x in S.values(): [y.pop("cell") for y in x]
        ST = {f: dict(out=S[f], val=[x for g in C.FOLDS if g != f for x in S[g] if x["meta"]["split"] == "val"]) for f in C.FOLDS}
        for f in C.FOLDS: [dump(d + "/data/f%d/states_%s.jsonl" % (f, n), R) for n, R in ST[f].items()]
        refuses("not finished")
        for f, s in RUNS:
            o = d + "/runs/f%d_s%d" % (f, s); r = np.random.default_rng(f * 10 + s)
            for n, R in ST[f].items(): dump(o + "/%s.jsonl" % n, [dict(key="states_%s.jsonl|%d" % (n, i), meta=x["meta"], actions=x["actions"], la=[6 * (v - T[x["meta"]["id"], x["meta"]["ck"]][0]) + r.normal() for v in T[x["meta"]["id"], x["meta"]["ck"]]], lb=[0.] * 6) for i, x in enumerate(R)])
            json.dump(dict(args=dict(seed=s, data="/data/f%d" % f)), open(o + "/train_meta.json", "w")); json.dump(dict(epoch=3), open(o + "/best_val.json", "w")); open(o + "/DONE", "w").close()
        g = d + "/runs/f3_s1/out.jsonl"; L = open(g).read(); open(g, "w").write(L[:L.rstrip("\n").rfind("\n") + 1]); refuses("not exactly the frozen states"); open(g, "w").write(L)
        with contextlib.redirect_stdout(io.StringIO()): r = run(d, False)
        assert r["justified"] and r["episodes"] == 640 and r["states"] == 1280; refuses("done once")
    finally: shutil.rmtree(d)
    for bad in (dict(id="gen2|libero_goal_lan|t2|s1|e60|r0", suite="libero_goal_lan", task=2), dict(id="gen2|libero_goal_lan|t2|s1|e60|r0", suite="libero_goal_lan", task=3, task_key="goal:3")):
        try: C.base_task(bad); raise AssertionError("guard")
        except SystemExit as e: print("refused:", e)
    print("ANALYZE_SELFTEST_PASS")


if __name__ == "__main__":
    {"selftest": selftest, "run": run}[sys.argv[1]]()
