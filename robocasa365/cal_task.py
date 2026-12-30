"""Calibration of tau on ALL states of the validation TASKS (rules: PROTOCOL.md).  CPU only.
Usage: python robocasa365/cal_task.py run --out <cal.json> --run <pairs dir> <scores.jsonl> [--run ...]      |  sensitivity --cal <cal.json>  |  selftest
       run needs one --run per fold (4); the result is the field "tau" of <cal.json>, for the adapter of fold rules.DEPLOY_FOLD.  selftest uses synthetic scores and takes some minutes.
Input of one fold:  <scores.jsonl>  output of vis_sup_lpv.py score (libero_pro/pairs/) for <pairs dir>/states_val.jsonl: key, meta, actions, la, lb per state
   <pairs dir>/states_val.jsonl  every state of the validation tasks, with p (all repeats) and p2 (repeats 0, 1) of every action
   <pairs dir>/trunks.jsonl      one row per trunk: id, task_key, fold, side (train | val), success, n_ck_candidates (checkpoints reached), n_ck (checkpoints scored), thinned (branches left out), abandoned_ck
   <pairs dir>/base.json         base (success rate of all trunks), successes, trunks, test_only; the same in every fold
Same rule as libero_pro/gate/calibrate.py (through cal2.py: pregrasp allowed): score = logp(adapter) - logp(base); margin = best non-continue - continue; first checkpoint above tau, one intervention per trunk;
tau = the margin with the largest 5% bootstrap bound of the value (500 draws, seed 0), which must be > 0, else inf = plain VLA.
Three pre-registered changes:  (a) all validation states;  (b) the bootstrap unit is the TASK (all its trunks together, also a task whose trunks never reached a checkpoint);  (c) base = base.json.
WEIGHTS  successful validation trunks share base, failed ones 1 - base, equally, INCLUDING trunks without a scored state:
   never at a checkpoint (n_ck_candidates = 0, the VLA finished early): keeps its weight, gain 0, because the supervisor is never asked;
   thinned (success, had checkpoints, but the generator skips the branches of a fixed hash share of the successes): the supervisor WOULD be asked and the gain is unknown, not 0, so its weight goes to the branched trunks
   of the same outcome class.  The hash does not look at anything but the id."""
import argparse, collections, contextlib, io, json, os, random, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import rules as U  # noqa: E402
UNI = os.path.join(U.ROOT, "libero_pro", "gate"); sys.path.insert(0, UNI)
import numpy as np, uni_gate  # noqa: E402
if "pregrasp" not in uni_gate.ALLOWED: uni_gate.ALLOWED = uni_gate.ALLOWED + ("pregrasp",)      # = cal2.py
import calibrate as CB  # noqa: E402
INF = float("inf"); NB = 500; read = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]; stop = lambda *x: sys.exit("CAL_STOP " + " ".join(map(str, x)))


def weights(T, base):
    """trunk rows of the validation side -> {id: weight}; sums to 1"""
    w = {}
    for ok in (True, False):
        c = [t for t in T if t["success"] == ok]; mass = base if ok else 1 - base; asked = [t for t in c if t["n_ck_candidates"] > 0]; br = [t for t in asked if not t["thinned"]]
        if mass > 0 and (not c or asked and not br): stop("no branched trunk with success =", ok)
        for t in c: w[t["id"]] = mass / len(c) * (0 if t["thinned"] else 1 if t["n_ck_candidates"] == 0 else len(asked) / len(br))
    if abs(sum(w.values()) - 1) > 1e-9: stop("weights")
    return w


def rows(R, w, kind, outcome):
    """rows as in calibrate.prep: (id, weight, margin, gain, -, -, action, ck)"""
    out = []
    for r in R:
        A = [json.loads(a["text"]) for a in r["actions"]]; s = [x - y for x, y in zip(r["la"], r["lb"])] if kind == "reward" else r["lb"]; j, m = uni_gate.choose(A, s, -INF)
        c = next(i for i, a in enumerate(A) if a["action"] == "continue"); p = [a[outcome] for a in r["actions"]]; out.append((r["meta"]["id"], w[r["meta"]["id"]], -INF if m is None else m, p[j] - p[c], None, None, A[j]["action"], r["meta"]["ck"]))
    return out


def find_tau(X, unit, units, nb=NB, bound=None):
    """unit: id -> bootstrap unit; units: ALL units in order (units without rows count as 0). -> tau, 5% bound, value, trunks acted on, units acted on"""
    by = collections.defaultdict(list)
    for x in X: by[x[0]].append(x)
    ix = {u: i for i, u in enumerate(units)}; rng = random.Random(0); D = np.stack([np.bincount(rng.choices(range(len(units)), k=len(units)), minlength=len(units)) for _ in range(nb)]).astype(float)
    T = {i: sorted(b, key=lambda x: x[7]) for i, b in by.items()}; C = [-INF] + sorted({x[2] for x in X if x[2] > -INF}); V = np.zeros((len(C), len(units)))
    for q, t in enumerate(C):
        for i, b in T.items():
            x = next((x for x in b if x[2] > t), None)
            if x is not None: V[q, ix[unit[i]]] += x[1] * x[3]
    B = D @ V.T; val = V.sum(1); k = int(.05 * nb); lo = np.sort(B, 0)[k]; sim = val - np.sort((B - val).max(1))[nb - 1 - k]      # pointwise 5% bound of every candidate; bound that holds for all candidates together
    def pick(L):
        best = (0.0, None)
        for q, l in enumerate(L):
            if l > best[0] + 1e-12: best = (float(l), q)
        return best
    r = {}
    for nm, L in (("pointwise", lo), ("simultaneous", sim)):
        l, q = pick(L); t = INF if q is None else C[q]; act = [i for i, b in T.items() if any(x[2] > t for x in b)]; r[nm] = dict(tau=t, lo=l, value=0.0 if q is None else float(val[q]), trunks_acted_on=len(act), units_acted_on=len({unit[i] for i in act}), always=float(val[0]))
    return dict(r[bound or U.BOUND], bound=bound or U.BOUND)


def load(runs, partial=False):
    """one or several (pairs dir, scores) with disjoint validation folds -> rows, trunk rows, base"""
    R, T, B, seen = [], [], [], set()
    for d, sc in runs:
        S, r = read(d + "/states_val.jsonl"), read(sc); t = [x for x in read(d + "/trunks.jsonl") if x["side"] == "val"]; B.append(json.load(open(d + "/base.json")))
        i = lambda x: int(x["key"].split("|")[-1]); K = [i(x) for x in r]
        if len(set(K)) != len(K) or (not partial and sorted(K) != list(range(len(S)))) or any(x["actions"] != S[i(x)]["actions"] or (x["meta"]["id"], x["meta"]["ck"]) != (S[i(x)]["meta"]["id"], S[i(x)]["meta"]["ck"]) or not len(x["la"]) == len(x["lb"]) == len(x["actions"]) for x in r): stop("scores do not cover exactly the validation states", sc)
        k = {x["task_key"] for x in t}
        if k & seen: stop("validation folds overlap")
        if {x["meta"]["id"] for x in S} != {x["id"] for x in t if x["n_ck"]}: stop("states and trunks differ", d)
        seen |= k; R += r; T += t
    if any(b != B[0] for b in B): stop("different base rates")
    return R, T, B[0]


def calibrate(R, T, base, kind="reward", outcome=None, unit="task", bound=None):
    un = {t["id"]: t["task_key" if unit == "task" else "id"] for t in T}; return find_tau(rows(R, weights(T, base), kind, outcome or U.OUTCOME), un, sorted(set(un.values())), bound=bound)


def describe(T, base):
    w = weights(T, base); g = lambda f: dict(trunks=sum(map(bool, map(f, T))), weight=round(sum(w[t["id"]] for t in T if f(t)), 4)); return dict(trunks=len(T), success=sum(t["success"] for t in T), never_at_a_checkpoint=g(lambda t: t["n_ck_candidates"] == 0), thinned_successes=g(lambda t: t["thinned"]), branched_successes=g(lambda t: t["success"] and t["n_ck"]), branched_failures=g(lambda t: not t["success"] and t["n_ck"]), trunks_with_abandoned_later_checkpoints=sum(t["abandoned_ck"] > 0 for t in T))


def run(a):
    if os.path.exists(a.out): stop("exists (calibration runs once):", a.out)
    R, T, b = load(a.run, a.partial); test = a.partial or b["test_only"]
    if not test and (len(a.run) != U.NFOLD or {t["fold"] for t in T} != set(range(U.NFOLD)) or len(T) != U.N_TRUNKS): stop("a real calibration needs all four folds")
    C = {k: calibrate(R, T, b["base"], k) for k in ("reward", "logp")}; js = lambda x: {k: str(v) if isinstance(v, float) and abs(v) == INF else v for k, v in x.items()}
    o = dict(TEST_ONLY=test, decision="reward", tau=str(C["reward"]["tau"]), reward=js(C["reward"]), logp_reported_only=js(C["logp"]), base=b, bootstrap_unit="task", bound=U.BOUND, n_tasks=len({t["task_key"] for t in T}), draws=NB, outcome=U.OUTCOME, states=len(R), weights=describe(T, b["base"]), runs=[list(map(os.path.abspath, r)) for r in a.run], scores_sha256=[U.sha(r[1]) for r in a.run], adapters_sha256=[next((l.split()[0] for l in open(os.path.dirname(os.path.abspath(r[1])) + "/RESULT_SHA.txt") if l.strip().endswith("lora.pt")), None) if os.path.exists(os.path.dirname(os.path.abspath(r[1])) + "/RESULT_SHA.txt") else None for r in a.run], folds=sorted({t["fold"] for t in T}), deploy_fold=U.DEPLOY_FOLD, code={f: U.sha(p) for f, p in (("cal_task.py", os.path.abspath(__file__)), ("rules.py", H + "/rules.py"), ("uni_gate.py", UNI + "/uni_gate.py"))})
    json.dump(o, open(a.out + ".tmp", "w"), indent=1); os.replace(a.out + ".tmp", a.out)
    print("%sBASE own success rate of the trunks %d / %d = %.6f" % ("TEST ONLY " if test else "", b["successes"], b["trunks"], b["base"])); print("WEIGHTS", json.dumps(o["weights"])); print("UNIT task, %d tasks, %d states, outcome %s, bound %s" % (o["n_tasks"], len(R), U.OUTCOME, U.BOUND))
    c = C["reward"]; print("%sreward calib tau* %s value %+.4f lo %+.4f trunks acted on %d in %d tasks%s" % ("TEST ONLY " if test else "", c["tau"], c["value"], c["lo"], c["trunks_acted_on"], c["units_acted_on"], " -> plain VLA" if c["tau"] == INF else "")); print("CAL_OK", a.out)


def sensitivity(a):
    """reported beside the decision, never instead of it; needs the finished decision file"""
    o = json.load(open(a.cal)); R, T, b = load(o["runs"], o["TEST_ONLY"]); print("DECISION tau", o["tau"], "| below: reported only")
    for nm, kw in (("outcome p2 (repeats 0, 1)", dict(outcome="p2")), ("outcome p (all repeats)", dict(outcome="p")), ("unit trunk", dict(unit="id")), ("pointwise bound (calibrate.py)", dict(bound="pointwise")), ("simultaneous bound", dict(bound="simultaneous")), ("logp of the base model", dict(kind="logp"))): print(nm, calibrate(R, T, b["base"], **kw))


# ---------------------------------------------------------------- self-test: synthetic scores, known answers; only the job table (ids) is read
def world(kind, seed, fold_of=None, split="task", folds=(0,), gain=.5, p_early=.05):
    """helps: some states are lost with continue and saved by retry, and the margin sees it.  none: retry never better (slightly worse), margin is noise.  zero: exactly no effect.
    task: retry helps in half of the tasks and hurts in the others; the model has memorised the sign of every TRAINING task and guesses on others."""
    rng = random.Random("%s|%d" % (kind, seed)); J = U.jobs(); F = fold_of or U.folds(); hv = lambda i: random.Random("v%d|%s" % (seed, i)).random() < .25; side = {j["id"]: ("val" if (F[U.key(j)] in folds if split == "task" else hv(j["id"])) else "train") for j in J}
    train = {U.key(j) for j in J if side[j["id"]] == "train"}; sign = {k: rng.choice((1, -1)) for k in sorted(F)}; guess = {k: rng.choice((1, -1)) for k in sorted(F)}; R, T = [], []
    for j in J:
        k = U.key(j); ok = rng.random() < .65; early = ok and rng.random() < p_early; thin = ok and not early and rng.random() < .5; n = 0 if early or thin else 1 if ok else rng.choice((2, 3)); T.append(dict(id=j["id"], task_key=k, side=side[j["id"]], success=ok, n_ck_candidates=0 if early else 3, n_ck=n, thinned=thin, abandoned_ck=0))
        for c in range(n):
            pc = .85 if ok else .15; z = rng.random() < gain
            if kind == "helps": pr = max(pc, .9) if z else pc - .1; m = (1 if z else -1) + rng.gauss(0, .7)
            elif kind == "none": pr = pc - .1; m = rng.gauss(0, 1)
            elif kind == "zero": pr = pc; m = rng.gauss(0, 1)
            else: pr = min(1, max(0, pc + .6 * sign[k])); m = 2 * (sign[k] if k in train else guess[k]) + rng.gauss(0, .3)
            A = []
            for t, q in (("continue", pc), ("retry", pr)):
                o = [int(rng.random() < q) for _ in range(4)]; A.append(dict(text=json.dumps({"action": t}), p=sum(o) / 4, p2=sum(o[:2]) / 2))
            if side[j["id"]] == "val": R.append(dict(key="groups_val|%d" % len(R), meta=dict(id=j["id"], ck=100 * (c + 1), official_success=ok), actions=A, la=[0.0, m], lb=[0.0, 0.0]))
    V = [t for t in T if t["side"] == "val"]; return R, V, sum(t["success"] for t in T) / len(T)


def selftest():
    # 1. weights and value, by hand: base .6, five successes (1 early, 2 thinned, 2 branched), two failures
    t = lambda i, s, c, n, th=False: dict(id=i, task_key=i[0], side="val", success=s, n_ck_candidates=c, n_ck=n, thinned=th, abandoned_ck=0)
    T = [t("a1", True, 0, 0), t("a2", True, 2, 0, True), t("b1", True, 2, 0, True), t("b2", True, 2, 1), t("c1", True, 1, 1), t("c2", False, 2, 2), t("d1", False, 2, 2)]; w = weights(T, .6)
    assert all(abs(w[k] - v) < 1e-12 for k, v in dict(a1=.12, a2=0, b1=0, b2=.24, c1=.24, c2=.2, d1=.2).items()), w
    q = lambda i, ck, m, pc, pr: dict(key="x|0", meta=dict(id=i, ck=ck, official_success=True), actions=[dict(text='{"action": "continue"}', p=pc, p2=pc), dict(text='{"action": "retry"}', p=pr, p2=pr)], la=[0., m], lb=[0., 0.])
    R = [q("b2", 9, 1., 1., .5), q("c1", 9, -1., 1., 0.), q("c2", 9, 0.5, 0., 0.), q("c2", 20, 3., 0., 1.), q("d1", 9, 2., 0., 1.)]; c = calibrate(R, T, .6); assert abs(c["always"] - (-.12 - .24 + 0 + .2)) < 1e-12, c
    print("SELFTEST weights by hand OK")
    # 2. parity with calibrate.py itself when nothing is missing and the unit is the trunk
    for s in range(6):
        R, V, base = world("helps" if s % 2 else "zero", s, p_early=0); K = {r["meta"]["id"] for r in R}; V = [v for v in V if v["id"] in K]; order = list(dict.fromkeys(r["meta"]["id"] for r in R)); X = CB.prep(R, base, "reward"); b = (0.0, INF)
        for tt in [-INF] + sorted({x[2] for x in X}):
            lo, _ = CB.ci(X, tt)
            if lo > b[0] + 1e-12: b = (lo, tt)
        c = find_tau(rows(R, weights(V, base), "reward", "p"), {i: i for i in order}, order, bound="pointwise"); assert c["tau"] == b[1] and abs(c["lo"] - b[0]) < 1e-9 and abs(c["value"] - CB.value(X, c["tau"])) < 1e-9, (c, b)
    print("SELFTEST parity with calibrate.py (trunk unit) OK")
    # 3. worlds. Rates over seeds 0..N-1, no seed is picked: the rule takes the best of many thresholds, so one seed proves nothing
    N = 100; al = tuple(range(U.NFOLD)); rate = {}
    fin = lambda k, b, unit="task", **kw: sum(calibrate(*world(k, s, **kw), unit=unit, bound=b)["tau"] < INF for s in range(N))
    for b in ("pointwise", "simultaneous"):
        for k in ("helps", "none", "zero", "task"):
            rate[b, k] = (fin(k, b), fin(k, b, "id", split="trunk"), fin(k, b, folds=al) if k != "task" else fin_unseen(N, b)); print("WORLD %-5s %-12s finite tau in %d worlds: task split, task unit, fold 0: %d | trunk split, trunk unit (old way): %d | all 4 folds as unseen tasks: %d" % ((k, b, N) + rate[b, k]), flush=True)
    p = lambda k, i: rate["pointwise", k][i]; q = lambda k, i: rate["simultaneous", k][i]; ch = {"helps found (both bounds)": min(p("helps", 0), p("helps", 2), q("helps", 2)) >= 95, "slightly harmful action refused": max(p("none", 0), p("none", 2)) <= 10, "task identity fools the trunk split": p("task", 1) >= 95, "task identity on unseen tasks: no more than chance (world zero + 15)": p("task", 0) <= p("zero", 0) + 15,
          "simultaneous bound: no-effect worlds refused": max(q("zero", 0), q("zero", 2), q("none", 0)) <= 10}
    print("CHECKS", json.dumps(ch)); print("NOTE pointwise bound with exactly NO effect: finite tau in %d%% (1 fold) / %d%% (4 folds) of the worlds, not 5%%" % (p("zero", 0), p("zero", 2)))
    # 4. power against the size of the validation side (assumed worlds, not the data)
    for g in (.05, .1, .2, .35):
        for b in ("pointwise", "simultaneous"):
            x = [sum(calibrate(*world("helps", s, gain=g, folds=f), bound=b)["tau"] < INF for s in range(N)) for f in ((0,), al)]; print("POWER share of states where retry helps %.2f, %-12s: finite tau with 1 fold %d%%, with 4 folds %d%%" % (g, b, x[0], x[1]), flush=True)
    # 5. refusals
    for f in (lambda: weights([t("a", True, 1, 0, True), t("b", False, 1, 1)], .5), lambda: weights([t("b", False, 1, 1)], .5)):
        with contextlib.redirect_stderr(io.StringIO()):
            try: f(); raise AssertionError("should refuse")
            except SystemExit: pass
    if not all(ch.values()): stop("SELFTEST FAILED")
    print("CAL_SELFTEST_PASS")


def fin_unseen(N, bound):
    """world task, cross-fitting: every fold scored by a model that did not see its tasks, pooled"""
    n = 0
    for s in range(N):
        R, V = [], []
        for f in range(U.NFOLD): r, v, base = world("task", s, folds=(f,)); R += r; V += v
        n += calibrate(R, V, base, bound=bound)["tau"] < INF
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sb = ap.add_subparsers(dest="cmd"); r = sb.add_parser("run"); r.add_argument("--out", required=True); r.add_argument("--run", nargs=2, action="append", required=True); r.add_argument("--partial", action="store_true"); q = sb.add_parser("sensitivity"); q.add_argument("--cal", required=True); sb.add_parser("selftest"); a = ap.parse_args(); dict(run=run, sensitivity=sensitivity, selftest=lambda a: selftest())[a.cmd or "selftest"](a)
