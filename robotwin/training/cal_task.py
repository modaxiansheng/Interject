"""One tau from the four unseen-task score files.      python3 -I cal_task.py run --out <cal.json> --run <pairs dir> <scores.jsonl> [--run ...]      |  sensitivity --cal <cal.json>  |  selftest
Port of robocasa365/cal_task.py (weights and find_tau are the same code, compared by the self-test).  Implements THRESHOLD_RULE.md 4-6 with RULES_AMENDMENT_1.md and the untrained control rule.
Trained arm: score = logp(adapter) - logp(base).  Untrained arm: score = logp(base), field logp_reported_only.tau (= tau_untrained): it sets the threshold of the untrained control arm and nothing else.
Decision per state = gate_vpg.choose, the function of the closed-loop server: margin = best non-continue - continue; first checkpoint above tau, one intervention per trunk;
tau = the margin with the largest 5% bootstrap bound of the value (tasks resampled, 500 draws, seed 0; the bound holds for all thresholds together), which must be > 0, else inf = plain VLA.
WEIGHTS  successful trunks share base, failed ones 1 - base, equally, INCLUDING trunks without a scored state:
   never at a checkpoint (n_ck_candidates = 0): keeps its weight, gain 0, because the supervisor is never asked;
   thinned (had checkpoints, but the generator's quota for this outcome was full): the supervisor WOULD be asked and the gain is unknown, so its weight goes to the branched trunks of the same outcome class in its own unit, else of its task, else of all units (weights_unit, amendment 1).
   weights() = rule 6 as first written, pooled over all units: reported by `sensitivity` only."""

import argparse, ast, math, collections, contextlib, io, json, multiprocessing, os, random, sys

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import rules as U  # noqa: E402

sys.path.insert(0, U.RT + "/closed_loop")
import numpy as np, gate_vpg as GV  # noqa: E402

INF = float("inf")
NB = 500
read = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
stop = lambda *x: sys.exit("CAL_STOP " + " ".join(map(str, x)))


def weights(T, base):
    """trunk rows of the validation side -> {id: weight}; sums to 1"""
    w = {}
    for ok in (True, False):
        c = [t for t in T if t["success"] == ok]
        mass = base if ok else 1 - base
        asked = [t for t in c if t["n_ck_candidates"] > 0]
        br = [t for t in asked if not t["thinned"]]
        if mass > 0 and (not c or asked and not br):
            stop("no branched trunk with success =", ok)
        for t in c:
            w[t["id"]] = (
                mass
                / len(c)
                * (0 if t["thinned"] else 1 if t["n_ck_candidates"] == 0 else len(asked) / len(br))
            )
    if abs(sum(w.values()) - 1) > 1e-9:
        stop("weights")
    return w


def weights_unit(T, base, count=None):
    """used for the decision (amendment 1): a thinned trunk gives its weight to the branched trunks of the same outcome in its own unit (same task, config and block of 16 seeds); if there is none, of its task; if there is none, of all units"""
    w = {}
    for ok in (True, False):
        c = [t for t in T if t["success"] == ok]
        mass = base if ok else 1 - base
        P = collections.defaultdict(list)
        if not c:
            if mass > 0:
                stop("no trunk with success =", ok)
            continue
        for t in c:
            w[t["id"]] = 0 if t["thinned"] else mass / len(c)
            if t["n_ck_candidates"] > 0 and not t["thinned"]:
                [
                    P[k].append(t["id"])
                    for k in (("unit", t["unit"]), ("task", t["task_key"]), "all")
                ]
        for t in c:
            if not t["thinned"]:
                continue
            k = next(
                (k for k in (("unit", t["unit"]), ("task", t["task_key"]), "all") if k in P), None
            )
            if k is None:
                stop("no branched trunk with success =", ok)
            if count is not None:
                count[k if k == "all" else k[0]] += 1
            for x in P[k]:
                w[x] += mass / len(c) / len(P[k])
    if abs(sum(w.values()) - 1) > 1e-9:
        stop("weights")
    return w


def weights_task(T, base):
    """reported only: unit weights rescaled so that every task has the same total (the closed loop weights tasks equally)"""
    w = weights_unit(T, base)
    s = collections.Counter()
    k = {t["id"]: t["task_key"] for t in T}
    for i, x in w.items():
        s[k[i]] += x
    return {i: x / s[k[i]] / len(s) if x else 0 for i, x in w.items()}


def rows(R, w, kind, outcome):
    """rows as in calibrate.prep: (id, weight, margin, gain, -, -, action, ck)"""
    out = []
    for r in R:
        A = [json.loads(a["text"]) for a in r["actions"]]
        s = [x - y for x, y in zip(r["la"], r["lb"])] if kind == "reward" else r["lb"]
        j, m = GV.choose(A, s, -INF)
        c = next(i for i, a in enumerate(A) if a["action"] == "continue")
        p = [a[outcome] for a in r["actions"]]
        out.append(
            (
                r["meta"]["id"],
                w[r["meta"]["id"]],
                -INF if m is None else m,
                p[j] - p[c],
                None,
                None,
                A[j]["action"],
                r["meta"]["ck"],
            )
        )
    return out


def find_tau(X, unit, units, nb=NB, bound=None):
    """unit: id -> bootstrap unit; units: ALL units in order (units without rows count as 0). -> tau, 5% bound, value, trunks acted on, units acted on"""
    by = collections.defaultdict(list)
    for x in X:
        by[x[0]].append(x)
    ix = {u: i for i, u in enumerate(units)}
    rng = random.Random(0)
    D = np.stack(
        [
            np.bincount(rng.choices(range(len(units)), k=len(units)), minlength=len(units))
            for _ in range(nb)
        ]
    ).astype(float)
    T = {i: sorted(b, key=lambda x: x[7]) for i, b in by.items()}
    C = [-INF] + sorted({x[2] for x in X if x[2] > -INF})
    V = np.zeros((len(C), len(units)))
    for q, t in enumerate(C):
        for i, b in T.items():
            x = next((x for x in b if x[2] > t), None)
            if x is not None:
                V[q, ix[unit[i]]] += x[1] * x[3]
    B = D @ V.T
    val = V.sum(1)
    k = int(0.05 * nb)
    lo = np.sort(B, 0)[k]
    sim = (
        val - np.sort((B - val).max(1))[nb - 1 - k]
    )  # pointwise 5% bound of every candidate; bound that holds for all candidates together

    def pick(L):
        best = (0.0, None)
        for q, l in enumerate(L):
            if l > best[0] + 1e-12:
                best = (float(l), q)
        return best

    r = {}
    for nm, L in (("pointwise", lo), ("simultaneous", sim)):
        l, q = pick(L)
        t = INF if q is None else C[q]
        act = [i for i, b in T.items() if any(x[2] > t for x in b)]
        r[nm] = dict(
            tau=t,
            lo=l,
            value=0.0 if q is None else float(val[q]),
            trunks_acted_on=len(act),
            units_acted_on=len({unit[i] for i in act}),
            always=float(val[0]),
        )
    return dict(r[bound or U.BOUND], bound=bound or U.BOUND)


def load(runs, partial=False):
    """one or several (pairs dir, scores) with disjoint validation folds -> rows, trunk rows, base"""
    R, T, B, seen = [], [], [], set()
    for d, sc in runs:
        S, r = read(d + "/states_val.jsonl"), read(sc)
        t = [x for x in read(d + "/trunks.jsonl") if x["side"] == "val"]
        B.append(json.load(open(d + "/base.json")))
        i = lambda x: int(x["key"].split("|")[-1])
        K = [i(x) for x in r]
        if (
            any(k < 0 or k >= len(S) for k in K)
            or len(set(K)) != len(K)
            or (not partial and sorted(K) != list(range(len(S))))
            or any(
                x["actions"] != S[i(x)]["actions"]
                or (x["meta"]["id"], x["meta"]["ck"])
                != (S[i(x)]["meta"]["id"], S[i(x)]["meta"]["ck"])
                or not len(x["la"]) == len(x["lb"]) == len(x["actions"])
                for x in r
            )
        ):
            stop("scores do not cover exactly the validation states", sc)
        if any(not math.isfinite(v) for x in r for v in (x["la"] + x["lb"])):
            stop("non-finite score", sc)
        k = {x["task_key"] for x in t}
        if k & seen:
            stop("validation folds overlap")
        if {x["meta"]["id"] for x in S} != {x["id"] for x in t if x["n_ck"]}:
            stop("states and trunks differ", d)
        seen |= k
        R += r
        T += t
    if any(b != B[0] for b in B):
        stop("different base rates or manifests")
    return R, T, B[0]


def calibrate(R, T, base, kind="reward", outcome=None, unit="task", bound=None, wf=weights_unit):
    un = {t["id"]: t["task_key" if unit == "task" else "id"] for t in T}
    return find_tau(
        rows(R, wf(T, base), kind, outcome or U.OUTCOME), un, sorted(set(un.values())), bound=bound
    )


def describe(T, base):
    n = collections.Counter()
    w = weights_unit(T, base, n)
    g = lambda f: dict(
        trunks=sum(map(bool, map(f, T))), weight=round(sum(w[t["id"]] for t in T if f(t)), 4)
    )
    return dict(
        thinned_weight_given_to=dict(n),
        trunks=len(T),
        success=sum(t["success"] for t in T),
        never_at_a_checkpoint=g(lambda t: t["n_ck_candidates"] == 0),
        thinned_successes=g(lambda t: t["thinned"] and t["success"]),
        thinned_failures=g(lambda t: t["thinned"] and not t["success"]),
        branched_successes=g(lambda t: t["success"] and t["n_ck"]),
        branched_failures=g(lambda t: not t["success"] and t["n_ck"]),
        trunks_with_abandoned_later_checkpoints=sum(t["abandoned_ck"] > 0 for t in T),
    )


def run(a):
    if os.path.exists(a.out):
        stop("exists (calibration runs once):", a.out)
    R, T, b = load(a.run, a.partial)
    test = a.partial or b["test_only"]
    if not test and (
        {t["fold"] for t in T} != set(range(U.NFOLD))
        or len(a.run) != U.NFOLD
        or len(T) != b["trunks"]
        or sum(t["success"] for t in T) != b["successes"]
    ):
        stop("a real calibration needs all four folds and every trunk")
    C = {k: calibrate(R, T, b["base"], k) for k in ("reward", "logp")}
    js = lambda x: {
        k: str(v) if isinstance(v, float) and abs(v) == INF else v for k, v in x.items()
    }
    ad = (
        lambda r: next(
            (
                l.split()[0]
                for l in open(os.path.dirname(os.path.abspath(r[1])) + "/RESULT_SHA.txt")
                if l.strip().endswith("lora.pt")
            ),
            None,
        )
        if os.path.exists(os.path.dirname(os.path.abspath(r[1])) + "/RESULT_SHA.txt")
        else None
    )
    o = dict(
        TEST_ONLY=test,
        decision="reward",
        weight_rule="RULES_AMENDMENT_1.md: thinned weight to the same outcome in the unit, else the task, else all units",
        amendment_sha256=U.sha(H + "/RULES_AMENDMENT_1.md"),
        tau=str(C["reward"]["tau"]),
        tau_untrained=str(C["logp"]["tau"]),
        reward=js(C["reward"]),
        logp_reported_only=js(C["logp"]),
        logp_note="threshold of the untrained control arm (base model); the trained arm does not read it",
        base=b,
        bootstrap_unit="task",
        bound=U.BOUND,
        n_tasks=len({t["task_key"] for t in T}),
        draws=NB,
        outcome=U.OUTCOME,
        states=len(R),
        weights=describe(T, b["base"]),
        runs=[list(map(os.path.abspath, r)) for r in a.run],
        scores_sha256=[U.sha(r[1]) for r in a.run],
        adapters_sha256=[ad(r) for r in a.run],
        folds=[
            sorted({t["fold"] for t in read(r[0] + "/trunks.jsonl") if t["side"] == "val"})
            for r in a.run
        ],
        deploy_fold=U.DEPLOY_FOLD,
        code={
            f: U.sha(p)
            for f, p in (
                ("cal_task.py", os.path.abspath(__file__)),
                ("rules.py", H + "/rules.py"),
                ("gate_vpg.py", GV.__file__),
            )
        },
    )
    json.dump(o, open(a.out + ".tmp", "w"), indent=1)
    os.replace(a.out + ".tmp", a.out)
    z = "TEST ONLY " if test else ""
    print(
        "%sBASE own success rate of the trunks %d / %d = %.6f"
        % (z, b["successes"], b["trunks"], b["base"])
    )
    print("WEIGHTS", json.dumps(o["weights"]))
    print(
        "UNIT task, %d tasks, %d states, outcome %s, bound %s"
        % (o["n_tasks"], len(R), U.OUTCOME, U.BOUND)
    )
    for nm, c in (
        ("reward calib (trained arm)", C["reward"]),
        ("logp calib (untrained control arm only)", C["logp"]),
    ):
        print(
            "%s%s tau* %s value %+.4f lo %+.4f trunks acted on %d in %d tasks%s"
            % (
                z,
                nm,
                c["tau"],
                c["value"],
                c["lo"],
                c["trunks_acted_on"],
                c["units_acted_on"],
                " -> plain VLA" if c["tau"] == INF else "",
            )
        )
    print("CAL_OK", a.out)


def sensitivity(a):
    """reported beside the decision, never instead of it; needs the finished decision file"""
    o = json.load(open(a.cal))
    R, T, b = load(o["runs"], o["TEST_ONLY"])
    print("DECISION tau", o["tau"], "| below: reported only")
    for nm, kw in (
        ("outcome p2 (repeats 0, 1)", dict(outcome="p2")),
        ("outcome p (all repeats)", dict(outcome="p")),
        ("unit trunk", dict(unit="id")),
        ("pointwise bound (calibrate.py)", dict(bound="pointwise")),
        ("simultaneous bound", dict(bound="simultaneous")),
        ("thinned weight pooled over all units (rule 6 as first written)", dict(wf=weights)),
        ("every task the same total weight", dict(wf=weights_task)),
        ("untrained arm (logp of the base model)", dict(kind="logp")),
        ("untrained arm, thinned weight pooled over all units", dict(kind="logp", wf=weights)),
        ("untrained arm, every task the same total weight", dict(kind="logp", wf=weights_task)),
    ):
        print(nm, calibrate(R, T, b["base"], **kw))


# ---------------------------------------------------------------- self-test: synthetic outcomes and scores, known answers; only the job table and the split are read
QF, QS = 4, 2  # quotas of the generator (node.py GEN_ARGS)
JT, FD = U.units(), U.split()[0]


def world(kind, seed, folds=(0,), gain=0.5):
    """helps: some states are lost with continue and saved by retry, and the margin sees it.  none: retry never better (slightly worse), margin is noise.  zero: exactly no effect.
    task: retry helps in half of the tasks and hurts in the others; the model has memorised the sign of every TRAINING task and guesses on others.  Task success rates differ; units, quotas and thinning as in the generator."""
    rng = random.Random("%s|%d" % (kind, seed))
    sr = {k: rng.betavariate(1.3, 0.8) for k in sorted(FD)}
    sign = {k: rng.choice((1, -1)) for k in sorted(FD)}
    guess = {k: rng.choice((1, -1)) for k in sorted(FD)}
    R, T = [], []
    for u, J in sorted(JT.items()):
        k = J[0]["task"]
        q = {True: 0, False: 0}
        val = FD[k] in folds
        for j in J:
            if q[False] >= QF and q[True] >= QS:
                break  # both quotas full: the generator does not run the job
            if rng.random() < 0.27:
                continue  # no valid scene
            ok = rng.random() < sr[k]
            early = rng.random() < (0.3 if ok else 0.02)
            br = not early and q[ok] < (QS if ok else QF)
            q[ok] += br
            n = 0 if not br else 1 if ok else rng.choice((1, 2, 3))
            T.append(
                dict(
                    id=j["id"],
                    task_key=k,
                    unit=u,
                    side="val" if val else "train",
                    fold=FD[k],
                    success=ok,
                    n_ck_candidates=0 if early else 3,
                    n_ck=n,
                    thinned=not early and not br,
                    abandoned_ck=0,
                )
            )
            for c in range(n):
                pc = 0.85 if ok else 0.15
                z = rng.random() < gain
                if kind == "helps":
                    pr = max(pc, 0.9) if z else pc - 0.1
                    m = (1 if z else -1) + rng.gauss(0, 0.7)
                elif kind == "none":
                    pr = pc - 0.1
                    m = rng.gauss(0, 1)
                elif kind == "zero":
                    pr = pc
                    m = rng.gauss(0, 1)
                else:
                    pr = min(1, max(0, pc + 0.6 * sign[k]))
                    m = 2 * (sign[k] if not val else guess[k]) + rng.gauss(0, 0.3)
                A = []
                g = rng.gauss(0, 1)
                for t, p in (("continue", pc), ("retry", pr)):
                    o = [int(rng.random() < p) for _ in range(4)]
                    A.append(dict(text=json.dumps({"action": t}), p=sum(o) / 4, p2=sum(o[:2]) / 2))
                if val:
                    R.append(
                        dict(
                            key="x|%d" % len(R),
                            meta=dict(id=j["id"], ck=100 * (c + 1), official_success=ok),
                            actions=A,
                            la=[0.0, m + g],
                            lb=[0.0, g],
                        )
                    )
    return R, [t for t in T if t["side"] == "val"], sum(t["success"] for t in T) / len(T)


def one(k):
    """-> finite tau? for (kind, seed, folds, bound, gain, score)"""
    kind, s, folds, bound, gain, score = k
    if (
        kind == "task" and len(folds) > 1
    ):  # cross-fitting: every fold scored by a model that did not see its tasks, pooled
        R, V = [], []
        for f in folds:
            r, v, base = world(kind, s, (f,))
            R += r
            V += v
    else:
        R, V, base = world(kind, s, folds, gain)
    return calibrate(R, V, base, score, bound=bound)["tau"] < INF


def selftest():
    # 1. weights and value, by hand: base .6, five successes (1 early, 2 thinned, 2 branched), two failures; then the version inside units
    t = lambda i, s, c, n, th=False: dict(
        id=i,
        task_key=i[0],
        unit=i[0],
        side="val",
        success=s,
        n_ck_candidates=c,
        n_ck=n,
        thinned=th,
        abandoned_ck=0,
    )
    T = [
        t("a1", True, 0, 0),
        t("a2", True, 2, 0, True),
        t("b1", True, 2, 0, True),
        t("b2", True, 2, 1),
        t("c1", True, 1, 1),
        t("c2", False, 2, 2),
        t("d1", False, 2, 2),
    ]
    w = weights(T, 0.6)
    near = lambda w, d: all(abs(w[k] - v) < 1e-12 for k, v in d.items())
    assert near(w, dict(a1=0.12, a2=0, b1=0, b2=0.24, c1=0.24, c2=0.2, d1=0.2)), w
    w = weights_unit([x for x in T if x["id"] != "a2"], 0.6)
    assert near(w, dict(a1=0.15, b1=0, b2=0.3, c1=0.15, c2=0.2, d1=0.2)), w
    q = lambda i, ck, m, pc, pr: dict(
        key="x|0",
        meta=dict(id=i, ck=ck, official_success=True),
        actions=[
            dict(text='{"action": "continue"}', p=pc, p2=pc),
            dict(text='{"action": "pregrasp", "object": "x"}', p=pr, p2=pr),
        ],
        la=[0.0, m],
        lb=[0.0, 0.0],
    )
    R = [
        q("b2", 9, 1.0, 1.0, 0.5),
        q("c1", 9, -1.0, 1.0, 0.0),
        q("c2", 9, 0.5, 0.0, 0.0),
        q("c2", 20, 3.0, 0.0, 1.0),
        q("d1", 9, 2.0, 0.0, 1.0),
    ]
    c = calibrate(R, T, 0.6, wf=weights)
    assert abs(c["always"] - (-0.12 - 0.24 + 0 + 0.2)) < 1e-12, c
    c = calibrate(R, [x for x in T if x["id"] != "a2"], 0.6)
    assert abs(c["always"] - (-0.15 - 0.15 + 0 + 0.2)) < 1e-12, c  # default = inside the unit
    n = collections.Counter()
    w = weights_unit(T, 0.6, n)
    assert near(w, dict(a1=0.12, a2=0, b1=0, b2=0.3, c1=0.18, c2=0.2, d1=0.2)) and n == dict(
        unit=1, all=1
    ), (w, n)  # a2 has no branched trunk in its unit or task
    T2 = [t("a1", True, 2, 1), t("b1", True, 2, 1), t("a2", True, 2, 0, True)]
    T2[2]["unit"] = "z"
    n = collections.Counter()
    w = weights_unit(T2, 1.0, n)
    assert near(w, dict(a1=2 / 3, b1=1 / 3, a2=0)) and n == dict(task=1), (w, n)
    w = weights_task(T2, 1.0)
    assert near(w, dict(a1=0.5, b1=0.5, a2=0)), w
    print("SELFTEST weights by hand OK (pregrasp is eligible)")
    # 2. same code as the reviewed RoboCasa365 version; parity with calibrate.py when nothing is missing and the unit is the trunk; the untrained score is lb
    fn = lambda p: {
        x.name: ast.dump(x)
        for x in ast.parse(open(p, encoding="utf-8").read()).body
        if isinstance(x, ast.FunctionDef)
    }
    mine, rc = fn(os.path.abspath(__file__)), fn(U.C + "/robocasa365/cal_task.py")
    same = [f for f in ("weights", "find_tau") if mine[f] == rc[f]]
    assert len(same) == 2, same
    print("SELFTEST weights() and find_tau() are identical to the RoboCasa365 code")
    sys.path.insert(0, U.C + "/libero_pro/gate")
    import calibrate as CB

    for s in range(4):
        R, V, base = world("helps" if s % 2 else "zero", s)
        K = {r["meta"]["id"] for r in R}
        V = [v for v in V if v["id"] in K]
        order = list(dict.fromkeys(r["meta"]["id"] for r in R))
        X = CB.prep(R, base, "reward")
        b = (0.0, INF)
        for tt in [-INF] + sorted({x[2] for x in X}):
            lo, _ = CB.ci(X, tt)
            if lo > b[0] + 1e-12:
                b = (lo, tt)
        c = find_tau(
            rows(R, weights(V, base), "reward", "p"),
            {i: i for i in order},
            order,
            bound="pointwise",
        )
        assert (
            abs(c["lo"] - b[0]) < 1e-9
            and abs(c["value"] - CB.value(X, c["tau"])) < 1e-9
            and (c["tau"] == b[1] or abs(CB.ci(X, c["tau"])[0] - b[0]) < 1e-9)
        ), (c, b)
        r2 = [dict(r, la=[2 * x for x in r["lb"]]) for r in R]
        assert calibrate(r2, V, base, "reward") == calibrate(R, V, base, "logp")
    print("SELFTEST parity with calibrate.py (trunk unit) OK; score of the untrained arm = lb OK")
    # 3. worlds. Rates over seeds 0..N-1, no seed is picked
    N = 200
    al = tuple(range(U.NFOLD))
    rate = {}
    with multiprocessing.Pool(min(8, os.cpu_count() or 1)) as P:
        cnt = lambda kind, b, folds, gain=0.5, score="reward", N=N: sum(
            P.map(one, [(kind, s, folds, b, gain, score) for s in range(N)], 5)
        )
        for b in ("pointwise", "simultaneous"):
            for k in ("helps", "none", "zero", "task"):
                rate[b, k] = (100 * cnt(k, b, (0,)) / N, 100 * cnt(k, b, al) / N)
                print(
                    "WORLD %-5s %-12s finite tau in %% of %d worlds: 1 fold %.1f | 4 folds pooled %.1f"
                    % ((k, b, N) + rate[b, k]),
                    flush=True,
                )
        M = 4000
        big, ub = (
            100 * cnt("zero", "simultaneous", al, score=x, N=M) / M for x in ("reward", "logp")
        )
        print(
            "NO EFFECT AT ALL, 4 folds, simultaneous bound, %d worlds: finite tau trained arm %.1f%%, untrained arm %.1f%% (nominal 5%%, standard error %.1f)"
            % (M, big, ub, 100 * (0.05 * 0.95 / M) ** 0.5),
            flush=True,
        )
        for g in (0.05, 0.1, 0.2, 0.35):
            for b in ("pointwise", "simultaneous"):
                print(
                    "POWER share of states where retry helps %.2f, %-12s: finite tau with 1 fold %.0f%%, with 4 folds %.0f%%"
                    % (g, b, 100 * cnt("helps", b, (0,), g) / N, 100 * cnt("helps", b, al, g) / N),
                    flush=True,
                )
    ch = {
        "planted effect found (4 folds, both bounds)": min(
            rate["pointwise", "helps"][1], rate["simultaneous", "helps"][1]
        )
        >= 95,
        "slightly harmful action refused": max(rate["simultaneous", "none"]) <= 2,
        "no effect: finite tau in at most 6.5% of 4000 worlds": max(big, ub) <= 6.5,
        "task identity on unseen tasks: at most 8% of 200 worlds": rate["simultaneous", "task"][1]
        <= 8,
    }
    print("CHECKS", json.dumps(ch))
    # 4. refusals
    for f in (
        lambda: weights([t("a", True, 1, 0, True), t("b", False, 1, 1)], 0.5),
        lambda: weights([t("b", False, 1, 1)], 0.5),
        lambda: weights_unit([t("a", True, 1, 0, True), t("b", False, 1, 1)], 0.5),
        lambda: weights_unit([t("b", False, 1, 1)], 0.5),
    ):
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                f()
            except SystemExit:
                continue
            raise AssertionError("should refuse")
    if not all(ch.values()):
        stop("SELFTEST FAILED")
    print("CAL_SELFTEST_PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sb = ap.add_subparsers(dest="cmd")
    r = sb.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--run", nargs=2, action="append", required=True)
    r.add_argument("--partial", action="store_true")
    q = sb.add_parser("sensitivity")
    q.add_argument("--cal", required=True)
    sb.add_parser("selftest")
    a = ap.parse_args()
    dict(run=run, sensitivity=sensitivity, selftest=lambda a: selftest())[a.cmd or "selftest"](a)
