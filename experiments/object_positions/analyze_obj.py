"""P1 - P0: does the supervisor choose better on new tasks when it is told where the objects are?   analyze_obj.py selftest | run | run2
run: once, after all 12 runs of P0 (../transfer) and of P1 are DONE -> result_p1.json.   run2: P1 - P2, only after the verdict "helps" and all P2 runs -> result_p2.json.
Everything numerical is ../transfer/analyze.py, imported: Ep (gain, weights), find_tau (nested, tasks resampled), primary, Boot (2000 draws of the 32 tasks).  Both versions use the same draws.
VERDICT, in this order (PROTOCOL.md):
 1 P1 has fewer than 8 finite tau among its 12 (fold, seed) runs -> undetermined: even with the object state this training often finds no threshold; NOT "positions are useless"
   P0's finite tau do not block anything: a run with tau = inf never intervenes, is the plain VLA and gains 0, so the comparison goes on.  Both counts are reported.
   (Rule 1 as revised in the plan on 2026-12-25, before the freeze and before any result; the first version also asked for 8 finite tau of P0.)
 2 lower 95% bound of the difference > 0 -> knowing the object state helps; run P2          3 upper bound < +2 points -> it helps by less than 2 points          4 undetermined
Reported, never deciding: P1's own pass under the rule of the transfer experiment; secondary metrics; the same comparison without states that have coordinate text in a candidate."""
import json, os, sys
import numpy as np
import obj_common as O, analyze as A
C = O.C; V = {1: "undetermined: even with the object state, this training often finds no threshold (too few finite tau of P1)", 2: "knowing the object state helps", 3: "helps by less than 2 points", 4: "undetermined"}
MIN_FINITE = 8; SMALL = .02


def verdict(ci, finite_p1): return 1 if finite_p1 < MIN_FINITE else 2 if ci[1] > 0 else 3 if ci[2] < SMALL else 4      # ci = (point, low, high)


def fin(p): return sum(t < A.INF for t in p["taus"].values())


def main_part(X, Y, nb=A.NB):
    """X = reference (P0; P2 in run2), Y = P1: {(f, s): Ep}.  -> dict, the two primary() results, difference draws"""
    for k in X:
        a, b = X[k], Y[k]
        if a.ids != b.ids or not (np.array_equal(a.w, b.w) and np.array_equal(a.PC, b.PC, equal_nan=True) and np.array_equal(a.B, b.B, equal_nan=True)): raise SystemExit("the two versions do not have the same states and outcomes: %s" % (k,))
    p, r = A.primary(X, nb), A.primary(Y, nb); q = p["pool"][0]; v = [p["bt"].ratio(q.task, q.w, z["G"]) for z in (p, r)]; d = v[1] - v[0]; ci = [float(d[0])] + [float(x) for x in np.percentile(d[1:], [2.5, 97.5])]; f = (fin(p), fin(r))
    n = verdict(ci, f[1]); return dict(verdict=n, text=V[n], difference=[round(x, 5) for x in ci], reference_gain=p["gain"], p1_gain=r["gain"], finite_tau=dict(reference=f[0], p1=f[1]), state_blind_bar=r["bar"], p1_passes_lto_rule=r["justified"], reference_passes_lto_rule=p["justified"]), p, r


def auc_tasks(S, tasks):
    """AUC of the margin for "continue fails" inside every task and model; mean over the models.  nan: the task has no failure or no success."""
    def one(z, t): m = z.task == t; return A.auc_fail(z.sub(m), z.w[m]) if m.any() else np.nan
    return np.array([np.mean([one(S[f, s], t) for s in C.SEEDS for f in C.FOLDS if (S[f, s].task == t).any()]) for t in tasks])


def secondary(X, Y, p, r):
    bt = p["bt"]; T = sorted(bt.t); out = {}; S = dict(reference=X, p1=Y); D = {}
    pool = lambda Z, s: A.cat([Z[f, s] for f in C.FOLDS]); q = p["pool"][0]
    def put(n, a, b): out[n] = dict(reference=A.ci(a), p1=A.ci(b), difference=A.ci(b - a))
    a = {n: auc_tasks(Z, T) for n, Z in S.items()}; ok = ~np.isnan(a["p1"]) & ~np.isnan(a["reference"]); w = ok.astype(float)
    put("auc_within_task_mean_over_tasks", *[bt.ratio(T, w, np.nan_to_num(a[n])) for n in S]); out["auc_within_task_mean_over_tasks"]["tasks"] = int(ok.sum())
    g = lambda Z, t: bt.ratio(q.task, q.w, np.mean([A.gain(pool(Z, s), t)[0] for s in C.SEEDS], 0))
    put("best_non_continue_action_always_taken_first_checkpoint", g(X, -A.INF), g(Y, -A.INF)); put("best_action_with_continue_as_option_tau_0", g(X, 0.), g(Y, 0.))
    def every(Z):      # each state on its own, the episode weight for each of its states
        num = np.zeros(len(bt.D)); 
        for s in C.SEEDS: z = pool(Z, s); e, k = np.nonzero(z.M > -A.INF); num = num + bt.ratio(z.task[e], z.w[e], z.G[e, k]) / 3
        return num
    put("best_non_continue_action_mean_over_all_states", every(X), every(Y))
    def cells(Z, P, name):      # contributions to the pooled gain in points; they add up
        o = {}
        for (f, s), z in Z.items():
            g, k = A.gain(z, P["taus"][f, s])
            for i in np.flatnonzero(k >= 0):
                l = {"action": lambda: A.ACTS[z.act[i, k[i]]], "stalled": lambda: "stalled" if z.stall[i, k[i]] == 1 else "not stalled", "perturbation": lambda: A.PERT[z.pert[i]]}[name](); c = o.setdefault(l, [0, 0]); c[0] += z.w[i] * g[i] / 12; c[1] += 1 / 3
        return {l: dict(gain=round(float(c[0]), 5), interventions=round(c[1], 1)) for l, c in sorted(o.items())}
    out["by"] = {n: dict(reference=cells(X, p, n), p1=cells(Y, r, n)) for n in ("action", "stalled", "perturbation")}
    num = lambda t: t if abs(t) < A.INF else str(t)
    out["runs"] = {"f%d_s%d" % k: {n: dict(tau=num(P["taus"][k]), gain=round(float((Z[k].w * A.gain(Z[k], P["taus"][k])[0]).sum()), 5)) for n, Z, P in (("reference", X, p), ("p1", Y, r))} for k in X}
    return out


def load(root, frozen=True, pilot=True):
    """Out-of-task and validation score rows of one version, with the checks of run() in ../transfer/analyze.py."""
    F = C.folds(); d = root + "/runs/f%d_s%d"; R = {}
    miss = ["f%d_s%d" % k for k in A.RUNS if not os.path.exists(d % k + "/DONE")]
    if miss: raise SystemExit("%s: runs not finished: %s" % (os.path.basename(root), miss))
    pa = json.load(open(C.PILOT + "/train_meta.json"))["args"] if pilot else None
    for f, s in A.RUNS:
        m = json.load(open(d % (f, s) + "/train_meta.json"))["args"]
        if m["seed"] != s or not m["data"].endswith("/data/f%d" % f) or (pa and any(m.get(k) != pa.get(k) for k in set(m) | set(pa) if k not in ("data", "out", "seed"))): raise SystemExit("%s f%d_s%d: not the pilot recipe on its fold" % (root, f, s))
        for n, st, inn in (("out", "states_out", F[f]), ("val", "states_val", {t for g in C.FOLDS if g != f for t in F[g]})):
            S = root + "/data/f%d/%s.jsonl" % (f, st); r = A.rows_with_flag(d % (f, s) + "/%s.jsonl" % n, S); C.guard(r, inn, n); X = C.read(S)
            for x in r: x["coord"] = O.has_coord(X[int(x["key"].split("|")[-1])])
            R[n, f, s] = r
    return R


def eps(R, n, base, keep=lambda r: True): return {(f, s): A.Ep([r for r in R[n, f, s] if keep(r)], base) for f, s in A.RUNS}


def check_frozen(folder, name="FROZEN.txt"):
    for l in open(folder + "/" + name):
        if C.sha(os.path.join(folder, l.split()[1])) != l.split()[0]: raise SystemExit("%s differs from %s/%s" % (l.split()[1], folder, name))


def run(ref=O.LTO, new=O.OBJ + "/p1", out=O.OBJ + "/result_p1.json", frozen=True, nb=A.NB):
    if os.path.exists(out): raise SystemExit("%s exists: the analysis is done once" % os.path.basename(out))
    if frozen: check_frozen(O.LTO); check_frozen(O.OBJ)
    R0, R1 = load(ref, pilot=frozen), load(new, pilot=frozen); b = json.load(open(ref + "/data/base_rate.json")); base = b["base"]; X, Y = eps(R0, "out", base), eps(R1, "out", base)
    res, p, r = main_part(X, Y, nb); res["secondary"] = secondary(X, Y, p, r); nc = lambda z: not z["coord"]
    s = main_part(eps(R0, "out", base, nc), eps(R1, "out", base, nc), nb)[0]; s["states_removed"] = sum(z["coord"] for f in C.FOLDS for z in R1["out", f, 0]); res["without_coordinate_states"] = s
    res["p1_in_the_format_of_lto"] = A.analyse(Y, eps(R1, "val", base), (base, {int(k): v for k, v in b["by_fold"].items()}), nb)
    json.dump(res, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out); print(json.dumps(res, indent=1)); print("VERDICT:", res["text"]); return res


def run2():
    a = O.OBJ + "/result_p1.json"
    if not os.path.exists(a) or json.load(open(a))["verdict"] != 2: raise SystemExit("P2 is only analysed after the verdict 'helps' of P1 - P0")
    check_frozen(O.OBJ, "FROZEN_P2.txt"); r = run(O.OBJ + "/p2", O.OBJ + "/p1", O.OBJ + "/result_p2.json"); print("PAPER:", "the help comes from the actual positions" if r["difference"][1] > 0 else "better with object text added; the reason is not separated")


# ---------------------------------------------------------------- selftest: planted worlds
def rows(S, T, k, seed):
    """Synthetic scores of all runs: margin = k x true difference + noise(1).  k > 0 knows the state, 0 knows nothing, < 0 always prefers what harms."""
    R = {}
    for f, s in A.RUNS:
        r = np.random.default_rng([seed, f, s])
        for n, X in (("out", S[f]), ("val", [x for g in C.FOLDS if g != f for x in S[g] if x["meta"]["split"] == "val"])):
            R[n, f, s] = [dict(key="states_%s.jsonl|%d" % (n, i), meta=x["meta"], actions=x["actions"], la=[k * (v - T[x["meta"]["id"], x["meta"]["ck"]][0]) + r.normal() for v in T[x["meta"]["id"], x["meta"]["ck"]]], lb=[0.] * 6) for i, x in enumerate(X)]
    return R


def selftest():
    import contextlib, io, shutil, tempfile
    for a, w in ((((.03, .01, .05), 12), 2), (((.03, .01, .05), 7), 1), (((.03, .01, .05), 8), 2), (((.01, .001, .015), 8), 2), (((0., -.01, .019), 8), 3), (((0., 0., 0.), 12), 3), (((0., -.01, .02), 12), 4), (((0., 0., 0.), 0), 1)): assert verdict(*a) == w
    S, T = A.world(1, "state")
    for x in S.values():
        for y in x: y["meta"]["stalled_text"] = y["meta"]["trigger"] == "stall"
    show = lambda n, r, a, b: print("%-34s verdict %d (%s) | diff %s | finite tau %s | P1 passes lto %s | AUC in task %s -> %s" % (n, r["verdict"], r["text"], r["difference"], r["finite_tau"], r["p1_passes_lto_rule"], a["reference"][0], a["p1"][0])); Z = {}
    for n, k0, k1, sd in (("same scores", 6, 6, 0), ("equal models, other noise", 6, 6, 1), ("P1 better, both finite", 1.5, 8, 1), ("all tau inf", -6, -6, 1), ("P0 inf, P1 clearly works", -6, 6, 1), ("P0 works, P1 inf", 6, -6, 1)):
        X, Y = (eps(rows(S, T, k, q), "out", .6) for k, q in ((k0, 0), (k1, sd))); r, p, q = main_part(X, Y, 500); s = secondary(X, Y, p, q); show(n, r, s["auc_within_task_mean_over_tasks"], s["auc_within_task_mean_over_tasks"]); Z[n] = r, s
        assert abs(sum(c["gain"] for c in s["by"]["action"]["p1"].values()) - r["p1_gain"][0]) < 2e-4 and abs(r["difference"][0] - r["p1_gain"][0] + r["reference_gain"][0]) < 3e-5
    assert Z["same scores"][0]["difference"] == [0, 0, 0] and [Z[n][0]["verdict"] for n in Z if n != "equal models, other noise"] == [3, 2, 1, 2, 1] and Z["equal models, other noise"][0]["verdict"] in (3, 4) and Z["all tau inf"][0]["difference"] == [0, 0, 0] and Z["P0 inf, P1 clearly works"][0]["difference"][1] > 0 and Z["P0 inf, P1 clearly works"][0]["p1_passes_lto_rule"]
    z = Z["P0 inf, P1 clearly works"][0]; assert z["finite_tau"] == dict(reference=0, p1=12) and z["reference_gain"] == [0, 0, 0] and z["difference"] == z["p1_gain"]      # P0 never intervenes: the difference is P1's own gain
    # within-task AUC ignores what is only task identity: margin = constant per task
    q = A.Ep([dict(meta=dict(id="h|libero_goal_lan|%s%d" % (t, i), ck=60, task_key=t, official_success=bool(i % 2), trigger="grid", stalled_text=False), la=[0., m], lb=[0., 0.], actions=[dict(text=json.dumps(dict(action=a)), o2=[int(i < c)] * 2, p_all=float(i < c)) for a in ("continue", "retry")]) for t, m, c in (("t", 9., 1), ("u", -9., 9)) for i in range(10)], .5)
    X = {k: q for k in A.RUNS}; assert A.auc_fail(q, q.w) > .7 and np.allclose(auc_tasks(X, ["t", "u"]), .5)
    # files: refusals, once only, coordinate states
    os.makedirs(O.OBJ + "/tmp", exist_ok=True); d = tempfile.mkdtemp(prefix="selftest_", dir=O.OBJ + "/tmp")
    def refuses(word):
        try: go()
        except SystemExit as e: assert word in str(e), e; print("refused:", str(e)[:110]); return
        raise AssertionError("not refused: " + word)
    go = lambda: run(d + "/p0", d + "/p1", d + "/result.json", False, 300)
    try:
        for x in S.values(): [(y.pop("cell"), y["meta"].pop("stalled_text")) for y in x]
        S[2][0]["messages"][0]["content"] += "\n  {\"action\": \"subgoal\", \"instruction\": \"grasp it at offset (+8, -1, +0)\"}"
        for v, k in (("p0", 1.5), ("p1", 8)):
            R = rows(S, T, k, 7)
            for f in C.FOLDS:
                os.makedirs(d + "/%s/data/f%d" % (v, f))
                for n, X in (("out", S[f]), ("val", [x for g in C.FOLDS if g != f for x in S[g] if x["meta"]["split"] == "val"])): open(d + "/%s/data/f%d/states_%s.jsonl" % (v, f, n), "w").write("".join(json.dumps(x) + "\n" for x in X))
            json.dump(dict(base=.6, by_fold={f: .6 for f in C.FOLDS}), open(d + "/%s/data/base_rate.json" % v, "w"))
            for f, s in A.RUNS:
                o = d + "/%s/runs/f%d_s%d" % (v, f, s); os.makedirs(o); [open(o + "/%s.jsonl" % n, "w").write("".join(json.dumps(x) + "\n" for x in R[n, f, s])) for n in ("out", "val")]; json.dump(dict(args=dict(seed=s, data="/data/f%d" % f)), open(o + "/train_meta.json", "w"))
                if (v, f, s) not in (("p0", 3, 1), ("p1", 4, 2)): open(o + "/DONE", "w").close()
        refuses("p0: runs not finished: ['f3_s1']"); open(d + "/p0/runs/f3_s1/DONE", "w").close(); refuses("p1: runs not finished: ['f4_s2']"); open(d + "/p1/runs/f4_s2/DONE", "w").close()
        g = d + "/p1/runs/f5_s0/out.jsonl"; L = open(g).read(); open(g, "w").write(L[:L.rstrip("\n").rfind("\n") + 1]); refuses("not exactly the frozen states"); open(g, "w").write(L)
        with contextlib.redirect_stdout(io.StringIO()): r = go()
        assert r["verdict"] == 2 and r["without_coordinate_states"]["states_removed"] == 1 and len(r["secondary"]["runs"]) == 12; refuses("done once")
    finally: shutil.rmtree(d)
    print("ANALYZE_OBJ_SELFTEST_PASS")


if __name__ == "__main__": {"selftest": selftest, "run": run, "run2": run2}[sys.argv[1]]()
