"""Reads closed-loop rows (plain, supervisor / untrained, rule arms) and prints what the analysis needs. CPU, stdlib, reads only.
  python r_summary.py table <root> [<root> ...] [--tsv F]
      root = a directory with results/<config>/<label>/<task>.jsonl (for example $RT_RUNS/plain, $RT_RUNS/rules).
      One line per episode: arm, rule parameters, intervention step and action, success, steps, code hashes; then per arm: episodes, successes, queries,
      interventions, achieved per-episode and per-query intervention rate. Nothing is estimated: every value is copied from the row.
        arm            row["label"]  (none | <CL_SUP_TAG of a supervisor / untrained run> | <rule tag>)
        params         rule arm: row["identity"]["rule"]; supervisor / untrained: tau, adapter, adapter_sha256, score_mode of row["identity"]; plain: {}
        interv_step / interv_action   row["interventions"][0]: step, arm (vpregrasp is printed as pregrasp); empty when the episode had none
  python r_summary.py p <target per-episode rate> <root> <label>
      The per-query probability p of random_action whose EXPECTED per-episode intervention rate equals the target on the episodes of <label>:
      solves mean_i [1 - (1 - p)^Q_i] = target, Q_i = number of query times of episode i when nobody intervenes.
      <label> = an arm that never intervened (random_action p=0, or a supervisor run with tau=inf): Q_i = its n_queries, exact.
      <label> = none (plain rows): Q_i is bounded from steps and cap (grid checkpoints only <= Q_i <= every 50-step boundary from step 100), two values of p are printed.
      (The menu always holds retry, so a draw u < p always intervenes.)"""
import glob, json, os, sys


def rows(root, label=None):
    out = []
    for f in sorted(glob.glob("%s/results/*/%s/*.jsonl" % (root, label or "*"))):
        if f.endswith(".queries.jsonl"): continue
        for l in open(f, encoding="utf-8"):
            if not l.endswith("\n") or not l.strip(): continue      # a half-written last line is not a row
            out.append(json.loads(l))
    return out


def flat(r):
    d = r.get("identity") or {}; iv = r.get("interventions") or []; s = d.get("server") or {}
    if len(iv) > 1: raise SystemExit("more than one intervention in %s %s %s" % (r["task"], r["config"], r["seed"]))
    par = d.get("rule") if d.get("rule") else ({} if r["arm"] == "none" else {"tau": d.get("tau"), "adapter": d.get("adapter"), "adapter_sha256": d.get("adapter_sha256"), "score_mode": s.get("score_mode")})
    return dict(arm=r["label"], task=r["task"], config=r["config"], seed=r["seed"], params=par, interv_step=iv[0]["step"] if iv else None,
                interv_action={"vpregrasp": "pregrasp"}.get(iv[0]["arm"], iv[0]["arm"]) if iv else None, n_queries=r["n_queries"], success=bool(r["success"]), steps=r["steps"], cap=r["cap"],
                rollout_error=bool(r.get("rollout_error")), ident_sha=r.get("ident_sha"), plain_ident=d.get("plain_ident"), code=dict(d.get("code") or {}, **{"row:" + k: v for k, v in (r.get("code_sha") or {}).items()}))


def table(roots, tsv):
    fl = [flat(r) for root in roots for r in rows(root)]; keys = ("arm", "task", "config", "seed", "success", "steps", "cap", "n_queries", "interv_step", "interv_action", "rollout_error", "ident_sha", "plain_ident", "params", "code")
    line = lambda x: "\t".join(json.dumps(x[k], sort_keys=True) if isinstance(x[k], dict) else str(x[k]) for k in keys)
    if tsv:
        with open(tsv, "w") as f: f.write("\t".join(keys) + "\n" + "".join(line(x) + "\n" for x in fl))
    else:
        print("\t".join(keys[:-1]))
        for x in fl: print("\t".join(line(x).split("\t")[:-1]))
    print("ARM\tepisodes\tsuccess\tqueries\tinterventions\tper_episode_rate\tper_query_rate\tactions\tparams")
    for a in sorted({x["arm"] for x in fl}):
        g = [x for x in fl if x["arm"] == a]; n = len(g); q = sum(x["n_queries"] for x in g); i = sum(x["interv_step"] is not None for x in g); act = {}
        for x in g:
            if x["interv_action"]: act[x["interv_action"]] = act.get(x["interv_action"], 0) + 1
        print("%s\t%d\t%d\t%d\t%d\t%.4f\t%s\t%s\t%s" % (a, n, sum(x["success"] for x in g), q, i, i / n, "%.4f" % (i / q) if q else "-", json.dumps(act, sort_keys=True), json.dumps(g[0]["params"], sort_keys=True)))


def solve(Q, target):
    rate = lambda p: sum(1 - (1 - p) ** q for q in Q) / len(Q)
    if target > rate(1.0) + 1e-12: return None
    lo, hi = 0.0, 1.0
    for _ in range(80):
        m = (lo + hi) / 2; lo, hi = (m, hi) if rate(m) < target else (lo, m)
    return hi


def grid_bounds(r, grid=100, ck_min=100, min_left=100, chunk=50, max_q=3):
    """Query times of rt_common.ck_trigger on the plain trajectory: grid steps for sure, the other 50-step boundaries only if the stall detector fired there (not stored in a plain row)."""
    st = [s for s in range(ck_min, r["steps"], chunk) if r["cap"] - s >= min_left]
    return min(max_q, sum(s % grid == 0 for s in st)), min(max_q, len(st))


def pfor(target, root, label):
    R = rows(root, label)
    if not R: raise SystemExit("no rows of %s in %s" % (label, root))
    if label == "none":
        b = [grid_bounds(r) for r in R]; lo = solve([x[1] for x in b], target); hi = solve([x[0] for x in b], target)
        print("episodes %d; Q_i bounded from the plain rows: mean %.3f .. %.3f; episodes that can never be queried %d" % (len(R), sum(x[0] for x in b) / len(b), sum(x[1] for x in b) / len(b), sum(x[1] == 0 for x in b)))
        print("p between %s (every boundary is a query) and %s (grid queries only) for a per-episode rate of %g" % (lo, hi, target))
    else:
        if any(r["n_interv"] for r in R): raise SystemExit("REFUSE: %s intervened; Q_i is only known from an arm that never intervenes (or use the plain rows: label none)" % label)
        Q = [r["n_queries"] for r in R]; p = solve(Q, target)
        print("episodes %d; mean Q %.3f; episodes without any query %d; largest reachable rate %.4f" % (len(R), sum(Q) / len(Q), sum(q == 0 for q in Q), sum(q > 0 for q in Q) / len(Q)))
        print("p = %s for a per-episode rate of %g" % (p, target))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["table"] and len(a) > 1:
        tsv = a.pop(a.index("--tsv") + 1) if "--tsv" in a else None; a = [x for x in a if x != "--tsv"]; table(a[1:], tsv)
    elif a[:1] == ["p"] and len(a) == 4: pfor(float(a[1]), a[2], a[3])
    else: print(__doc__); sys.exit(2)
