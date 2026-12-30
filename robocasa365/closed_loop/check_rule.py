"""checks every record of a run from the log alone and prints counts.
  python check_rule.py <run dir> [<other run dir, e.g. one with the supervisor arm>]
  python check_rule.py --p-for-rate <target per-episode intervention rate> <arm dir> [<arm dir> ...]     which p gives that rate (see README)
Arms written by run_rule.py carry arm / rule / intervention_step / intervention_action; for arms written by the unchanged run_rcv.py (untrained, plain, the supervisor) the same four are DERIVED here by derive() and printed.
Lines that are not JSON (a half-written last line of a killed worker) are skipped and counted; voided episodes (program_error) are counted, never used."""
import collections, glob, json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import run_rule as U; W = U.W


def load(d):
    R = {}; void = junk = 0
    for f in sorted(glob.glob(os.path.join(d, "out_*.jsonl"))):
        for l in open(f):
            try: r = json.loads(l)
            except ValueError: junk += 1; continue
            if W.valid(r): R[r["id"]] = r
            else: void += 1
    return R, void, junk


def derive(r):
    """arm, rule parameters, intervention step, intervention action of ANY record. Rule arms: stored fields. run_rcv.py arms: policy 'plain' -> plain; policy 'sup' -> supervisor, 'untrained' iff the server identity says adapter_sha256 == 'base';
    parameters = tau, score mode and adapter hash from the server identity; intervention = the first (only) query whose executed action is not continue."""
    ex = [i for i in r["interventions"] if i["executed"] != "continue"]; st, ac = (ex[0]["step"], ex[0]["decision"]) if ex else (None, None)
    if r.get("arm"): return r["arm"], r["rule"], st, ac
    s = r["identity"].get("server")
    if r["policy"] == "plain": return "plain", {}, st, ac
    return ("untrained" if s["adapter_sha256"] == "base" else "supervisor"), {"tau": s["tau"], "score_mode": s["score_mode"], "adapter_sha256": s["adapter_sha256"], "max_q": s["max_q"], "max_i": s["max_i"]}, st, ac


def rate(p, Q): return sum(1 - (1 - p) ** q for q in Q) / len(Q)


def solve(t, Q):
    if rate(1.0, Q) < t: return None
    a, b = 0.0, 1.0
    for _ in range(60): m = (a + b) / 2; a, b = (m, b) if rate(m, Q) < t else (a, m)
    return round(b, 4)


def p_for_rate(t, dirs):
    """per-episode rate of random_action = mean over episodes of 1 - (1 - p)^Q, Q = number of query points the episode has when every answer is continue.
    Q is exact for an episode without an executed intervention (= n_queries); with an intervention at query j it is only known that j + 1 <= Q <= MAX_Q -> two bounds for p."""
    lo, hi = [], []
    for d in dirs:
        for r in load(d)[0].values():
            ex = [n for n, i in enumerate(r["interventions"]) if i["executed"] != "continue"]; lo.append(ex[0] + 1 if ex else r["n_queries"]); hi.append(W.UG.MAX_Q if ex else r["n_queries"])
    if not lo: sys.exit("no valid records")
    print("episodes", len(lo), "query points per episode: lower bound", dict(sorted(collections.Counter(lo).items())), "upper bound", dict(sorted(collections.Counter(hi).items())))
    print("target per-episode intervention rate %.4f -> p between %s (if every cut-off episode had %d query points) and %s (if none had more than seen); highest reachable rate (p = 1) %.4f .. %.4f" % (t, solve(t, hi), W.UG.MAX_Q, solve(t, lo), rate(1.0, lo), rate(1.0, hi)))


def main():
    D = {}; bad = []
    for O in sys.argv[1:]:
        for d in sorted(glob.glob(O + "/*/")):
            R, void, junk = load(d)
            if not R and not void and not junk: continue
            D[d] = R; I = [i for r in R.values() for i in r["interventions"]]; arms = {derive(r)[0] for r in R.values()}; par = {json.dumps(derive(r)[1], sort_keys=True) for r in R.values()}; n_int = sum(derive(r)[2] is not None for r in R.values())
            print("ARM", d, "arm", sorted(arms), "parameters", sorted(par), "valid", len(R), "voided", void, "non-JSON lines", junk, "success", sum(r["success"] for r in R.values()), "same-state control", sum(r["control"]["success"] for r in R.values()),
                  "queries", len(I), "triggers", dict(collections.Counter(i["trigger"] for i in I)), "executed", dict(collections.Counter(i["executed"] for i in I)), "identities", len({r["identity_sha256"] for r in R.values()}))
            print("   episodes with an intervention %d / %d = per-episode intervention rate %.4f" % (n_int, len(R), n_int / max(1, len(R))))
            if len(arms) > 1 or len(par) > 1 or len({r["identity_sha256"] for r in R.values()}) > 1: bad.append((d, "mixed arms / parameters / identities"))
            if "random_action" in arms and R:
                p = next(iter(R.values()))["rule"]["p"]; Q = [r["n_queries"] for r in R.values()]; nq = sum(i["draw"]["u"] < p for i in I)
                print("   random_action: p per query %s, queries with u < p %d / %d; expected rate for the query counts seen up to the draw: see --p-for-rate" % (p, nq, len(I)))
            F = [r["frame_health"] for r in R.values() if r.get("frame_health")]
            if F:
                c = collections.Counter(); mx = 0.0
                for f in F:
                    for ph in ("main", "control"):
                        for cam, x in f[ph].items(): c[ph + " frames"] += x["n"]; c[ph + " noisy"] += x["n_noisy"]; mx = max(mx, x["max"])
                dp = [f["depth"] for f in F if f["depth"]]
                print("   frame health:", dict(c), "largest measure", mx, "threshold", F[0]["noisy_above"], "episodes with a noisy frame", sum(any(x["n_noisy"] for ph in ("main", "control") for x in f[ph].values()) for f in F), "/", len(F),
                      "| depth:", {k: sum(x[k] for x in dp) for k in dp[0]} if dp else "not rendered in this arm")
            for r in R.values():
                q = r["interventions"]; ex = [i for i in q if i["executed"] != "continue"]; g = W.RC.ck_grid(r["horizon"]); k, pr, st, ac = derive(r)
                e = [len(ex) > 1, len(q) > 3, bool(ex) and q[-1] is not ex[0], bool(ex) and (r["control"]["fork"] != ex[0]["step"] and not r["audit"]), any(i["step"] % 16 for i in q), r["n_interventions"] != len(ex), r["n_queries"] != len(q)]
                if r.get("arm"): e += [r["intervention_step"] != st, r["intervention_action"] != ac, r["identity"]["rule"] != r["rule"], not r.get("frame_health") or not r["frame_health"]["main"]]
                else: e += [False] * 4
                if k != "fixed_retry": e += [any((i["trigger"] == "grid") != (i["step"] % g == 0) for i in q), any(r["horizon"] - i["step"] < 160 for i in q)]
                if k in ("stall_retry", "random_action"): e += [any(i["trigger"] == "stall" and not i["still"] for i in q)]
                if k == "stall_retry": e += [any(i["executed"] != ("retry" if i["trigger"] == "stall" else "continue") for i in q)]
                if k == "fixed_retry": e += [[(i["step"], i["executed"]) for i in q] != ([(g, "retry")] if r["steps"] > g or q else []), r["steps"] > g and not q, r["fixed_step"] != g]
                if k == "random_action":
                    for n, i in enumerate(q):
                        x, u, _ = U.draw(r["rule"]["rand_seed"], r["id"], n, r["rule"]["p"], i["draw"]["menu"]); e += [json.loads(x) != i["decision"], u != i["draw"]["u"], i["executed"] != i["decision"]["action"], (sum('"pregrasp"' in y for y in i["draw"]["menu"]) == 1) != i["vpg"]["pass"], (u < r["rule"]["p"]) != (i["executed"] != "continue")]
                if any(e): bad.append((d, r["id"], [n for n, y in enumerate(e) if y]))
                print("  ", k, r["id"], "horizon", r["horizon"], "steps", r["steps"], "success", r["success"], "control", r["control"]["success"], r["control"]["steps"], "intervention", st, json.dumps(ac, ensure_ascii=False) if ac else None,
                      [(i["step"], i["trigger"], "still" if i.get("still") else "", i["executed"], i["end_step"]) for i in q])
    env = {(r["env_sha256"]) for R in D.values() for r in R.values()}; ids = {frozenset(R) for R in D.values()}
    print("env identity shared by all arms:", len(env) <= 1, "| same episode ids in all arms:", len(ids) <= 1); print("RULE_CHECK", "FAIL %s" % bad if bad else "PASS"); sys.exit(1 if bad or len(env) > 1 else 0)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--p-for-rate"]: p_for_rate(float(sys.argv[2]), sys.argv[3:])
    else: main()
