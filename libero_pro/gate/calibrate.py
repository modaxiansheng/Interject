"""Choose tau on held-out groups.  Usage: calibrate.py <scores.jsonl> <base success rate> <key prefix of the calibration files> [key prefix of the check files]
Value = p(chosen) - p(continue), weighted so that successful and failed trunks have the given base success rate of the plain policy.
tau maximises the lower 5% bootstrap bound of the value (trunks resampled); if no bound is positive, tau = inf (never intervene)."""
import json, sys, random
from uni_gate import choose
INF = float("inf")


def load(p, pre):
    R = [json.loads(l) for l in open(p) if l.endswith("\n")]
    return [r for r in R if r["key"].startswith(pre)]


def prep(R, base, kind):
    ids = {}
    for r in R: ids[r["meta"]["id"]] = bool(r["meta"]["official_success"])
    ns = sum(ids.values()); nf = len(ids) - ns; out = []
    for r in R:
        A = [json.loads(a["text"]) for a in r["actions"]]; p = [a["p"] for a in r["actions"]]
        s = [x - y for x, y in zip(r["la"], r["lb"])] if kind == "reward" else r["lb"]
        j, m = choose(A, s, -INF); c = next(i for i, a in enumerate(A) if a["action"] == "continue"); ok = ids[r["meta"]["id"]]
        npv = [i for i, a in enumerate(A) if a["action"] != "pregrasp"]
        w = (base / ns if ok else (1 - base) / nf) if ns and nf else 1 / len(ids)
        out.append((r["meta"]["id"], w, m if m is not None else -INF, p[j] - p[c], max(p[i] for i in npv) - p[c], ok, A[j]["action"], r["meta"]["ck"]))
    return out


def value(X, tau):
    """Only the first checkpoint above the threshold counts in each trunk (MAX_I = 1)."""
    v = 0.0; seen = set()
    for x in sorted(X, key=lambda x: x[7]):
        if x[2] > tau and x[0] not in seen: seen.add(x[0]); v += x[1] * x[3]
    return v


def ci(X, tau, n=500):
    by = {}
    for x in X: by.setdefault(x[0], []).append(x)
    pv = {i: value(b, tau) for i, b in by.items()}
    rng = random.Random(0); k = list(by); v = sorted(sum(pv[i] for i in rng.choices(k, k=len(k))) for _ in range(n)); return v[int(.05 * n)], v[int(.95 * n)]


def main():
    f, base, pre = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    for kind in ("reward", "logp"):
        X = prep(load(f, pre), base, kind); ts = sorted({x[2] for x in X if x[2] > -INF})
        best = (0.0, INF)
        for t in [-INF] + ts:
            lo, _ = ci(X, t)
            if lo > best[0]: best = (lo, t)
        t = best[1]; print(kind, "calib groups", len(X), "always %+.3f" % value(X, -INF), "tau0 %+.3f" % value(X, 0), "tau* %s value %+.3f lo %+.3f act %d" % (t, value(X, t), best[0], sum(x[2] > t for x in X)), "in-sample max(optimistic) %+.3f" % sum(max(x[1] * max(0, x[4]) for x in X if x[0] == i) for i in {x[0] for x in X}))
        if len(sys.argv) > 4:
            Y = prep(load(f, sys.argv[4]), base, kind)
            for nm, u in (("tau0", 0), ("tau*", t)): print("   check", len(Y), nm, "%+.3f" % value(Y, u), "ci [%+.3f,%+.3f]" % ci(Y, u), "act", sum(x[2] > u for x in Y), "act_on_ok", sum(x[2] > u and x[5] for x in Y))


if __name__ == "__main__": main()
