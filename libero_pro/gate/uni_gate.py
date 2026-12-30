"""The gate: when may the supervisor interrupt the policy. Pure functions, no simulator, no privileged information.
  When:   at the checkpoints of the adaptive rule used for data collection (time grid + stall), not at step 0 and not near the end; at most MAX_Q queries and MAX_I interventions per episode.
  What:   continue / retry / rephrase / subgoal. The old pregrasp needs object positions from the simulator and is not allowed here
          (cal2.py and closed_loop/uni_gate_vpg.py allow the camera-based pregrasp).
  Rule:   a* = best-scored action other than continue; intervene only if score(a*) - score(continue) > tau, otherwise continue. tau = inf is the plain policy.
  tau is chosen by calibrate.py on held-out groups of the training seeds; test episodes are never used."""
import json
VERSION = "uni_v1"; MAX_Q = 3; MAX_I = 1
ALLOWED = ("continue", "retry", "rephrase", "subgoal")


def strip_cands(cands):
    return {k: list(v) for k, v in (cands or {}).items() if k in ("rephrase", "subgoal")}


def choose(actions, scores, tau):
    """actions: list of action dicts with exactly one continue. Returns (index, margin or None). Ties go to the action listed first."""
    if len(actions) != len(scores): raise ValueError("length mismatch")
    if any(s != s for s in scores): raise ValueError("nan score")
    c = [i for i, a in enumerate(actions) if a["action"] == "continue"]
    if len(c) != 1: raise ValueError("need exactly one continue")
    alt = [i for i, a in enumerate(actions) if a["action"] in ALLOWED and a["action"] != "continue"]
    if not alt: return c[0], None
    j = max(alt, key=lambda i: (scores[i], -i)); m = scores[j] - scores[c[0]]
    return (j if m > tau else c[0]), m


def install(sup, tau, base_decide=None):
    """Wrap Supervisor.decide: for score requests drop the privileged candidates, score, then apply the threshold; other requests pass through."""
    old = base_decide or sup.decide

    def decide(q):
        mode = q.get("mode", "score")
        if mode == "ping": return dict(old(q), gate=VERSION, tau=tau)
        if mode != "score": return old(q)
        if q.get("oracle") is not None or q.get("goal_status"): raise ValueError("privileged input refused")
        r = old(dict(q, cands=strip_cands(q.get("cands"))))
        if r.get("error"): return r
        texts = list(r["scores"]); acts = [json.loads(t) for t in texts]; j, m = choose(acts, [r["scores"][t] for t in texts], tau)
        return dict(r, action=acts[j], raw_action=r["action"], margin=m, tau=tau, gate=VERSION)
    sup.decide = decide; return sup


def selftest():
    A = [{"action": "continue"}, {"action": "retry"}, {"action": "pregrasp", "object": "x"}, {"action": "rephrase", "instruction": "y"}]
    assert choose(A, [0, 1, 9, 2], 1.5) == (3, 2) and choose(A, [0, 1, 9, 2], 2) == (0, 2) and choose(A[:1], [0], 0) == (0, None)
    assert choose(A, [0, 2, 9, 2], 0)[0] == 1
    for bad in ((A, [0, float("nan"), 0, 0]), (A[1:], [0, 0, 0]), (A, [0])):
        try: choose(bad[0], bad[1], 0); raise SystemExit("should fail")
        except ValueError: pass

    class F:
        def decide(self, q):
            if q["mode"] == "ping": return {"ok": True}
            assert "pregrasp" not in q["cands"]
            return {"scores": {'{"action": "continue"}': 0.0, '{"action": "retry"}': 1.0}, "action": {"action": "retry"}}
    f = install(F(), 2.0); r = f.decide({"mode": "score", "cands": {"pregrasp": ["a"], "subgoal": []}})
    assert r["action"]["action"] == "continue" and r["raw_action"]["action"] == "retry" and f.decide({"mode": "ping"})["gate"] == VERSION
    try: f.decide({"mode": "score", "cands": {}, "oracle": {}}); raise SystemExit("should refuse")
    except ValueError: pass
    print("uni_gate selftest PASS")


if __name__ == "__main__": selftest()
