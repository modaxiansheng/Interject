"""When to interrupt: the gate of gate/uni_gate.py plus the camera-only pregrasp ("vpregrasp").
Identical to uni_gate.py except: (1) the action {"action": "pregrasp", "object": <phrase>} is eligible, because here it is the camera-only action
(phrase named by Qwen from the instruction, located in camera RGB+depth; see pregrasp/vexec.py); (2) strip_cands keeps the candidate kind "vpregrasp"
and REFUSES a non-empty privileged "pregrasp" list (simulator object names) instead of silently dropping it.
Rule: at most MAX_Q queries and MAX_I interventions per episode; a* = best-scoring non-continue action; intervene only if
score(a*) - score(continue) > tau, otherwise continue.  tau = +inf  ->  never intervenes (identical to the plain policy).
Pure functions, no simulator, no privileged input.  Self-test: python uni_gate_vpg.py (also compares with uni_gate.choose on menus without pregrasp)."""
import json
VERSION = "uni_v1+vpg1"; MAX_Q = 3; MAX_I = 1
ALLOWED = ("continue", "retry", "rephrase", "subgoal", "pregrasp")
KINDS = ("rephrase", "subgoal", "vpregrasp")


def strip_cands(cands):
    cands = cands or {}
    if cands.get("pregrasp"): raise ValueError("privileged input refused: old simulator-name pregrasp candidates")
    return {k: list(v) for k, v in cands.items() if k in KINDS}


def choose(actions, scores, tau):
    """actions: list of action dicts (exactly one continue).  Returns (index, margin or None).  Ties: first listed wins."""
    if len(actions) != len(scores): raise ValueError("length mismatch")
    if any(s != s for s in scores): raise ValueError("nan score")
    c = [i for i, a in enumerate(actions) if a["action"] == "continue"]
    if len(c) != 1: raise ValueError("need exactly one continue")
    alt = [i for i, a in enumerate(actions) if a["action"] in ALLOWED and a["action"] != "continue"]
    if not alt: return c[0], None
    j = max(alt, key=lambda i: (scores[i], -i)); m = scores[j] - scores[c[0]]
    return (j if m > tau else c[0]), m


def install(sup, tau, base_decide=None):
    """Wrap Supervisor.decide: score requests pass strip_cands, then the gate; other requests are forwarded unchanged."""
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
    INF = float("inf")
    A = [{"action": "continue"}, {"action": "retry"}, {"action": "pregrasp", "object": "x"}, {"action": "rephrase", "instruction": "y"}]
    assert choose(A, [0, 1, 9, 2], 1.5) == (2, 9) and choose(A, [0, 1, 9, 2], 9) == (0, 9) and choose(A[:1], [0], 0) == (0, None)   # pregrasp is eligible
    assert choose(A, [0, 2, 2, 2], 0)[0] == 1                                                    # tie -> first listed
    assert choose(A, [5, 1, 9, 2], INF) == (0, 4) and choose(A, [5, 1, -9, 2], -INF) == (3, -3)   # tau=inf never, tau=-inf always (best alternative)
    for bad in ((A, [0, float("nan"), 0, 0]), (A[1:], [0, 0, 0]), (A, [0])):
        try: choose(bad[0], bad[1], 0); raise SystemExit("should fail")
        except ValueError: pass
    try:                                                                                          # same decisions as uni_gate on menus without pregrasp
        import os, sys, random
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gate")); import uni_gate as U0
        rng = random.Random(0); B = [A[0], A[1], A[3], {"action": "subgoal", "instruction": "z"}]; n = 0
        for _ in range(2000):
            k = rng.randint(1, 4); acts = B[:k]; rng.shuffle(acts)
            if not any(a["action"] == "continue" for a in acts): acts[0] = A[0]
            s = [round(rng.uniform(-3, 3), 1) for _ in acts]; t = rng.choice([-INF, -1.0, 0.0, 0.5, 2.0, INF])
            assert choose(acts, s, t) == U0.choose(acts, s, t); n += 1
        assert (U0.VERSION, U0.MAX_Q, U0.MAX_I) == ("uni_v1", MAX_Q, MAX_I); print("same as uni_gate.choose on %d random menus without pregrasp" % n)
    except ImportError: print("uni_gate.py not importable here: comparison skipped")

    class F:
        def decide(self, q):
            if q["mode"] == "ping": return {"ok": True}
            assert "pregrasp" not in q["cands"] and set(q["cands"]) <= set(KINDS)
            return {"scores": {'{"action": "continue"}': 0.0, '{"action": "retry"}': 1.0, '{"action": "pregrasp", "object": "bowl"}': 3.0}, "action": {"action": "pregrasp", "object": "bowl"}}
    f = install(F(), 2.0); r = f.decide({"mode": "score", "cands": {"vpregrasp": ['{"action": "pregrasp", "object": "bowl"}'], "subgoal": [], "junk": [1]}})
    assert r["action"] == {"action": "pregrasp", "object": "bowl"} and r["margin"] == 3.0 and f.decide({"mode": "ping"})["gate"] == VERSION
    assert install(F(), 3.0).decide({"mode": "score", "cands": {}})["action"] == {"action": "continue"}
    assert install(F(), INF).decide({"mode": "score", "cands": {}})["action"] == {"action": "continue"}
    for bad in ({"mode": "score", "cands": {}, "oracle": {}}, {"mode": "score", "cands": {}, "goal_status": True}, {"mode": "score", "cands": {"pregrasp": ["black bowl"]}}):
        try: f.decide(bad); raise SystemExit("should refuse")
        except ValueError: pass
    print("uni_gate_vpg selftest PASS")


if __name__ == "__main__": selftest()
