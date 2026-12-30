"""Unified takeover gate with the camera-only pregrasp allowed (RoboTwin closed loop, 2026-12-24). Pure functions, no simulator, no privileged input.

Copy of libero_pro/gate/uni_gate.py with ONE difference: the action type "pregrasp" may take part in the decision when the caller
states that the candidate is the camera-only one (pregrasp_source == "camera": the phrase was named by Qwen from instruction + head RGB and the
planner feasibility pre-check passed). Without that statement pregrasp candidates are removed exactly as uni_gate does.
  timing   : the caller asks at the adaptive checkpoint steps of data generation (grid + stall); at most MAX_Q queries and MAX_I interventions per episode
  decision : a* = best-scoring non-continue action; intervene only if score(a*) - score(continue) > tau, else continue
             tau = +inf -> never intervenes (identical to the plain policy); tau = -inf -> always takes a* when the menu has a non-continue line
Self-test: python gate_vpg.py   (also cross-checks choose() against uni_gate.choose on menus without pregrasp when uni_gate is importable)"""
import json
VERSION = "uni_v1+vpg1"; MAX_Q = 3; MAX_I = 1
ALLOWED = ("continue", "retry", "rephrase", "subgoal", "pregrasp")
CAMERA = "camera"


def strip_cands(cands, pregrasp_source=None):
    keep = ("rephrase", "subgoal", "pregrasp") if pregrasp_source == CAMERA else ("rephrase", "subgoal")
    out = {k: list(v) for k, v in (cands or {}).items() if k in keep}
    if len(out.get("pregrasp") or []) > 1: raise ValueError("at most one camera-only pregrasp candidate")
    return out


def budget_ok(n_queries, n_interv):
    """May the caller ask again in this episode?"""
    return n_queries < MAX_Q and n_interv < MAX_I


def choose(actions, scores, tau):
    """actions: list of action dicts (exactly one continue). Returns (index, margin or None). Ties go to the earlier line."""
    if len(actions) != len(scores): raise ValueError("length mismatch")
    if any(s != s for s in scores): raise ValueError("nan score")
    c = [i for i, a in enumerate(actions) if a["action"] == "continue"]
    if len(c) != 1: raise ValueError("need exactly one continue")
    alt = [i for i, a in enumerate(actions) if a["action"] in ALLOWED and a["action"] != "continue"]
    if not alt: return c[0], None
    j = max(alt, key=lambda i: (scores[i], -i)); m = scores[j] - scores[c[0]]
    return (j if m > tau else c[0]), m


def install(sup, tau, base_decide=None):
    """Wrap Supervisor.decide like uni_gate.install; pregrasp candidates survive only with pregrasp_source == "camera"."""
    old = base_decide or sup.decide

    def decide(q):
        mode = q.get("mode", "score")
        if mode == "ping": return dict(old(q), gate=VERSION, tau=tau)
        if mode != "score": return old(q)
        if q.get("oracle") is not None or q.get("goal_status"): raise ValueError("privileged input refused")
        r = old(dict(q, cands=strip_cands(q.get("cands"), q.get("pregrasp_source"))))
        if r.get("error"): return r
        texts = list(r["scores"]); acts = [json.loads(t) for t in texts]; j, m = choose(acts, [r["scores"][t] for t in texts], tau)
        return dict(r, action=acts[j], raw_action=r["action"], margin=m, tau=tau, gate=VERSION)
    sup.decide = decide; return sup


def selftest():
    import random
    INF = float("inf")
    A = [{"action": "continue"}, {"action": "retry"}, {"action": "pregrasp", "object": "x"}, {"action": "rephrase", "instruction": "y"}]
    assert choose(A, [0, 1, 9, 2], 1.5) == (2, 9) and choose(A, [0, 1, 9, 2], 9) == (0, 9) and choose(A[:1], [0], 0) == (0, None)   # pregrasp is eligible here
    assert choose(A, [0, 2, 2, 2], 0)[0] == 1                                                                                    # tie -> earlier line
    assert choose(A, [5, 1, 9, 2], INF) == (0, 4) and choose(A, [5, 1, 2, 3], -INF) == (3, -2) and choose(A[:1], [0], -INF) == (0, None)
    for bad in ((A, [0, float("nan"), 0, 0]), (A[1:], [0, 0, 0]), (A, [0])):
        try: choose(bad[0], bad[1], 0); raise SystemExit("should fail")
        except ValueError: pass
    assert strip_cands({"pregrasp": ["a"], "subgoal": ["s"], "x": [1]}) == {"subgoal": ["s"]}
    assert strip_cands({"pregrasp": ["a"], "subgoal": ["s"]}, CAMERA) == {"pregrasp": ["a"], "subgoal": ["s"]}
    try: strip_cands({"pregrasp": ["a", "b"]}, CAMERA); raise SystemExit("should fail")
    except ValueError: pass
    assert budget_ok(0, 0) and budget_ok(2, 0) and not budget_ok(3, 0) and not budget_ok(1, 1)

    class F:
        def __init__(self): self.seen = []
        def decide(self, q):
            if q["mode"] == "ping": return {"ok": True}
            self.seen.append(q["cands"]); s = {'{"action": "continue"}': 0.0, '{"action": "retry"}': 1.0}
            if q["cands"].get("pregrasp"): s['{"action": "pregrasp", "object": "a"}'] = 3.0
            return {"scores": s, "action": {"action": "retry"}}
    f = install(F(), 2.0); r = f.decide({"mode": "score", "cands": {"pregrasp": ["a"], "subgoal": []}})
    assert "pregrasp" not in f.seen[-1] and r["action"]["action"] == "continue" and r["raw_action"]["action"] == "retry" and f.decide({"mode": "ping"})["gate"] == VERSION
    r = f.decide({"mode": "score", "cands": {"pregrasp": ["a"], "subgoal": []}, "pregrasp_source": CAMERA})
    assert f.seen[-1]["pregrasp"] == ["a"] and r["action"] == {"action": "pregrasp", "object": "a"} and r["margin"] == 3.0
    assert install(F(), INF).decide({"mode": "score", "cands": {"pregrasp": ["a"]}, "pregrasp_source": CAMERA})["action"] == {"action": "continue"}
    assert install(F(), -INF).decide({"mode": "score", "cands": {}})["action"] == {"action": "retry"}
    try: f.decide({"mode": "score", "cands": {}, "oracle": {}}); raise SystemExit("should refuse")
    except ValueError: pass
    # identical to uni_gate on every menu without pregrasp
    try:
        import os, sys
        for d in (os.environ.get("UNI_V1_DIR") or "", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "libero_pro", "gate")):
            if d and os.path.isfile(os.path.join(d, "uni_gate.py")): sys.path.insert(0, d); break
        import uni_gate as UG
    except ImportError:
        UG = None
    n = 0
    if UG is not None:
        assert (UG.MAX_Q, UG.MAX_I) == (MAX_Q, MAX_I) and set(ALLOWED) - set(UG.ALLOWED) == {"pregrasp"}
        rng = random.Random(0); kinds = [{"action": "retry"}, {"action": "rephrase", "instruction": "a"}, {"action": "subgoal", "instruction": "b"}, {"action": "rephrase", "instruction": "c"}]
        for _ in range(20000):
            acts = [{"action": "continue"}] + rng.sample(kinds, rng.randint(0, 4)); rng.shuffle(acts)
            sc = [rng.choice([0.0, 1.0, -1.0, rng.uniform(-5, 5)]) for _ in acts]; tau = rng.choice([INF, -INF, 0.0, rng.uniform(-3, 3)])
            assert choose(acts, sc, tau) == UG.choose(acts, sc, tau); n += 1
    print("gate_vpg selftest PASS (cross-check against uni_gate on %d random menus%s)" % (n, "" if UG is not None else ": uni_gate not importable, SKIPPED"))


if __name__ == "__main__": selftest()
