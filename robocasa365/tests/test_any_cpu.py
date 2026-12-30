"""CPU test of the rule tag stall_retry_any against the old stall_retry: the unchanged run_rcv.episode + real rc_sim Tracker / Runner / retry on the toy arm of test_rule_cpu.py
(same toy env, same 210 episodes); no simulator, no GPU, no server."""
import os, sys, types, zlib
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); RCD = os.path.dirname(H); sys.path[:0] = [os.path.join(RCD, "closed_loop")]
import run_rule as U, rc_sim as S, run_fix as RF; W = U.W
class Env:
    def __init__(s, sd): s.rng = np.random.RandomState(sd); s.x = s.rng.uniform(-.1, .1, 3); s.t = 0; s.won = s.rng.rand() < .5; s.goal = s.rng.randint(60, 900); r = s.rng; s.stuck = [(a, a + r.randint(40, 200)) for a in r.randint(0, 800, 3)]; s.env = types.SimpleNamespace(sim=None)
    def obs(s): return {**{k: np.zeros((2, 2, 3), np.uint8) + s.t % 251 for k in S.CAMERA_KEYS}, "state.end_effector_position_relative": s.x.copy(), "state.gripper_qpos": np.array([.04, -.04]), "state.base_position": np.zeros(3)}
    def step(s, a):
        s.t += 1; scripted = abs(a[7]) < .5; f = 0 if (not scripted and any(x <= s.t < y for x, y in s.stuck)) else 1; s.x = s.x + f * S.STEP_M * np.clip(a[:3], -1, 1); return s.obs(), 0, False, False, {"success": bool(s.won and s.t >= s.goal)}
sim = types.SimpleNamespace(PolicyState=S.PolicyState, Tracker=S.Tracker, proprio=S.proprio, stream_seed=S.stream_seed, snapshot=lambda g: (g.x.copy(), g.t), phys_digest=lambda g: zlib.crc32(g.x.tobytes() + bytes(str(g.t), "ascii")))
def rs(g, s): g.x, g.t = s[0].copy(), s[1]
sim.restore = rs
def infer(ps, instr, seed): a = np.random.RandomState(seed).uniform(-1, 1, (16, 12)).astype(np.float32); a[:, 7] = 1; return a
def run(uid, cap, sd, pol):
    a = types.SimpleNamespace(policy=pol, audit=0, to_state=lambda o: np.zeros(14, np.float32), trace=[], img=".", cand_port=0, loc_port=0, sup_port=0); g = Env(sd); rec = {"instruction": "pick the mug", "n_queries": 0, "n_interventions": 0, "interventions": [], "audit": 0}
    W.episode(a, None, sim, g, S.Runner(g, lambda x: x), infer, g.obs(), uid, cap, rec); return rec
W.VX.truth = lambda *x: {}; E = [("e%d" % i, [300, 450, 600, 750, 900, 1200, 1800][i % 7], i) for i in range(210)]; key = lambda r: (r["action_sha"], r["steps"], r["success"]); base = tuple(U.RULES); t0 = U.trigger0; LOG = []
def tlog(steps, shift, cap, stall, *a, **k):
    r = t0(steps, shift, cap, stall, *a, **k)
    if r: LOG.append((steps, r, bool(stall)))
    return r
# reference: a supervisor that always answers continue; logs (step, trigger label, detector value) of every query
W.query = lambda a, si, sim_, g, uid, steps, cap, i0, ps, tr, trig: (dict(U.NOASK), {"action": "continue"}, {"step": steps, "trigger": trig}); W.CL.query_trigger = tlog; ref = {}
for e in E: LOG.clear(); run(*e, "sup"); ref[e] = list(LOG)
def arm(rule):
    W.query, W.episode, W.identity, W.ask, W.control = U.query0, U.episode0, U.identity0, U.ask0, U.control0; W.CL.query_trigger = t0; U.RULES = base + ((RF.NEW,) if rule == RF.NEW else ()); U.install(rule)
    if rule == RF.NEW: RF.install_any(W)
    return {e: run(*e, "x") for e in E}
W.query = lambda a, si, sim_, g, uid, steps, cap, i0, ps, tr, trig: (_ for _ in ()).throw(AssertionError); plain = {e: run(*e, "plain") for e in E}
A = arm("stall_retry"); B = arm(RF.NEW); T = lambda r: [(i["step"], i["trigger"], i["executed"]) for i in r["interventions"]]; n = dict(same=0, differ=0, old_never=0, old_later=0, new_retry=0, old_retry=0, none=0); delay = []; ex = []
for e in E:
    z = ref[e]; fs = [i for i, x in enumerate(z) if x[2]]; a, b = A[e], B[e]; n["new_retry"] += b["n_interventions"]; n["old_retry"] += a["n_interventions"]
    want = [(s, t, "retry" if st else "continue") for s, t, st in (z[:fs[0] + 1] if fs else z)]; assert T(b) == want, (e, T(b), want)          # new rule = continue-loop queries up to the first query where the detector fired; retry there
    assert [i["stalled"] for i in b["interventions"]] == [x[2] for x in (z[:fs[0] + 1] if fs else z)] and b["arm"] == RF.NEW and b["rule"]["rule"] == RF.NEW
    assert tuple(b["control"][k] for k in ("action_sha", "steps", "success")) == key(plain[e])                                              # same-state control = plain run
    if not fs: assert key(a) == key(b) == key(plain[e]) and T(a) == T(b); n["none"] += 1; n["same"] += 1
    elif z[fs[0]][1] == "stall": assert key(a) == key(b) and T(a) == T(b); n["same"] += 1                                                   # detector first fires off the grid: both rules identical
    else:
        assert z[fs[0]][1] == "grid" and b["interventions"][-1].get("grid_and_stalled") and T(a)[:len(T(b))] == T(b)[:-1] + [(z[fs[0]][0], "grid", "continue")] and a["action_sha"] != b["action_sha"]; n["differ"] += 1
        if a["n_interventions"]: n["old_later"] += 1; delay.append(a["intervention_step"] - b["intervention_step"])
        else: n["old_never"] += 1
        if len(ex) < 3: ex.append((e[0], "cap", e[1], "old", T(a), "new", T(b)))
assert n["differ"] >= 1 and n["same"] > 5 and min(delay) > 0
print("PASS stall_retry_any on %d toy episodes: identical to stall_retry in %d (no detector hit at any query: %d), different in %d = the detector first fired at a grid query" % (len(E), n["same"], n["none"], n["differ"]))
print("     in those %d: old rule retried later in %d (median delay %d steps, range %d..%d) and never in %d; retries old %d, new %d" % (n["differ"], n["old_later"], sorted(delay)[len(delay) // 2], min(delay), max(delay), n["old_never"], n["old_retry"], n["new_retry"]))
for x in ex: print("     example", x)
W.query, W.episode, W.identity, W.ask, W.control = U.query0, U.episode0, U.identity0, U.ask0, U.control0; W.CL.query_trigger = t0; U.RULES = base; A2 = arm("stall_retry"); assert all(key(A2[e]) == key(A[e]) and T(A2[e]) == T(A[e]) for e in E); print("PASS the old tag stall_retry is unchanged after the new tag was used in the same process")
