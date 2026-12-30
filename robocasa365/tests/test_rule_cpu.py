"""CPU test: the unchanged run_rcv.episode + real rc_sim Tracker / Runner / retry on a toy arm with random standstills; no simulator, no GPU, no server."""
import collections, copy, json, os, sys, types, zlib
import numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(H, "closed_loop")); import run_rule as U, rc_sim as S; W = U.W
class Env:
    def __init__(s, sd): s.rng = np.random.RandomState(sd); s.x = s.rng.uniform(-.1, .1, 3); s.t = 0; s.won = s.rng.rand() < .5; s.goal = s.rng.randint(60, 900); r = s.rng; s.stuck = [(a, a + r.randint(40, 200)) for a in r.randint(0, 800, 3)]; s.env = types.SimpleNamespace(sim=None)
    def obs(s): return {**{k: np.zeros((2, 2, 3), np.uint8) + s.t % 251 for k in S.CAMERA_KEYS}, "state.end_effector_position_relative": s.x.copy(), "state.gripper_qpos": np.array([.04, -.04]), "state.base_position": np.zeros(3)}
    def step(s, a):
        s.t += 1; scripted = abs(a[7]) < .5; f = 0 if (not scripted and any(x <= s.t < y for x, y in s.stuck)) else 1; s.x = s.x + f * S.STEP_M * np.clip(a[:3], -1, 1); return s.obs(), 0, False, False, {"success": bool(s.won and s.t >= s.goal)}
sim = types.SimpleNamespace(PolicyState=S.PolicyState, Tracker=S.Tracker, proprio=S.proprio, stream_seed=S.stream_seed, snapshot=lambda g: (g.x.copy(), g.t), phys_digest=lambda g: zlib.crc32(g.x.tobytes() + bytes(str(g.t), "ascii")))
def rs(g, s): g.x, g.t = s[0].copy(), s[1]
sim.restore = rs
def infer(ps, instr, seed): a = np.random.RandomState(seed).uniform(-1, 1, (16, 12)).astype(np.float32); a[:, 7] = 1; return a
def run(uid, cap, sd, pol, audit=0):
    a = types.SimpleNamespace(policy=pol, audit=audit, to_state=lambda o: np.zeros(14, np.float32), trace=[], img="/tmp", cand_port=0, loc_port=0, sup_port=0); g = Env(sd); rec = {"instruction": "pick the mug", "n_queries": 0, "n_interventions": 0, "interventions": [], "audit": audit}
    W.episode(a, None, sim, g, S.Runner(g, lambda x: x), infer, g.obs(), uid, cap, rec); assert a.policy == pol; return rec
def cont(a, si, sim_, g, uid, steps, cap, i0, ps, tr, trig): return dict(U.NOASK), {"action": "continue"}, {"step": steps, "trigger": trig}
W.VX.truth = lambda *x: {}; seen = []; q0 = U.query0
E = [("e%d" % i, [300, 450, 600, 750, 900, 1200, 1800][i % 7], i) for i in range(210)]; key = lambda r: (r["action_sha"], r["steps"], r["success"])
W.query = cont; ref = {e: run(*e, "sup") for e in E}; plain = {e: run(*e, "plain") for e in E}
assert all(key(ref[e]) == key(plain[e]) for e in E); T = lambda r: [(i["step"], i["trigger"]) for i in r["interventions"]]
def arm(rule, **k): W.query, W.episode, W.identity, W.ask = U.query0, U.episode0, U.identity0, U.ask0; U.install(rule, **k); return {e: run(*e, "x") for e in E}
# stall_retry
A = arm("stall_retry"); n = ng = 0
for e in E:
    r, z = A[e], T(ref[e]); st = [i for i, x in enumerate(z) if x[1] == "stall"]; want = z[:st[0] + 1] if st else z; assert T(r) == want, (e, T(r), want)
    assert r["intervention_step"] == (want[-1][0] if st else None) and r["n_interventions"] == bool(st) and all(i["executed"] == ("retry" if i["trigger"] == "stall" else "continue") for i in r["interventions"])
    assert tuple(r["control"][k] for k in ("action_sha", "steps", "success")) == key(plain[e]); n += bool(st); ng += bool(st) and want[0][1] == "grid"
    if not st: assert key(r) == key(plain[e])
    else: assert r["action_sha"] != plain[e]["action_sha"]
assert 20 < n < len(E) and ng > 5; print("PASS stall_retry: same query points as the always-continue supervisor loop up to the first stall in %d episodes (%d retried, %d of them after a grid query); control = plain run" % (len(E), n, ng))
# fixed_retry
A = arm("fixed_retry"); by = collections.defaultdict(set); m = 0
for e in E:
    r = A[e]; g = W.RC.ck_grid(e[1]); alive = plain[e]["steps"] > g; assert r["intervention_step"] == (g if alive else None) and len(r["interventions"]) == alive; m += alive
    if alive: by[e[1]].add(g); assert g in [x[0] for x in T(ref[e])] or ref[e]["n_queries"] == 3
assert all(len(v) == 1 for v in by.values()); print("PASS fixed_retry: %d retries, step per horizon %s" % (m, {k: min(v) for k, v in sorted(by.items())}))
# random_action through the unchanged run_rcv.query with toy proposer / localiser
sys.modules["mujoco"] = types.ModuleType("mujoco"); sys.modules["vcl_common"] = types.SimpleNamespace(RenderGuard=lambda *a: types.SimpleNamespace(restore=lambda: {"sim_state_unchanged": True}))
W.G.save_imgs = lambda *a, **k: {}; W.RC.make_candidates_rc = lambda src, i, o, nr, ns, port, seed: ({"rephrase": ["take the mug %d" % (seed % 7)], "subgoal": ["go to the mug"] if seed % 2 else []}, [], {})
W.VX.decide = lambda g, i, p, s: {"pass": zlib.crc32(s.encode()) % 2 == 0, "phrase": "mug", "why": None, "target_base": [0, 0, 0]}; W.VX.execute = lambda run, ps, tr, st, end, t, pr: (ps.plan.clear(), run.release(ps, tr, st, end))[1] + ({},); Env.env = None
class SimNS: pass
def mk(): m = types.SimpleNamespace(_model=0); return types.SimpleNamespace(sim=types.SimpleNamespace(model=m, data=types.SimpleNamespace(_data=0)))
i0 = Env.__init__
def init(s, sd): i0(s, sd); s.env = mk()
Env.__init__ = init
A0 = arm("random_action", p=0.0, seed=0); assert all(key(A0[e]) == key(plain[e]) and T(A0[e]) == T(ref[e]) for e in E); A1 = arm("random_action", p=1.0, seed=0); c = collections.Counter()
for e in E:
    assert len(A1[e]["interventions"]) == bool(T(ref[e])) and (not T(ref[e]) or T(A1[e])[0] == T(ref[e])[0])
    for i in A1[e]["interventions"]: c[i["executed"]] += 1; assert W.SC.action_text(i["decision"]) in i["draw"]["menu"]
B = arm("random_action", p=.3, seed=5); B2 = arm("random_action", p=.3, seed=5); B3 = arm("random_action", p=.3, seed=6); d = lambda X: [(e, i["step"], i["decision"], i["draw"]["u"]) for e in E for i in X[e]["interventions"]]
assert d(B) == d(B2) != d(B3); x = sum(U.draw(1, "id%d" % i, 0, .3, ['{"action": "continue"}', '{"action": "retry"}'])[1] < .3 for i in range(20000)) / 20000; assert abs(x - .3) < .015
k = collections.Counter(U.draw(1, "id%d" % i, 0, 1., ['{"action": "continue"}'] + ['{"action": "subgoal", "instruction": "%d"}' % j for j in range(4)])[0] for i in range(20000)); assert all(abs(v / 20000 - .25) < .015 for v in k.values()) and len(k) == 4
print("PASS random_action: p=0 equals plain, p=1 acts at the first query, repeatable, seed matters, rate %.4f at p=0.3; executed at p=1: %s" % (x, dict(c)))
arm("stall_retry")
for f in (lambda: W.ask("supervisor", 1, {}), lambda: W.ask("proposer", 1, {})):
    try: f(); raise AssertionError
    except W.Stop as x: assert x.code == 4
print("PASS stall_retry refuses any language model server call")
