"""Query times: check that data generation and closed loop use the same rule. CPU only, no simulator.
On the same (synthetic) trajectory:
  - data generation trunk: gen_branches_rc.trunk_trigger collects checkpoint candidates -> GB.select_checkpoints picks at most 3 (real code path);
  - supervisor arm of the closed loop: closed_loop_rc.query_trigger decides the query steps (all answers continue; and with interventions).
Checks: (1) if all answers are continue, the query steps equal the checkpoint candidates of data generation; (2) the selected checkpoints are a subset of the query steps;
(3) both distributions over the quarters of the horizon (printed) reach the second half; an earlier rule (fixed 96-step grid + first 3 queries per episode) covers only the beginning of long tasks;
(4) at most 3 interventions other than continue, continue does not count, no query after the limit; no query inside a subgoal window."""
import os, sys, zlib

T = os.path.dirname(os.path.abspath(__file__)); S = os.path.dirname(T); sys.path[:0] = [os.path.join(S, "collect"), os.path.join(S, "closed_loop")]
import rc_common as RC  # noqa: E402
RC.patch_sup_common()
import gen_branches as GB  # noqa: E402
import gen_branches_rc as G  # noqa: E402
import closed_loop_rc as CL  # noqa: E402

STALL_WIN = 48; n_ok = 0


def ok(c, msg):
    global n_ok
    if not c: raise SystemExit("FAIL: " + msg)
    n_ok += 1


def stall_mask(cap, seed):
    """Synthetic trajectory: blocks of 16 steps, about 25% of the blocks stand still (in runs), decided by the seed."""
    m = []; st = False
    for b in range(cap // 16 + 1):
        h = zlib.crc32(("%d|%d" % (seed, b)).encode()) % 100
        st = (h < 60) if st else (h < 12)
        m.append(st)
    return lambda step: m[step // 16] and m[max(0, step - STALL_WIN) // 16]


def stalled(step, last_ck, sm):   # same structure as rc_sim.Tracker.stalled: no movement in the last 48 steps and at least 48 steps since the last checkpoint
    return step >= STALL_WIN and step - last_ck >= STALL_WIN and sm(step)


def gen_trunk(cap, sm):
    cands = []; last_ck = -10 ** 9
    for step in range(0, cap, 16):
        trig = G.trunk_trigger(step, stalled(step, last_ck, sm), cap)
        if trig: cands.append({"step": step, "trigger": trig, "stalled": bool(stalled(step, last_ck, sm))}); last_ck = step
    sel = [cands[i]["step"] for i in GB.select_checkpoints(cands, maxck=G.MAXCK, adaptive=True, min_gap=G.MIN_GAP)]
    return [c["step"] for c in cands], sel


def cl_episode(cap, sm, decide=lambda q: "continue", max_interv=3):
    q = []; last_ck = -10 ** 9; n_int = 0; sub_until = -1; step = 0; decisions = []
    while step < cap:
        if step == sub_until: sub_until = -1
        trig = CL.query_trigger(step, 0, cap, stalled(step, last_ck, sm), sub_until, n_int, len(q), max_interv)
        if trig:
            last_ck = step; q.append(step); d = decide(len(q) - 1); decisions.append(d)
            if d != "continue": n_int += 1
            if d == "subgoal": sub_until = step + G.SUBH
        step += 16
    return q, n_int, decisions


def quart(xs, cap):
    h = [0, 0, 0, 0]
    for x in xs: h[min(3, int(4 * x / cap))] += 1
    return h


HZ = [300, 450, 600, 900, 1200, 1500, 1809, 2400, 3000]
tot = {"gen_sel": [0, 0, 0, 0], "cl_q": [0, 0, 0, 0], "old_cl": [0, 0, 0, 0]}; rel = {"gen_sel": [], "cl_q": [], "old_cl": []}
for cap in HZ:
    for sd in range(40):
        sm = stall_mask(cap, sd)
        cands, sel = gen_trunk(cap, sm); q, _, _ = cl_episode(cap, sm)
        ok(q == cands, "h=%d s=%d closed-loop queries == generation candidates %s vs %s" % (cap, sd, q, cands))
        ok(set(sel) <= set(q) and len(sel) <= 3, "selected subset of queries")
        old = [s for s in range(0, cap, 16) if GB.ck_trigger(s, stalled(s, -10 ** 9, sm), cap, grid=96, min_left=G.MIN_LEFT, adaptive=True)][:3]
        for k_, xs in (("gen_sel", sel), ("cl_q", q), ("old_cl", old)):
            for i, v in enumerate(quart(xs, cap)): tot[k_][i] += v
            rel[k_] += [x / cap for x in xs]
        if cap >= 600:
            ok(max(q) / cap >= 0.6, "closed loop reaches late part h=%d %s" % (cap, q))
        # with interventions: always retry -> queries stop after the third answer other than continue
        q2, n2, d2 = cl_episode(cap, sm, decide=lambda i: "retry")
        ok(n2 == min(3, len(q)) and len(q2) == min(3, len(q)), "interventions capped at 3")
        # continue does not count: all continue, intervention only at the end
        q3, n3, d3 = cl_episode(cap, sm, decide=lambda i: "continue" if i < len(q) - 1 else "rephrase")
        ok(len(q3) == len(q) and n3 == (1 if q else 0), "continue queries are not capped")
        # no query inside a subgoal window
        q4, _, _ = cl_episode(cap, sm, decide=lambda i: "subgoal")
        ok(all(b - a >= G.SUBH for a, b in zip(q4, q4[1:])), "no query inside subgoal window %s" % q4)
mean = lambda v: sum(v) / max(1, len(v))
print("QUARTILE_COUNTS (0-25%,25-50%,50-75%,75-100% of horizon):", tot)
print("MEAN_REL_POS gen_selected %.3f  closed_loop_queries %.3f  old_rule_closed_loop %.3f" % (mean(rel["gen_sel"]), mean(rel["cl_q"]), mean(rel["old_cl"])))
print("MAX_REL_POS  gen_selected %.3f  closed_loop_queries %.3f  old_rule_closed_loop %.3f" % (max(rel["gen_sel"]), max(rel["cl_q"]), max(rel["old_cl"])))
late = lambda v: sum(1 for x in v if x >= 0.5) / max(1, len(v))
print("LATE_HALF_FRAC gen_selected %.3f  closed_loop_queries %.3f  old_rule_closed_loop %.3f" % (late(rel["gen_sel"]), late(rel["cl_q"]), late(rel["old_cl"])))
ok(late(rel["gen_sel"]) > 0.25 and late(rel["cl_q"]) > 0.25 and late(rel["old_cl"]) < 0.1, "both cover the late half; old rule does not")
ok(mean(rel["cl_q"]) > 0.35 and mean(rel["gen_sel"]) > 0.35 and mean(rel["old_cl"]) < 0.3, "distributions")
ok(abs(mean(rel["cl_q"]) - mean(rel["gen_sel"])) < 0.1, "generation vs closed-loop mean relative position within 0.1")

# ================================================================ loop level: closed_loop_rc.episode_loop (the loop that run uses) + mock Runner
# synthetic simulation: the end effector moves 1 cm per step, not in standstill blocks; real rc_sim.Runner / PolicyState / Tracker (only the gym environment and the policy are mocked).
# checkpoint candidates of the data generation trunk: collected on the same trajectory with the same structure as the trunk loop of gen_branches_rc.run (block borders, tr.stalled, trunk_trigger).
import argparse  # noqa: E402
import numpy as np  # noqa: E402
import rc_sim  # noqa: E402


class MockEnv:
    def __init__(self, cap, seed, success_at=None):
        self.t = 0; self.success_at = success_at; self.eef = np.zeros(3)
        self.m = [zlib.crc32(("loop|%d|%d" % (seed, b)).encode()) % 100 < 30 for b in range(cap // 16 + 400)]
    def obs(self):
        o = {"state.end_effector_position_relative": self.eef.copy(), "state.gripper_qpos": np.array([0.04, 0.04]), "state.base_position": np.zeros(3)}
        for k in rc_sim.CAMERA_KEYS: o[k] = np.zeros((2, 2, 3), np.uint8)
        return o
    def step(self, a):
        if not self.m[self.t // 16]: self.eef = self.eef + np.array([0.01, 0.0, 0.0])
        self.t += 1
        return self.obs(), 0.0, False, False, {"success": self.success_at is not None and self.t >= self.success_at}


def mk(cap, seed, success_at=None):
    env = MockEnv(cap, seed, success_at); obs = env.obs()
    R = argparse.Namespace(runner=rc_sim.Runner(env, lambda a: a), stream_seed=rc_sim.stream_seed)
    ps = rc_sim.PolicyState(obs, G.OBS_H, G.OBS_I, lambda o: np.zeros(14, np.float32)); tr = rc_sim.Tracker(obs)
    return env, R, ps, tr, rc_sim.proprio(obs)[0].copy()


def infer(ps, instr, seed): return [np.zeros(12, np.float32) for _ in range(G.REPLAN)]


def gen_cands_loop(cap, seed):
    env, R, ps, tr, home = mk(cap, seed); steps = 0; cands = []; last_ck = -10 ** 9; ok_t = False
    while steps < cap and not ok_t:
        if not ps.plan:
            stall = tr.stalled(steps, last_ck); trig = G.trunk_trigger(steps, stall, cap)
            if trig: cands.append({"step": steps, "trigger": trig, "stalled": bool(stall)}); last_ck = steps
            ps.plan.extend(infer(ps, "x", 0)); tr.n_calls += 1
        _, ok_t, dn = R.runner.step(ps.plan.popleft(), ps, tr); steps += 1
    sel = [cands[i]["step"] for i in GB.select_checkpoints(cands, maxck=G.MAXCK, adaptive=True, min_gap=G.MIN_GAP)]
    return [c["step"] for c in cands], sel


def cl_loop(cap, seed, policy="sup", decide=lambda i: "continue", success_at=None):
    env, R, ps, tr, home = mk(cap, seed, success_at)
    a = argparse.Namespace(policy=policy, max_interventions=3, max_queries=0, cand_source="rule", sup_port=0)
    rec = {"n_queries": 0, "n_interventions": 0, "interventions": [], "n_sup_failures": 0}
    cand = lambda *x, **k: ({"rephrase": ["r"], "subgoal": ["s"]}, {}, {})
    def dec(a_, instr, ob, cands):
        k = decide(rec["n_queries"]); act = {"action": k}
        if k in ("rephrase", "subgoal"): act["instruction"] = "do it"
        return act, "supervisor_score", 0.0, None
    steps, okk = CL.episode_loop(a, "ep|loop|%d" % seed, cap, "task", R, ps, tr, home, infer, rec, cand_fn=cand, decide_fn=dec)
    return steps, okk, rec


n_loop = 0
for cap in (300, 600, 1200, 1809, 3000):
    for sd in range(12):
        cands, sel = gen_cands_loop(cap, sd)
        st, okk, rec = cl_loop(cap, sd); q = [iv["step"] for iv in rec["interventions"]]
        ok(st == cap and not okk, "loop runs to horizon")
        ok(q == cands, "loop-level: closed-loop query steps == generation candidates h=%d s=%d %s vs %s" % (cap, sd, q, cands))
        ok(set(sel) <= set(q), "loop-level: selected checkpoints subset of queries")
        ok(rec["n_interventions"] == 0 and rec["n_queries"] == len(q), "all continue -> no intervention counted")
        # arm without supervisor: no query, same number of steps
        st0, _, rec0 = cl_loop(cap, sd, policy="none"); ok(st0 == cap and rec0["n_queries"] == 0, "none arm never queries")
        # always retry: 3 interventions, 3 queries; queries after a retry are still at block borders (aligned to 16 relative to the end of the retry)
        st2, _, rec2 = cl_loop(cap, sd, decide=lambda i: "retry"); iv2 = rec2["interventions"]
        ok(rec2["n_interventions"] == min(3, len(iv2)) and len(iv2) <= 3 and all(v["executed"] == "retry" for v in iv2), "retry capped at 3")
        for v0, v1 in zip(iv2, iv2[1:]):
            ok((v1["step"] - v0["interv_end_step"]) % G.REPLAN == 0 and v1["step"] > v0["interv_end_step"], "query after retry on shifted block boundary")
        # continue does not count towards the limit: all continue, one rephrase at the end
        nq = len(q)
        st3, _, rec3 = cl_loop(cap, sd, decide=lambda i: "continue" if i < nq - 1 else "rephrase")
        ok(rec3["n_queries"] == nq and rec3["n_interventions"] == (1 if nq else 0), "continue answers not capped (loop level)")
        # subgoal: no query inside the window
        _, _, rec4 = cl_loop(cap, sd, decide=lambda i: "subgoal"); q4 = [v["step"] for v in rec4["interventions"]]
        ok(all(b - a_ >= G.SUBH for a_, b in zip(q4, q4[1:])) and len(q4) <= 3, "no query inside subgoal window (loop level) %s" % q4)
        # success in the middle: the episode ends at once, no query after it
        sa = cap // 2 + 5; st5, ok5, rec5 = cl_loop(cap, sd, success_at=sa)
        ok(ok5 and st5 == sa and all(v["step"] < sa for v in rec5["interventions"]), "stops at success")
        n_loop += 1
print("LOOP_LEVEL_OK %d episodes x 6 variants" % n_loop)
print("RC_TIMING_OK", n_ok)
