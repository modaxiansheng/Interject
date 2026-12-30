"""CPU test of the closed loop, no model, no simulator: python tests/test_closed_loop_cpu.py
Needs numpy only; runs the real prompt / gate / request / resume code with a fake scorer.  Uses the local ports 47993-47996."""
import json, os, sys, threading, time
H = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "libero_pro", "closed_loop"); sys.path.insert(0, H)
os.environ.update(UNI_TAU="1.0", VIS_MODE="text"); os.environ.pop("VCL_TEST_BONUS", None)
import numpy as np
import vcl_serve as S, vcl_common as VC, uni_gate_vpg as UG
import sup_common as SC, strict_lp_vpg as SV
INF = float("inf"); UG.selftest()
hist = [np.array([0.0, 0.0, 1.0 + 0.001 * i]) for i in range(61)]
ob = VC.clean_obs(60, 220, hist, 12, 1, 1.0); VC.check_obs(ob)
full = {"progress": dict(ob["progress"]), "gripper": {"closed": True, "width": 0.0}, "eef": [0, 0, 1.0], "holding": "bowl_1",
        "objects": {"bowl_1": {"pos": [0, 0, 1], "rel": [0, 0, 0], "dist": 0.06, "lift": 0.1}}, "scene": {"names": {"bowl_1": "black bowl"}, "movable": ["bowl_1"]}}
vp = '{"action": "pregrasp", "object": "black bowl"}'
cands = {"rephrase": ["place the bowl on the plate"], "subgoal": ["grasp the bowl"], "vpregrasp": [vp]}
ins = "put the bowl on the plate"
# 1) serving prompt (clean obs) == training prompt (builder passes the full privileged obs through the same function)
assert SV.messages(ins, ob, cands) == SV.messages(ins, full, cands), "prompt differs between clean obs and training obs"
# 2) score path with the gate
os.environ["VCL_FAKE_SCORES"] = json.dumps({"continue": 0.0, "retry": 0.5, "pregrasp": 3.0, "rephrase": 1.0})
core = S.FakeCore(); sup = S.Supervisor(core, 1.0); q = {"mode": "score", "instruction": ins, "obs": ob, "cands": cands}
r = sup.handle(q); u = core.seen[-1][1][1]["content"]; texts = core.seen[-1][3]
assert r["action"] == json.loads(vp) and r["margin"] == 3.0 and r["gate"] == UG.VERSION and r["tau"] == 1.0, r
assert texts == ['{"action": "continue"}', '{"action": "retry"}', '{"action": "rephrase", "instruction": "place the bowl on the plate"}', '{"action": "subgoal", "instruction": "grasp the bowl"}', vp], texts
assert "Holding" not in u and "Objects" not in u and "offset" not in u and "black bowl" in u and "pregrasp (" in core.seen[-1][1][0]["content"]
r = S.Supervisor(core, INF).handle(q); assert r["action"] == {"action": "continue"} and r["tau"] == "inf" and r["raw_action"] == json.loads(vp); json.dumps(r, allow_nan=False)
r = S.Supervisor(core, -INF).handle(dict(q, cands={"rephrase": [], "subgoal": []})); assert r["action"] == {"action": "retry"} and r["tau"] == "-inf"   # no camera target -> no pregrasp line
assert "pregrasp" not in " ".join(core.seen[-1][3]) and '"action": "pregrasp"' not in core.seen[-1][1][1]["content"]
os.environ["VCL_TEST_BONUS"] = '{"retry": 100}'; b = S.Supervisor(core, 1.0); assert b.handle(q)["action"] == {"action": "retry"} and b.handle({"mode": "ping"})["test_bonus"]; os.environ.pop("VCL_TEST_BONUS")
# 3) privileged / unknown input is refused
for bad in (dict(q, obs=full), dict(q, obs=dict(ob, objects={})), dict(q, cands=dict(cands, pregrasp=["black bowl"])), dict(q, oracle={"goal": []}), dict(q, goal_status=True),
            dict(q, scene={"names": {}}), dict(q, obs=dict(ob, gripper={"closed": True, "width": 0.0}))):
    try: sup.handle(bad); raise SystemExit("should refuse: %s" % sorted(bad))
    except ValueError: pass
# 4) proposer: instruction + progress text only; simulator-name pregrasp in the model output is dropped
m = S.propose_messages(ins, ob, False); assert m[1]["content"].split("\n")[0] == 'Task instruction given to the policy: "%s"' % ins and m[1]["content"].endswith("Proposals (JSON):")
assert "Objects" not in m[1]["content"] and "Holding" not in m[1]["content"] and "pregrasp" not in m[0]["content"] and "object" not in m[0]["content"].lower().replace("objects in", "")
p = sup.handle({"mode": "propose", "instruction": ins, "obs": ob, "n_samples": 2, "seed": 5})
assert p["proposals"] == {"rephrase": ["place the bowl onto the plate"], "subgoal": ["pick up the bowl"]} and p["inputs"] == ["instruction", "progress text"], p
try: sup.handle({"mode": "propose", "instruction": ins, "obs": full}); raise SystemExit("should refuse")
except ValueError: pass
# 5) over the socket: client-side candidate builder (clean proposer + instruction-only templates)
t = threading.Thread(target=S.serve, args=(sup, 47993), daemon=True); t.start(); time.sleep(0.5)
c, meta, info = VC.make_candidates(ins, ob, 2, 2, 47993, 7)
assert c["rephrase"][0] == "place the bowl onto the plate" and c["subgoal"][0] == "pick up the bowl" and set(c) == {"rephrase", "subgoal"} and not info.get("llm_error"), (c, info)
assert {x["cand_source"] for x in meta} <= {"llm_clean", "rule_instruction_only"} and len(c["rephrase"]) == 2, meta
ping = SC.ask_server(47993, {"mode": "ping"}); assert ping["vcl"] and ping["gate"] == UG.VERSION and ping["sha"]["closed_loop/vcl_serve.py"]
e = SC.ask_server(47993, dict(q, obs=full)); assert e.get("error") and "not allowed" in e["error"]
c2, _, i2 = VC.make_candidates(ins, ob, 2, 2, 47994, 7); assert i2.get("llm_error") and c2["rephrase"]     # dead port: reported as llm_error (the loop retries, then voids the episode)
# 6) camera candidate: listed only with a feasible target


class VE:
    def __init__(self, v): self.v = v
    def decide(self, *a, **k): return dict(self.v)
VC.RenderGuard = lambda sc, mjt: type("G", (), {"restore": lambda self: {"stub": True}})()      # no simulator here
for v, listed in (({"target": {"xy": [0, 0], "z_base": 0.9}, "phrase": "black bowl", "why": None}, True), ({"target": None, "phrase": "black bowl", "why": "no_box"}, False), ({"target": None, "phrase": None, "why": "no_phrase"}, False)):
    cc = {"rephrase": [], "subgoal": []}; mm = []; o = VC.vpg_candidate(VE(v), None, None, ins, "/tmp/x", "a|b", 60, 0, cc, mm, retry=lambda fn: (fn()[0], []))[0]
    assert o["listed"] == listed and ("vpregrasp" in cc) == listed and VC.vpg_chosen({"action": "pregrasp", "object": "black bowl"}, o) == listed
    assert not VC.vpg_chosen({"action": "pregrasp", "object": "plate"}, o)
# 7) transient out-of-memory: repeated inside the server, same answer; permanent: an error reply, never "continue"
os.environ["VCL_OOM_WAIT_S"] = "0"; sup = S.Supervisor(core, 1.0); r0 = sup.handle(q); core.oom_left = 2; r1 = sup.handle(q); assert r1["scores"] == r0["scores"] and r1["server_id"] == sup.server_id
core.oom_left = 99
try: sup.handle(q); raise SystemExit("should raise")
except RuntimeError: core.oom_left = 0
# 8) identity: every setting changes it, and it is in each reply
ids = {S.Supervisor(core, t).server_id for t in (0.5, 1.0, INF, -INF)}; assert len(ids) == 4
os.environ["VCL_PROPOSE_IMAGE"] = "1"; assert S.Supervisor(core, 1.0).server_id not in ids; os.environ.pop("VCL_PROPOSE_IMAGE")
import types, tempfile, copy, cl_vpg as CL
def args(policy, **k): return types.SimpleNamespace(**dict(dict(policy=policy, jobs_sha256="J", ck=60, timing="adaptive", min_left=80, max_queries=3, max_interventions=1, subh=80, predz=0.08, nr=2, ns=2, cand_source="llm", sup_mode="score"), **k))
loc = {"ok": True, "model": "m", "prompt_version": "v"}
def flat(policy, tau=1.0, **k):
    d = VC.build_identity(args(policy, **k), "W", S.Supervisor(core, tau).handle({"mode": "ping"}), loc); return d, VC.flat_identity(d)
def rec(i, policy, tau=1.0, **k):
    d, f = flat(policy, tau, **k); return {"id": i, "success": True, "steps": 5, "program_error": None, "cond": "c", "identity": d, "id_flat": f, "code_sha256": CL.CODE_SHA, "weights": {"sha256": "W"}, "jobs_sha256": "J"}
B = {i: rec(i, "none") for i in "ab"}; O = {i: rec(i, "supervisor") for i in "ab"}; VC.check_compare(B, O)
def refused(f, *a):
    try: f(*a)
    except SystemExit as e: return str(e)
    raise AssertionError("should refuse")
assert "mixed sup_tau" in refused(VC.check_compare, B, dict(O, b=rec("b", "supervisor", 2.0))); assert "jobs_sha256" in refused(VC.check_compare, B, {i: rec(i, "supervisor", jobs_sha256="K") for i in "ab"})
assert "no (or an inconsistent) identity" in refused(VC.check_compare, B, {i: dict(O[i], id_flat=None) for i in O})
x = copy.deepcopy(O); x["a"]["identity"]["server"]["code"]["sup/sup_tok.py"] = "0"; assert "inconsistent" in refused(VC.check_compare, B, x)
# 9) resume with another tau / image setting is refused, with the same settings it continues
T = tempfile.mkdtemp(); out = T + "/out.jsonl"; json.dump(O["a"], open(out, "w")); open(out, "a").write("\n"); open(T + "/j.csv", "w").write("id,suite,task,init_state,env_seed,max_steps\na,libero_goal_lan,0,0,0,300\nb,libero_goal_lan,0,1,1,300\n")
def resume(tau):
    a = args("supervisor", shard="0/1", jobs=T + "/j.csv", suites="", limit=0, out=out); a.expect = {k: [v] for k, v in flat("supervisor", tau)[1].items()}; todo = CL.load_jobs(a)[1]; VC.refuse_mismatch(a); return [r["id"] for r in todo]
assert resume(1.0) == ["b"]; m = refused(resume, 2.0); assert "RESUME_IDENTITY_MISMATCH" in m and "sup_tau" in m, m
# 10) dead / failing localiser and supervisor stop loudly; a restarted server with another identity too
a = args("supervisor", sup_wait_s=0.2, sup_retry_wait=0.05, sup_retries=2, timeout=1.0, sup_port=47995, vpg_port=47996, server_id="S")
class Dead:
    def __init__(self, e): self.e = e; self.n = 0
    def decide(self, *x, **k): self.n += 1; return {"why": "loc_server_error", "error": self.e}
for e, kind in (("ConnectionRefusedError(111)", "unreachable"), ("OutOfMemoryError('CUDA out of memory')", "server_error")):
    try: VC.vpg_candidate(Dead(e), None, None, ins, "/tmp/x", "a|b", 60, 0, {}, [], retry=lambda fn: CL.call_with_retry(fn, 47996, a, "localiser")); raise SystemExit("should raise")
    except CL.SupervisorUnavailable as x: assert x.kind == kind
try: CL.ask_supervisor(a, q); raise SystemExit("should raise")
except CL.SupervisorUnavailable as x: assert x.kind == "unreachable"
a.sup_port = 47993; a.timeout = 10.0
try: CL.ask_supervisor(a, q); raise SystemExit("should raise")
except CL.SupervisorUnavailable as x: assert x.kind == "adapter_changed"
a.server_id = SC.ask_server(47993, {"mode": "ping"})["server_id"]; assert CL.ask_supervisor(a, q)[0]["action"]
print("test_closed_loop_cpu PASS")
