"""Offline tests (CPU, no simulator, no server): decisions, call-order guards, identity refusals. The plain root is made here (identity file only, no rows). python test_rules.py <empty scratch dir>"""
import json, os, sys, types
T = sys.argv[1]; BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.update(RT_WORK=T, RT_RUNS=T, INTERJECT_ROOT=os.path.dirname(BASE), PY_SUP=T, RT_POLICY_NAME="lingbot-vla-4b-posttrain-robotwin", RT_NODE_NAME="test", PY_ROBOTWIN=T, ROBOTWIN_ROOT=T, C_NGPU="1", CL_TAG="t", RULE_ROOT=T + "/out", CL_SET="official", RULE_ARMS="stall_retry,stall_retry:detector,fixed_retry,random_action:0.3:0", RULE_SR=BASE)
sys.path[:0] = [BASE + "/collect", BASE + "/closed_loop", BASE + "/controls"]
import rules as R, node as N, r_node as RN  # noqa: E402
m = [{"action": "continue"}, {"action": "retry"}, {"action": "rephrase", "instruction": "a"}, {"action": "subgoal", "instruction": "b"}]; ok = lambda c, n: print("PASS" if c else "FAIL", n) or (c or sys.exit(1))
C = lambda **k: dict(dict(task="t", config="clean", seed=1, q=0, step=100, trigger="grid", stalled=False), **k); A = lambda s, c: R.decide(R.parse(s)[1], c, m)[0]["action"]
ok([A("stall_retry", C(trigger=t, stalled=s)) for t, s in (("grid", False), ("grid", True), ("stall", True))] == ["continue", "continue", "retry"], "stall_retry")
ok([A("stall_retry:detector", C(trigger=t, stalled=s)) for t, s in (("grid", False), ("grid", True), ("stall", True))] == ["continue", "retry", "retry"], "stall_retry:detector")
ok(A("fixed_retry", C()) == "retry", "fixed_retry"); x = [R.decide(R.parse("random_action:0.3:0")[1], C(seed=i), m)[0]["action"] for i in range(20000)]
fr = {a: x.count(a) / 20000 for a in ("continue", "retry", "rephrase", "subgoal")}; ok(abs(fr["continue"] - .7) < .015 and all(abs(fr[a] - .1) < .01 for a in ("retry", "rephrase", "subgoal")), "random_action frequencies %s" % fr)
ok(x == [R.decide(R.parse("random_action:0.3:0")[1], C(seed=i), m)[0]["action"] for i in range(20000)] and x != [R.decide(R.parse("random_action:0.3:1")[1], C(seed=i), m)[0]["action"] for i in range(20000)], "draw is a function of episode and seed")
os.environ["CL_ROOT"] = T + "/plain0"; RN.CN.CL(1); os.environ["RULE_PLAIN_ROOT"] = T + "/plain0"      # identity file of the plain arm, as cl_node.py writes it
w = RN.Rule(1); ok(len(w.units) == 400, "plain identity accepted; units 400, ready now %d" % sum(w.ready(u) for u in w.units)); ok(w.lm, "random_action needs servers")
print({a: d["ident_sha"] for a, d in w.ident.items()})


def refused(f, n):
    try: f()
    except SystemExit as e: ok("REFUSE" in str(e), n + " -> " + str(e)[:160])
    else: ok(False, n)


P = T + "/plain"; os.makedirs(P + "/results/clean/none"); j = json.load(open(T + "/plain0/ident_none.json")); os.environ.update(RULE_PLAIN_ROOT=P, CL_TASKS="click_bell", CL_CONFIGS="clean", RULE_ARMS="fixed_retry", RULE_ROOT=T + "/out2")
json.dump(dict(j, policy_sha256="0"), open(P + "/ident_none.json", "w")); refused(lambda: RN.Rule(1), "other policy weights")
json.dump(j, open(P + "/ident_none.json", "w")); open(P + "/results/clean/none/click_bell.jsonl", "w").write(json.dumps({"ident_sha": "x"}) + "\n"); refused(lambda: RN.Rule(1), "plain row with another identity")
os.unlink(P + "/results/clean/none/click_bell.jsonl"); os.environ["UNI_TAU"] = "0"; refused(lambda: RN.Rule(1), "tau given to a rule arm"); del os.environ["UNI_TAU"]; ok(not RN.Rule(1).lm, "fixed_retry starts no language model")
# in-process patches of rule_rt with a stand-in runner
import importlib.util, rt_common as RC  # noqa: E402
sent = []; st = types.ModuleType("cl_vpg_rt"); st.RC = RC; st.GV = RN.GV; st.ALLOWED = RN.GV.ALLOWED; st.__file__ = "stub"; va = types.ModuleType("vpg_arm"); va.ask = lambda *a, **k: sent.append(a); sys.modules.update(cl_vpg_rt=st, vpg_arm=va)
o = (RC.ask_server, RC.ck_trigger, RC.cl_noise_key)
import rule_rt as RR  # noqa: E402


def fails(f, n):
    try: f()
    except RuntimeError as e: ok(True, n + " -> " + str(e)[:100])
    else: ok(False, n)


for tag in ("fixed_retry", "stall_retry"):
    RC.ask_server, RC.ck_trigger, RC.cl_noise_key = o; RC.ask_server = lambda *a, **k: sent.append(a); RR.install(w.spec[tag], w.ident[tag]); q = lambda s: RC.ask_server(1, {"mode": "score", "obs": {"progress": {"step": s}}, "cands": {}, "pregrasp_source": "camera"})
    RC.cl_noise_key("t", "clean", 7); RC.ck_trigger(100, False, 400); a = [q(100)["action"]["action"]]
    if tag == "stall_retry": RC.ck_trigger(150, True, 400); a.append(q(150)["action"]["action"])
    ok(a == (["retry"] if tag == "fixed_retry" else ["continue", "retry"]), tag + " in-process %s" % a); fails(lambda: q(300), "score for another step"); fails(lambda: RC.ask_server(1, {"mode": "propose_cam"}), "proposer request refused"); fails(lambda: va.ask(1, {}), "localisation request refused")
ok(not sent, "no request left the process"); print("ALL PASS")
