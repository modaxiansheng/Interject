"""CPU test of the run scripts and of render_guard/gx_node.py, g_node.py, closed_loop/cl_node.py, controls/r_node.py with fake GPUs, servers and simulators: collection, plain arm, supervisor arm, rule arm, resume.
It checks commands, claims, identities and done marks; it does not test the simulator, the policy, the language model or the renderer. Usage: python3 test_launch_fake.py <empty scratch dir>"""
import json, os, stat, subprocess, sys
T = os.path.abspath(sys.argv[1]); RT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); B = T + "/bin"; H = T + "/home"
os.makedirs(B); [os.makedirs(H + "/" + d) for d in ("RoboTwin/scripts", "RoboTwin/assets/objects", "RoboTwin/XPolicyLab/policy/LingBot_VLA_rep", "RoboTwin/XPolicyLab/.xpl_import_shim/XPolicyLab", "ckpt/lingbot_rep_view", "ckpt/Qwen2.5-VL-3B-Instruct", "qwen", "adapter")]
for f in ("RoboTwin/scripts/eval_policy_xpolicylab.py", "RoboTwin/XPolicyLab/setup_policy_server_shared.py", "RoboTwin/XPolicyLab/policy/LingBot_VLA_rep/deploy.yml", "RoboTwin/XPolicyLab/policy/LingBot_VLA_rep/__init__.py", "RoboTwin/XPolicyLab/policy/LingBot_VLA_rep/model.py", "ckpt/lingbot_rep_view/config.json", "ckpt/lingbot_rep_view/model.safetensors", "ckpt/Qwen2.5-VL-3B-Instruct/config.json", "qwen/config.json", "adapter/lora_config.json"): open(H + "/" + f, "w").write("{}")


def tool(name, text):
    p = B + "/" + name; open(p, "w").write(text); os.chmod(p, os.stat(p).st_mode | stat.S_IXUSR); return p


tool("nvidia-smi", """#!/bin/bash
case "$*" in -L) echo "GPU 0: fake"; echo "GPU 1: fake";; *index,memory.used,utilization*) echo "0, 100, 5"; echo "1, 100, 5";; *memory.used*) echo 100; echo 100;; esac
""")
SRV = """#!%s
import sys, http.server      # stands for a server: listens on the port of its command line
a = sys.argv; open(%r, "a").write(" ".join(a) + "\\n"); port = [x[5:] for x in a if x.startswith("port=")] or [a[a.index("--port") + 1]]
http.server.HTTPServer(("127.0.0.1", int(port[0])), http.server.BaseHTTPRequestHandler).serve_forever()
""" % (sys.executable, T + "/servers.txt")
SIM = """#!%s
import sys, json, os, csv      # stands for a simulator worker: <-u> gx_worker.py|g_worker.py <worker script> run ...
a = sys.argv[2:]; open(%r, "a").write(" ".join(a) + "\\n"); s = os.path.basename(a[1]); g = lambda k: a[a.index(k) + 1]
if os.path.basename(a[0]) not in ("gx_worker.py", "g_worker.py") or not all(os.path.isfile(x) for x in a[:2]): sys.exit("bad worker command")
rd = lambda p: [json.loads(l) for l in open(p)] if os.path.exists(p) else []
if s == "gen_branches_vpg_c.py":
    k, n = map(int, os.environ["SUPRT_SHARD"].split("/")); i = a.index("run"); jobs, out = a[i + 1:i + 3]; done = {r["id"] for r in rd(out)}; f = open(out, "a")
    for r in csv.DictReader(open(jobs)):
        if int(r["shard"]) == k and r["id"] not in done: f.write(json.dumps(dict(id=r["id"], branched=True)) + "\\n")
else:
    ident = json.load(open(g("--identity"))); out = g("--out"); arm = g("--arm"); done = {r["seed"] for r in rd(out)}; f = open(out, "a")
    seeds = [r["seed"] for r in rd(g("--pair-with"))] if arm == "sup" else [int(g("--seed0")) + i for i in range(int(g("--n")))]
    for i, x in enumerate(seeds):
        if x not in done: f.write(json.dumps(dict(idx=i, seed=x, success=False, ident_sha=ident["ident_sha"])) + "\\n")
    os.makedirs(os.path.dirname(g("--expert-cache")), exist_ok=True); open(g("--expert-cache"), "a").close()
f.close(); print("WORKER_END")
""" % (sys.executable, T + "/workers.txt")
env = {k: v for k, v in os.environ.items() if not k.startswith(("VC_", "CL_", "GX_", "G_", "RT_", "RULE_", "UNI_", "VIS_", "INTERJECT_", "C_"))}
env.update(PATH=B + ":" + env["PATH"], INTERJECT_DATA=T + "/data", INTERJECT_RUNS=T + "/runs", RT_HOME=H, RT_CKPT_DIR=H + "/ckpt", SUP_MODEL=H + "/qwen", PY_ROBOTWIN=tool("py_sim", SIM), PY_LINGBOT=tool("py_policy", SRV), PY_SUP=tool("py_qwen", SRV), PY_NODE=sys.executable,
           VC_STAGGER_S="0.05", VC_POLL_S="0.3", RT_PASS_SLEEP="1", TMPDIR=T)


def run(script, rc=0, **kw):
    p = subprocess.run(["bash", RT + "/" + script], env=dict(env, **kw), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != rc: raise SystemExit("FAIL %s rc=%d (expected %d)\n%s" % (script, p.returncode, rc, p.stdout[-3000:]))
    print("PASS", script, {k: v for k, v in kw.items()}, "rc", rc); return p.stdout


ls = lambda d: sorted(os.listdir(d)); lines = lambda f: open(f).read().splitlines() if os.path.exists(f) else []
run("collect/run_collect.sh", VC_UNITS="0,1,2,3"); G = T + "/data/robotwin/gen_vpg"; assert len(ls(G + "/done")) == 4 and sum(len(lines("%s/out_%d.jsonl" % (G, u))) for u in range(4)) == 64
n = len(lines(T + "/workers.txt")); run("collect/run_collect.sh", VC_UNITS="0,1,2,3,4"); assert len(ls(G + "/done")) == 5 and len(lines(T + "/workers.txt")) == n + 1      # resume: only the new unit runs
C = dict(CL_TASKS="click_bell,beat_block_hammer", CL_CONFIGS="clean", CL_N="3"); run("closed_loop/run_plain.sh", **C); P = T + "/runs/robotwin/plain"; assert len(ls(P + "/done")) == 2
run("closed_loop/run_supervisor.sh", UNI_TAU="inf", CL_ADAPTER=H + "/adapter", **C); S = T + "/runs/robotwin/sup"; assert len(ls(S + "/done")) == 4 and len(lines(S + "/results/clean/sup/click_bell.jsonl")) == 3
run("closed_loop/run_supervisor.sh", UNI_TAU="inf", CL_ADAPTER="base", CL_SUP_TAG="untrained", **C); assert json.load(open(S + "/ident_untrained.json"))["server"]["score_mode"] == "logp"
assert "REFUSE" in run("closed_loop/run_supervisor.sh", 1, UNI_TAU="0.5", CL_ADAPTER=H + "/adapter", **C)      # another tau under the same name
run("controls/run_rules.sh", RULE_ARMS="stall_retry,fixed_retry", **C); run("controls/run_rules.sh", RULE_ARMS="random_action:0.3:0", **C); U = T + "/runs/robotwin/rules"
assert len(ls(U + "/done")) == 6 and len(lines(U + "/results/clean/random_action_p0d3_s0/click_bell.jsonl")) == 3; W = lines(T + "/workers.txt")
assert "REFUSE" in run("controls/run_rules.sh", 1, RULE_ARMS="fixed_retry", UNI_TAU="0", **C)
assert all("/g_worker.py" in l if "--arm none" in l else "/gx_worker.py" in l for l in W) and any("/serve_vpg_cl.py" in l and "--adapter" in l for l in lines(T + "/servers.txt"))
print("workers started", len(W)); print("ALL PASS")
