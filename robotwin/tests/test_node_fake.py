"""CPU test of collect/node.py's scheduling with fake servers and fake simulators (no GPU, no simulator). Usage: python3 test_node_fake.py <tmp dir>"""
import csv, json, os, subprocess, sys, time
H = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "collect"); T = os.path.abspath(sys.argv[1]); os.makedirs(T + "/L", exist_ok=True)
DRV = '''
import sys, os, time, json; sys.path.insert(0, %r); import node as N
def srv(name, port): p = N.spawn([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1"], N.L + "/srv%%d.log" %% port, dict(os.environ), "/tmp"); p.name = name; p.port = port; return p
N.policy_server = lambda g, port, ld: srv("policy%%d" %% g, port); N.qwen_server = lambda k, g, port, ld, *a, **kw: srv(k + str(g), port); N.gpu = lambda: "0,100,50;1,100,50;"
W = "import csv,json,sys,time,os\\nu=int(sys.argv[1]);o=sys.argv[3]\\nd={json.loads(l)['id'] for l in open(o)} if os.path.exists(o) else set()\\nfor r in csv.DictReader(open(sys.argv[2])):\\n  if int(r['shard'])!=u or r['id'] in d: continue\\n  time.sleep(float(os.environ['FAKE_S']))\\n  if os.environ.get('FAKE_DEAD')==str(u): print('SERVER_DEAD x'); os._exit(42)\\n  open(o,'a').write(json.dumps({'id':r['id'],'branched':True})+chr(10))\\nprint('WORKER_END')"
N.gen = lambda u, n, jobs, out, g, pp, cp, lp, log, args, **k: N.spawn([sys.executable, "-c", W, str(u), jobs, out], log, dict(os.environ), "/tmp")
if os.environ.get("KILL_SRV"):
    import threading
    def k():
        while len(N.PROCS) < 9: time.sleep(.2)
        time.sleep(3); N.stop(N.PROCS[0])
    threading.Thread(target=k, daemon=True).start()
sys.exit(N.main())''' % H
J = T + "/jobs.csv"
with open(J, "w", newline="") as f:
    w = csv.DictWriter(f, ["id", "task", "config", "seed", "group_rank", "shard"]); w.writeheader(); [w.writerow(dict(id="%d_%d" % (u, i), task="t", config="c", seed=i, group_rank=i, shard=u)) for u in range(12) for i in range(3)]


def go(name, wait=True, **kw):
    env = dict(os.environ, RT_WORK="%s/L_%s" % (T, name), PY_SUP="/x", RT_NODE_NAME=name, VC_DATA=T + "/data", VC_JOBS=J, C_NGPU="2", VC_SIMS="2,3", VC_CAND_CARDS="0", VC_LOC_CARDS="1", VC_STAGGER_S="0.1", FAKE_S="0.5", **kw); os.makedirs(env["RT_WORK"], exist_ok=True)
    p = subprocess.Popen([sys.executable, "-c", DRV], env=env, stdout=open("%s/%s.log" % (T, name), "w"), stderr=subprocess.STDOUT); return p.wait() if wait else p


D = T + "/data"; rows = lambda: [json.loads(l)["id"] for u in range(12) if os.path.exists("%s/out_%d.jsonl" % (D, u)) for l in open("%s/out_%d.jsonl" % (D, u))]; done = lambda: len(os.listdir(D + "/done"))
r = go("dead42", FAKE_DEAD="3"); print("exit-42 worker -> node rc", r, "done", done()); assert r == 5 and not os.path.exists(D + "/done/3.json")
r = go("killsrv", KILL_SRV="1", VC_UNITS="3,4,5,6,7,8,9,10,11", FAKE_S="3") if False else go("killsrv", KILL_SRV="1"); print("killed server -> node rc", r, "done", done()); assert r == 5
os.makedirs(D + "/claim/11", exist_ok=True); open(D + "/claim/11/hb", "w").write(str(time.time() - 5000)); open(D + "/claim/11/owner", "w").write("gone")
a = go("n1", False); b = go("n2", False); ra, rb = a.wait(), b.wait(); R = rows(); print("two nodes at once rc", ra, rb, "done", done(), "rows", len(R), "unique", len(set(R))); assert (ra, rb) == (0, 0) and done() == 12 and len(R) == len(set(R)) == 36
print("takeover:", [l.strip()[20:] for n in ("n1", "n2") for l in open("%s/%s.log" % (T, n)) if "TAKEOVER" in l]); print("TEST_NODE_FAKE PASS")
