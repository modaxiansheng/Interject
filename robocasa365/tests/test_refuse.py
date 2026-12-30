"""Refusal tests of pairs/gate.py, pairs/build.py and cal_task.py on made-up files, CPU.   python test_refuse.py     writes only into a temporary folder.
RC_TEST_PAIRS=<folder made by pairs/build.py> also runs the calibration tests on its states with made-up scores."""
import json, os, random, shutil, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import rules as U
W = tempfile.mkdtemp(prefix="refuse_")
D = U.H + "/"; S = {k: U.sha(D + k) for k in ("render_fix_rc.py", "frame_health_rc.py", "rfx_common.py", "collect/gen_fix.py", "collect/vqueue_fix.py")}
def rec(i, sha=S): return dict(id=i, vpg_cfg={"render_fix": {"sha256": sha}}, render_fix=dict(version="render_fix_c1225_v1", sha256=sha, stats={}, attempt=0, read_s=0.0), frame_health_img={"phases": {}, "depth": {}})
def gate(name, R, old=True):
    d = W + "/" + name; os.makedirs(d); open(d + "/out_0000.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in R))
    if old: os.utime(d + "/out_0000.jsonl", (1.7e9, 1.7e9))
    p = subprocess.run([sys.executable, "-I", "-B", U.H + "/pairs/gate.py", "--dir", d, "--test"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True); print(name, "rc", p.returncode, "|", p.stdout.strip().split("\n")[-1][:200]); return p.returncode
I = [j["id"] for j in U.jobs()]; G = [rec(i) for i in I]; S2 = dict(S, **{"collect/gen_fix.py": "0" * 64})
want = dict(complete=0, one_missing=1, error_record_instead=1, unknown_id=1, two_identities=1, other_identity=1, no_fix_field=1, just_written=1, duplicate_ok_record=1)
got = dict(complete=gate("complete", G), one_missing=gate("one_missing", G[1:]), error_record_instead=gate("error_record_instead", G[1:] + [dict(rec(I[0]), error="x")]), unknown_id=gate("unknown_id", G[1:] + [rec("other")]), two_identities=gate("two_identities", G[1:] + [rec(I[0], S2)]),
           other_identity=gate("other_identity", [rec(i, S2) for i in I]), no_fix_field=gate("no_fix_field", G[1:] + [{"id": I[0]}]), just_written=gate("just_written", G, False), duplicate_ok_record=gate("duplicate_ok_record", G + G[:1]))
ok = got == want
# optional: calibration on a real pairs folder with made-up scores: complete -> runs; one state missing / changed outcome / second run -> refused
P = os.environ.get("RC_TEST_PAIRS"); X = [json.loads(l) for l in open(P + "/states_val.jsonl")] if P else []; r = random.Random(0); R = [dict(key="states_val.jsonl|%d" % k, meta=x["meta"], actions=x["actions"], la=[r.gauss(0, 1) for _ in x["actions"]], lb=[0.0] * len(x["actions"])) for k, x in enumerate(X)]
def cal(name, Y, cmd=None):
    f = W + "/%s.jsonl" % name; open(f, "w").write("".join(json.dumps(y) + "\n" for y in Y)); p = subprocess.run([sys.executable, U.H + "/cal_task.py"] + (cmd or ["run", "--out", W + "/%s.cal.json" % name, "--run", P, f]), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True); L = p.stdout.strip().split("\n"); print("cal", name, "rc", p.returncode, "|", L[-1][:160]); return p.returncode
if P:
  B = [dict(y) for y in R]; B[3] = dict(B[3], actions=[dict(a, p=1 - a["p"]) for a in B[3]["actions"]])
  c = [cal("full", R), cal("missing_state", R[1:]), cal("outcome_changed", B), cal("full", R), cal("sens", R, ["sensitivity", "--cal", W + "/full.cal.json"])]; ok &= c == [0, 1, 1, 1, 0]
b = subprocess.run([sys.executable, U.H + "/pairs/build.py", "--name", "refuse_probe"], env=dict(os.environ, INTERJECT_DATA=W + "/empty_data"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True); print("build without gate file rc", b.returncode, b.stdout.strip().split("\n")[-1][:160]); ok &= b.returncode == 1 and not os.path.exists(W + "/empty_data/robocasa365/pairs/refuse_probe")
shutil.rmtree(W); print("REFUSE_TEST_PASS" if ok else "REFUSE_TEST_FAIL"); sys.exit(not ok)
