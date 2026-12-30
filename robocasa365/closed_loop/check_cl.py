"""summary of a run dir (all arms) + pairing checks. python check_cl.py <run dir>"""
import collections, glob, json, os, sys
O = sys.argv[1]; D = {}
for d in sorted(glob.glob(O + "/*/")):
    a = os.path.basename(d[:-1]); R = {}; bad = 0
    for f in glob.glob(d + "out_*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if r.get("success") is None or r.get("program_error"): bad += 1; print("  voided", a, r["id"], r.get("program_error"))
            else: R[r["id"]] = r
    D[a] = R; ex = collections.Counter(i["executed"] for r in R.values() for i in r["interventions"]); g = collections.Counter(str(i["vpg"]["why"]) for r in R.values() for i in r["interventions"])
    print("ARM", a, "valid", len(R), "voided", bad, "success", sum(r["success"] for r in R.values()), "same-state control", sum(r["control"]["success"] for r in R.values()), "queries", sum(r["n_queries"] for r in R.values()), "executed", dict(ex), "camera gate", dict(g), "identities", len({r["identity_sha256"] for r in R.values()}), "wall_s", [r["wall_s"] for r in R.values()])
    for r in R.values():
        for i in r["interventions"]:
            if i["executed"] == "pregrasp": print("   PREGRASP", r["id"], "step", i["step"], "->", i["end_step"], i["decision"], {k: i["exec"][k] for k in ("reached", "lowered", "miss_xy_cm", "success_during_motion")}, "truth(log)", i["vpg_truth_log"].get("phrase_err_cm"), "then success", r["success"], "control", r["control"]["success"])
env = {r["env_sha256"] for R in D.values() for r in R.values()}; print("env identity shared by all arms:", len(env) <= 1)
