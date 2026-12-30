"""Fold data (CPU).   mk_data.py all      (calls itself once per fold, so that the builder's in-process patches do not stack)
For fold f: the EXISTING builder (build_pairs_vpg2.py -> sup/build_pairs.py, arguments as for $INTERJECT_DATA/pairs_vis2) is run on the branch records of the other 24 tasks only.
Kept: pairs_train.jsonl (training pairs), groups_val.jsonl (what the original checkpoint rule reads).  Both must be byte-identical to the rows of these 24 tasks in pairs_vis2.
states_out.jsonl = ALL states of the 8 left-out tasks (train and validation trunks), states_val.jsonl = ALL states of the validation trunks of the 24 tasks: rows of the state files
of the training-signal experiment ($INTERJECT_RUNS/training_signal/data/f1/states_{train,val}.jsonl, sha256 checked against its FROZEN.txt), copied byte for byte.
base_rate.json = success rate of the plain policy on the 32 training tasks, from $INTERJECT_RUNS/full_official (scripts/libero_pro/01_evaluate_policy.sh).
Output: $INTERJECT_RUNS/transfer/data; the folder $INTERJECT_RUNS/transfer/logs must exist (run.sh creates it)."""
import glob, json, math, os, shutil, subprocess, sys
import lto_common as C
D = C.H + "/data"; OLD = C.DATA + "/pairs_vis2"


def one(f):
    F = C.folds(); inn = {t for g in C.FOLDS if g != f for t in F[g]}; d = D + "/f%d" % f; tmp = C.H + "/tmp/build_f%d" % f; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp); os.makedirs(d, exist_ok=True)
    os.chdir(C.P); sys.path.insert(0, C.P + "/libero_pro/pairs"); import build_pairs_vpg2 as V2
    BP = V2.BP; ld = BP.load; n = [0, 0]
    def load(a):
        R = ld(a); K = [r for r in R if BP.task_key(r) in inn]; n[:] = [len(R), len(K)]
        for r in K: C.base_task(r)
        return K
    BP.load = load; sys.argv = ["build_pairs_vpg2.py", "--gen", C.DATA + "/gen_vis2/out_*.jsonl", C.DATA + "/gen_visr/out_*.jsonl", "--out", tmp]; V2.main()
    for x in ("pairs_train.jsonl", "groups_val.jsonl"):
        new = open(tmp + "/" + x).read(); old = "".join(l for l in open(OLD + "/" + x) if json.loads(l)["meta"]["task_key"] in inn)
        if new != old: raise SystemExit("fold %d: %s is not the subset of the original file" % (f, x))
        open(d + "/" + x, "w").write(new)
    for x in ("pairs_test_unseen.jsonl", "groups_test_unseen.jsonl"):
        if os.path.getsize(tmp + "/" + x): raise SystemExit("test_unseen rows were built")
    fz = dict(l.split()[::-1] for l in open(C.E2 + "/FROZEN.txt")); L = []
    for sp in ("train", "val"):
        g = C.E2 + "/data/f1/states_%s.jsonl" % sp
        if C.sha(g) != fz["data/f1/states_%s.jsonl" % sp]: raise SystemExit("%s differs from FROZEN.txt of the training-signal experiment" % g)
        L += [(sp, l, json.loads(l)) for l in open(g)]
    assert len(L) == 1613 and len({(s["meta"]["id"], s["meta"]["ck"]) for _, _, s in L}) == 1613
    open(d + "/states_out.jsonl", "w").write("".join(l for _, l, s in L if C.base_task(s["meta"]) in F[f])); open(d + "/states_val.jsonl", "w").write("".join(l for sp, l, s in L if sp == "val" and s["meta"]["task_key"] in inn))
    shutil.rmtree(tmp); print("BUILT", f, "records read %d, kept %d" % tuple(n))


def main():
    if os.path.exists(C.H + "/FROZEN.txt"): raise SystemExit("FROZEN.txt exists: the data are frozen")
    F = C.folds(); os.makedirs(D, exist_ok=True); info = {}
    for f in C.FOLDS:
        r = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), str(f)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); open(C.H + "/logs/build_f%d.log" % f, "w").write(r.stdout)
        if r.returncode: raise SystemExit(r.stdout[-3000:])
        n = C.check_fold(f); S = {k: C.read(D + "/f%d/%s.jsonl" % (f, k)) for k in ("states_out", "states_val")}; ok = lambda R: {x["meta"]["id"]: bool(x["meta"]["official_success"]) for x in R}
        o, v = ok(S["states_out"]), ok(S["states_val"]); steps = max(1, int(math.ceil(math.ceil(n["pairs_train"] / 2) / 8) * 3))
        info[f] = dict(n, left_out_tasks=F[f], steps=steps, out_trunks=len(o), out_success=sum(o.values()), val_trunks=len(v), val_success=sum(v.values()), out_groups_informative=sum(x["informative"] for x in S["states_out"])); print("FOLD", f, json.dumps(info[f]), r.stdout.strip().split("\n")[-1])
    assert sum(i["states_out"] for i in info.values()) == 1613
    # natural success rate: plain official-protocol episodes of the 32 training tasks (same policy weights); rows of held-out tasks are skipped unread beyond their task number
    N = {}; E = [0, 0]; w = set()
    for g in sorted(glob.glob(C.RUNS + "/full_official/out_*.jsonl")):
        for l in open(g):
            r = json.loads(l); t = "%s:%d" % (r["suite"].split("_")[1], int(r["task"]))
            if t in C.HOLD: continue
            assert not r["program_error"]; N.setdefault(t, []).append(bool(r["success"])); w.add(r["weights"]["sha256"]); E[0] += bool(r["success"]) and r["steps"] <= 60; E[1] += 1
    assert len(N) == 32 and {len(v) for v in N.values()} == {200} and len(w) == 1
    b = dict(base=sum(map(sum, N.values())) / E[1], successes=sum(map(sum, N.values())), episodes=E[1], successes_finished_by_step_60=E[0], by_fold={f: sum(sum(N[t]) for t in F[f]) / 1600 for f in C.FOLDS}, by_task={t: sum(v) / 200 for t, v in sorted(N.items())}, policy_weights_sha256=sorted(w), source="runs/full_official, plain policy, 32 training tasks x 4 perturbations x 50 episodes")
    json.dump(b, open(D + "/base_rate.json", "w"), indent=1); json.dump(info, open(D + "/folds_info.json", "w"), indent=1); print("BASE", {k: b[k] for k in ("base", "successes", "episodes", "successes_finished_by_step_60", "by_fold")}); print("MK_DATA_OK")


if __name__ == "__main__": one(int(sys.argv[1])) if sys.argv[1] != "all" else main()
