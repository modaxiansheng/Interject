"""Test sets of the 5-fold cross-test (evaluation only, CPU).  mk_ho.py     builds data/f1/states_ho_new.jsonl, data/heldout_flags.json and, last, HELDOUT.txt (sha256 of these
and of the five data/f<F>/states_test.jsonl), all in $INTERJECT_RUNS/training_signal.
New states: the 185 evaluation-only trunks of $INTERJECT_DATA/gen_ho (planned in heldout_jobs.csv, copied there as jobs.csv), all on the 8 tasks of fold 1; they are test data of fold 1 only
and are never used for training, choosing the validation point or tau in any fold (asserted: no "ho|" trunk in any data/f*/states_{train,val}.jsonl).  Episode success = the trunk's own success.
Refuses unless every planned trunk has a complete record without error; scoring refuses while HELDOUT.txt is missing.
heldout_flags.json: {fold: {test trunk id: its instruction also occurs in that fold's train or val states}} (used for one condition of the verdict and one sensitivity result).
mk_ho.py --dry DIR   writes only into DIR (inside the working directory), never HELDOUT.txt.      Reads gen_ho, never writes there."""
import collections, csv, glob, hashlib, json, os, sys
argv = sys.argv[1:]; dry = os.path.abspath(argv[1]) if argv[:1] == ["--dry"] else None
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get("INTERJECT_ROOT") or os.path.dirname(os.path.dirname(H)); DATA_ROOT = os.environ.get("INTERJECT_DATA") or os.path.join(ROOT, "data"); RUNS = os.environ.get("INTERJECT_RUNS") or os.path.join(ROOT, "runs")
WORK = os.path.join(RUNS, "training_signal"); G = DATA_ROOT + "/gen_ho"; JOBS = "47156410d2cd59846f308b7e0e1e16578e1b0929b6f7b6e34d06b10d568c5942"; PLAN = 185
assert dry is None or dry.startswith(os.path.abspath(WORK) + "/"), (WORK, dry)
os.environ["VIS_LPV_GEN"] = G + "/out_*.jsonl"; norm = lambda t: " ".join(t.lower().split()).rstrip("."); rd = lambda f: [json.loads(l) for l in open(f)]


def instruction(s):
    l = s["messages"][-1]["content"].split("\n")[0]; a = 'Task instruction given to the policy: "'
    if not (l.startswith(a) and l.endswith('"')): raise SystemExit("unexpected prompt")
    return norm(l[len(a):-1])


def main():
    man = WORK + "/HELDOUT.txt"; sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
    if not dry and os.path.exists(man): raise SystemExit("HELDOUT.txt exists: the test sets are already frozen")
    if sha(G + "/jobs.csv") != JOBS: raise SystemExit("the trunk plan changed")
    plan = [r["id"] for r in csv.DictReader(open(G + "/jobs.csv"))]; have = {}; bad = set(); half = 0
    for f in glob.glob(G + "/out_*.jsonl"):
        for l in open(f):
            if l.endswith("\n"): r = json.loads(l); (bad.add(r["id"]) if "error" in r else have.__setitem__(r["id"], bool(r["trunk_success_in_cap"])))
            else: half += 1
    miss = [i for i in plan if i not in have]; print("PLANNED", len(plan), "COMPLETE", len(have), "MISSING", len(miss), "of which with an error record", len(bad & set(miss)), "error records", len(bad), "half-written lines", half)
    if len(plan) != PLAN or len(set(plan)) != PLAN or set(have) - set(plan) or not all(i.startswith("ho|") for i in plan): raise SystemExit("records do not match the plan")
    if (miss or bad or half) and not dry: raise SystemExit("REFUSE: the new held-out set is not complete and clean")
    import mk_data as M
    BP = M.BP; load0 = BP.load
    def load(a):
        R = [r for r in load0(a) if r["id"] in have]
        for r in R: r["official_success"] = bool(r["trunk_success_in_cap"])
        return R
    BP.load = load; M.OUT = dry or WORK + "/data/f1"; os.makedirs(M.OUT, exist_ok=True)
    W, drop = M.states_of([G + "/out_*.jsonl"], None); S = W["test_unseen"]; D = {k: {n: rd(WORK + "/data/f%d/states_%s.jsonl" % (k, n)) for n in ("train", "val", "test")} for k in range(1, 6)}; old = D[1]["test"]
    if W["train"] or W["val"]: raise SystemExit("a new record is not on a held-out task")
    tasks = {s["meta"]["task_key"] for s in old}; pool = [s for n in D[1] for s in D[1][n]]; ids = {s["meta"]["id"] for s in pool}
    if {s["meta"]["task_key"] for s in S} - tasks or any(s["meta"]["id"] in ids or not s["meta"]["id"].startswith("ho|") or s["meta"]["official_success"] != have[s["meta"]["id"]] for s in S): raise SystemExit("task / id / success check failed")
    for k in D:
        if any(s["meta"]["id"].startswith("ho|") for n in D[k] for s in D[k][n]) or {s["meta"]["id"] for n in D[k] for s in D[k][n]} != ids: raise SystemExit("an evaluation-only trunk is inside the fold data")
        if {s["meta"]["task_key"] for s in D[k]["test"]} & {s["meta"]["task_key"] for n in ("train", "val") for s in D[k][n]}: raise SystemExit("task leak in fold %d" % k)
    if S[0]["messages"][0] != old[0]["messages"][0]: raise SystemExit("system prompt differs from the old held-out states")
    if len({(s["meta"]["id"], s["meta"]["ck"]) for s in S}) != len(S): raise SystemExit("duplicate state")
    import vis_sup_lpv as V; ix = V.img_index("lpv"); noimg = [V.row_key(s) for s in S if V.row_key(s) not in ix or not all(os.path.getsize(p) > 0 for _, p in ix[V.row_key(s)])]
    if noimg: raise SystemExit("%d states have no image in the scorer's index" % len(noimg))
    cams = collections.Counter(tuple(c for c, _ in ix[V.row_key(s)]) for s in S); print("IMAGES ok: states", len(S), "camera sets", dict(cams), "image files", sum(len(ix[V.row_key(s)]) for s in S))
    flags = {}
    for k in D:
        I = {instruction(s) for n in ("train", "val") for s in D[k][n]}; flags[str(k)] = {s["meta"]["id"]: instruction(s) in I for s in D[k]["test"] + (S if k == 1 else [])}
    a, b = M.OUT + "/states_ho_new.jsonl", (dry or WORK + "/data") + "/heldout_flags.json"; M.dump(a, S); json.dump(flags, open(b, "w"), indent=0, sort_keys=True); n = lambda R: (len(R), len({s["meta"]["id"] for s in R}), len({s["meta"]["task_key"] for s in R}))
    okn = {s["meta"]["id"]: s["meta"]["official_success"] for s in S}; per = collections.Counter(s["meta"]["task_key"] for s in S); pt = collections.Counter(i.split("|")[1] + ":" + i.split("|")[2] for i in okn)
    print("NEW states / trunks / tasks", n(S), "OLD (fold 1 test)", n(old), "| planned trunks without a usable checkpoint", len(have) - n(S)[1], "| dropped", drop, "| new trunks success / failure", sum(okn.values()), len(okn) - sum(okn.values()), "| planned trunks success / failure", sum(have.values()), len(have) - sum(have.values()))
    print("new states per task", dict(sorted(per.items())), "| new trunks per suite:task", dict(sorted(pt.items())))
    for k in D:
        T = D[k]["test"] + (S if k == 1 else []); f = flags[str(k)]; print("fold", k, "test states / trunks / tasks", n(T), "| trunks whose instruction is also in this fold's train / val", sum(f.values()), "| left without them: states / trunks / tasks", n([s for s in T if not f[s["meta"]["id"]]]))
    if dry: print("MK_HO_DRY_OK"); return
    fs = [a, b] + [WORK + "/data/f%d/states_test.jsonl" % k for k in range(1, 6)]
    open(man + ".tmp", "w").write("".join("%s  %s\n" % (sha(f), os.path.relpath(f, WORK)) for f in fs)); os.replace(man + ".tmp", man); print("MK_HO_OK")


main()
