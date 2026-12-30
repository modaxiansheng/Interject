"""Pairs + all-state menus with the split by task. CPU:   python build.py --name pairs_f0 [--fold 0]        |  code test on other data (rules.OLD):  python build.py --name TEST_x --test-data
Runs build_pairs_rcv.py from its own source in memory (sha256 pinned); two replacements: the split (rules.py instead of a hash of the trunk id) and its description. Pair rule, prompt, images, held-out checks: unchanged.
Output: $INTERJECT_DATA/robocasa365/pairs/<name>/. Adds to it:  states_val.jsonl  EVERY checkpoint of the validation tasks, equal outcomes included; actions in MENU order (the builder's groups are sorted by outcome, which would favour the best action in a score tie)
                        trunks.jsonl      every trunk of both sides, also those without a checkpoint record (needed for the calibration weights)
                        base.json         success of all trunks before any selection = natural success weight"""
import argparse, collections, glob, json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(H)); import rules as U  # noqa: E402
SRC = H + "/build_pairs_rcv.py"; SRC_SHA = "8c7a7259dd28f93aa273a03497735abe068712deff6806e6ca40769d4c4e84af"
REP = [("is_val = lambda i: int(hashlib.sha256(i.encode()).hexdigest()[:8], 16) % 4 == 0", "is_val = TASK_SPLIT"), ('val_rule="int(sha256(id)[:8],16)%4==0"', "val_rule=TASK_RULE")]
stop = lambda *x: sys.exit("BUILD_STOP " + " ".join(map(str, x)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--fold", type=int, default=0, choices=range(U.NFOLD)); ap.add_argument("--test-data", action="store_true"); a = ap.parse_args()
    if a.test_data != a.name.startswith("TEST_"): stop("names of test output start with TEST_, others must not")
    gen = U.OLD if a.test_data else U.GEN; out = U.DATA + "/robocasa365/pairs/" + a.name; gate = None
    if os.path.exists(out): stop("exists:", out)
    if not a.test_data:
        g = U.DATA + "/robocasa365/gate_%s.json" % os.path.basename(gen)
        if not os.path.exists(g): stop("run gate.py first")
        gate = json.load(open(g)); now = {os.path.relpath(f, gen) for f in glob.glob(gen + "/out_*.jsonl") + glob.glob(gen + "/img/*.tar")}
        if now != set(gate["files"]) or any(U.sha(os.path.join(gen, k)) != v for k, v in gate["files"].items()): stop("generation files changed after the gate")
    F = U.folds(); K = {j["id"]: U.key(j) for j in U.jobs()}; src = open(SRC, encoding="utf-8").read()
    if U.sha(SRC) != SRC_SHA: stop("build_pairs_rcv.py changed")
    for x, y in REP:
        if src.count(x) != 1: stop("patch target", x[:60])
        src = src.replace(x, y)
    os.makedirs(os.path.dirname(out), exist_ok=True); sys.argv = [SRC, "--gen", gen + "/out_*.jsonl", "--out", out]
    N = {"__name__": "build_pairs_rcv_by_task", "__file__": SRC, "TASK_SPLIT": lambda i: F[K[i]] == a.fold, "TASK_RULE": U.RULE + "; validation fold %d" % a.fold}; exec(compile(src, SRC, "exec"), N)
    ST, SV, BP = N["ST"], N["SV"], N["BP"]; R, S, sp = ST["recs"], ST["S"], ST["sp"]; hk, hn = U.forbidden(); sysp = SV.system_prompt()
    if {r["id"] for r in R} != set(K) or any(BP.task_key(r) != K[r["id"]] for r in R): stop("records are not the 324 trunks of the job table")
    tk = {s: {K[i] for i in sp if sp[i] == s} for s in ("train", "val")}
    if tk["train"] & tk["val"] or (tk["train"] | tk["val"]) & hk or {r["task_name"] for r in R} & (hn | set(N["RC"].TARGET50)): stop("task split")
    rec = {r["id"]: r for r in R}; nck = sum(len(r["checkpoints"]) for r in R)
    if nck != len(S): stop("checkpoints %d but states %d: some checkpoint was dropped" % (nck, len(S)))
    n = collections.Counter(); have = set()
    with open(out + "/states_val.jsonl", "w", encoding="utf-8") as f:
        for s in S:
            m = s["meta"]; side = sp[m["id"]]; n["states_" + side] += 1; ps = [x["p"] for x in s["acts"]]; n["equal_outcome_states_" + side] += len(set(ps)) == 1; n["informative_states_" + side] += bool(s["informative"])
            if side != "val": continue
            menu = SV.validate(s["messages"], sysp); by = {x["text"]: x for x in s["acts"]}
            if set(menu) != set(by) or len(by) != len(s["acts"]): stop("menu and executed actions differ", m["id"], m["ck"])
            A = [{**{k: by[t][k] for k in ("text", "arm", "p", "n", "cand_source")}, "p2": sum(o for o, j in by[t]["outcomes"] if j < 2) / 2, "outcomes": sorted([j, int(o)] for o, j in by[t]["outcomes"])} for t in menu]
            if any([j for j, _ in x["outcomes"]][:2] != [0, 1] for x in A): stop("repeats 0 and 1 missing", m["id"], m["ck"])
            have.add((m["id"], m["ck"])); f.write(json.dumps({"messages": s["messages"], "meta": dict(m, split="val"), "informative": bool(s["informative"]), "actions": A}, ensure_ascii=False) + "\n")
    keep = {i: r["cfg"]["succ_keep"] for i, r in rec.items()}
    with open(out + "/trunks.jsonl", "w") as f:
        for i in sorted(rec):
            r = rec[i]; q = dict(id=i, task_key=K[i], fold=F[K[i]], side=sp[i], success=bool(r["trunk_success_in_cap"]), n_ck_candidates=int(r["n_ck_candidates"]), n_ck=len(r["checkpoints"]), thinned=r.get("branch_skipped") == "trunk_success" and r["n_ck_candidates"] > 0, abandoned_ck=len(r.get("abandoned_ck_steps") or []), succ_keep=keep[i])
            if r.get("branch_skipped") not in (None, "trunk_success") or (q["n_ck"] == 0) != (q["thinned"] or q["n_ck_candidates"] == 0): stop("trunk without checkpoints for an unknown reason", i)
            f.write(json.dumps(q) + "\n"); s = q["side"]; n["trunks_" + s] += 1; n["trunks_thinned_" + s] += q["thinned"]; n["trunks_never_at_a_checkpoint_" + s] += q["n_ck_candidates"] == 0; n["abandoned_later_checkpoints_" + s] += q["abandoned_ck"]
    ns = sum(bool(r["trunk_success_in_cap"]) for r in R); json.dump(dict(base=ns / len(R), successes=ns, trunks=len(R), source=gen, test_only=a.test_data, note="success of ALL trunks of the generation run, before thinning"), open(out + "/base.json", "w"), indent=1)
    f = out + "/stats.json"; st = json.load(open(f)); flips = {"flips": st["flips"], "flip_pairs": {k: v for k, v in st["counts"].items() if k.startswith("flip_pairs")}, "rejected": st["flip_rule"]["rejected_candidates"]}
    st["train_c1225"] = dict(split=N["TASK_RULE"], fold=a.fold, tasks={k: sorted(v) for k, v in tk.items()}, counts=dict(sorted(n.items())), flips=flips, test_only=a.test_data, gate=gate and {k: gate[k] for k in ("gen", "time", "identity")}, code={"rules.py": U.sha(U.H + "/rules.py"), "build.py": U.sha(H + "/build.py")}); json.dump(st, open(f, "w"), ensure_ascii=False, indent=1)
    if a.test_data: open(out + "/TEST_ONLY_contaminated_data_never_a_result", "w").close()
    print("==== train_c1225"); print(json.dumps(dict(tasks={k: len(v) for k, v in tk.items()}, **dict(sorted(n.items()))), indent=1)); print("FLIP_PAIRS", json.dumps(flips)); print("BASE %d / %d = %.6f" % (ns, len(R), ns / len(R))); print("BUILD_OK", out)


if __name__ == "__main__": main()
