"""Fold data of the 5-fold cross-test (CPU, no model score).  mk_folds.py   -> data/f1 .. data/f5, data/folds_info.json in $INTERJECT_RUNS/training_signal
Pool = the 1,739 states of the first design (first_design/data/states_{train,val,test_unseen}.jsonl from mk_data.py, sha256 checked against first_design/FROZEN.txt); rows are copied
byte for byte, so meta.split keeps the label of the first design: a row's role in a fold is the file it is in.
Fold k (folds.json): test = all states of its 8 tasks.  The other 32 tasks: a trunk keeps its train / val label; trunks of the 8 original held-out tasks
(only in folds 2-5) get the repository's rule for new trunks, sha256(id)[:8] % 4 == 0 -> val, else train.  Order inside a file = order of the pool (train, val, test_unseen).
Samples per fold and seed, with the random strings of mk_data.py:  AR_s<seed>.jsonl, BR_s<seed>/{sample,pairs_train}.jsonl (mk_data.contrast, unchanged) and
BRo_s<seed>.jsonl = both sequences of EVERY sampled BR state (tied states included), each with the soft label mean(repeats 0,1).
raw_index.jsonl: goal of every trunk, used only to count goals shared between folds.
Assertions: every state / task tested exactly once; no task and no trunk shared between a fold's train / val and its test, nor between train and val;
fold 1 byte-identical to first_design/data; AR, BR, BRo have the same number of branch runs within a fold; counts equal those of the recorded branch data
(STUDY_* below), so the script stops on any other set of branches."""
import collections, hashlib, json, os, random, sys
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get("INTERJECT_ROOT") or os.path.dirname(os.path.dirname(H)); RUNS = os.environ.get("INTERJECT_RUNS") or os.path.join(ROOT, "runs"); WORK = os.path.join(RUNS, "training_signal")
OLD = os.path.join(WORK, "first_design"); DATA = os.path.join(WORK, "data"); SEEDS = (0, 1, 2)
assert os.path.isdir(OLD), OLD
import mk_data as M  # noqa: E402   (only contrast, dump and sha are used here)
sha = M.sha; norm = lambda t: " ".join(t.lower().split()).rstrip(".")
STUDY_UNTIED = {1: (104, 96, 99), 2: (75, 87, 91), 3: (70, 81, 79), 4: (76, 71, 89), 5: (93, 86, 89)}      # untied pairs per fold and seed, from an independent implementation
STUDY_SIZES = {1: (1237, 376, 126), 2: (1057, 280, 402), 3: (1037, 298, 404), 4: (1008, 329, 402), 5: (1025, 309, 405)}      # states per fold: train, val, test
STUDY_INS = [43, 46, 57, 61, 46]; STUDY_GOAL = [58, 115, 127, 129, 83]


def instruction(s):
    l = s["messages"][-1]["content"].split("\n")[0]; a = 'Task instruction given to the policy: "'
    if not (l.startswith(a) and l.endswith('"')): raise SystemExit("unexpected prompt")
    return norm(l[len(a):-1])


def out(*p):
    f = os.path.join(DATA, *p)
    if not os.path.abspath(f).startswith(DATA + "/"): raise SystemExit("path outside data/: %s" % f)
    os.makedirs(os.path.dirname(f), exist_ok=True); return f


def main():
    if os.path.exists(os.path.join(WORK, "FROZEN.txt")): raise SystemExit("FROZEN.txt exists: the fold data are frozen")
    fz = dict(l.split()[::-1] for l in open(OLD + "/FROZEN.txt")); F = json.load(open(H + "/folds.json"))["fold"]; pool = []
    for sp in ("train", "val", "test_unseen"):
        f = OLD + "/data/states_%s.jsonl" % sp
        if sha(f) != fz["data/states_%s.jsonl" % sp]: raise SystemExit("%s differs from the first design's FROZEN.txt" % f)
        pool += [(sp, l, json.loads(l)) for l in open(f)]
    tasks = sorted({s["meta"]["task_key"] for _, _, s in pool}); hold = sorted({s["meta"]["task_key"] for sp, _, s in pool if sp == "test_unseen"})
    assert len(pool) == 1739 and len(tasks) == 40 and sorted(F) == tasks and sorted(t for t in F if F[t] == 1) == hold, "folds.json does not fit the pool"
    for k in range(1, 6): assert collections.Counter(t.split(":")[0] for t in F if F[t] == k) == {"10": 2, "goal": 2, "object": 2, "spatial": 2}, k
    hv = lambda i: int(hashlib.sha256(i.encode()).hexdigest()[:8], 16) % 4 == 0; goal = {}
    for l in open(H + "/raw_index.jsonl"): r = json.loads(l); goal[r["id"]] = json.dumps(r["goal"], sort_keys=True)
    key = lambda s: (s["meta"]["id"], s["meta"]["ck"]); cont = lambda s: next(y for y in s["actions"] if y["arm"] == "cont"); info = {}; tested = collections.Counter(); B = []
    def row(**kw): B.append(dict(kw, fold=k)); print("BUDGET", json.dumps(B[-1]))
    for k in range(1, 6):
        A = dict(train=[], val=[], test=[])
        for sp, l, s in pool: A["test" if F[s["meta"]["task_key"]] == k else sp if sp != "test_unseen" else ("val" if hv(s["meta"]["id"]) else "train")].append((l, s))
        ids = {n: {s["meta"]["id"] for _, s in R} for n, R in A.items()}; tk = {n: {s["meta"]["task_key"] for _, s in R} for n, R in A.items()}
        assert not (ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"]), "a trunk is in two parts of fold %d" % k
        assert not (tk["train"] | tk["val"]) & tk["test"] and tk["test"] == {t for t in F if F[t] == k} and len(tk["train"] | tk["val"]) == 32, "task leak in fold %d" % k
        assert sum(len(R) for R in A.values()) == len(pool) and len({key(s) for R in A.values() for _, s in R}) == len(pool)
        assert tuple(len(A[n]) for n in ("train", "val", "test")) == STUDY_SIZES[k], (k, {n: len(R) for n, R in A.items()})
        tested.update(key(s) for _, s in A["test"]); M.OUT = out("f%d" % k, "x")[:-2]
        for n, R in A.items(): open(out("f%d" % k, "states_%s.jsonl" % n), "w").write("".join(l for l, _ in R))
        T = [s for _, s in A["train"]]; N = len(T) // 2 * 2; h = N // 2; mean = lambda R: round(sum(x["y"] for x in R) / len(R), 4); act = lambda x: json.loads(x["text"])["action"]
        for sd in SEEDS:      # exactly the draws of mk_data.main
            r = random.Random("exp2|AR|%d" % sd); itv = lambda s: r.choice([y for y in s["actions"] if y["arm"] != "cont"]); S = r.sample(T, N); rows = []
            for i, s in enumerate(S): y = cont(s) if i < h else itv(s); rows.append(dict(id=key(s)[0], ck=key(s)[1], text=y["text"], y=y["p"], o2=y["o2"]))
            M.dump(out("f%d" % k, "AR_s%d.jsonl" % sd), rows)
            row(group="AR", seed=sd, states=N, sequences=N, branch_runs=2 * N, train_examples=N, mean_label=mean(rows), mean_label_continue=mean(rows[:h]), mean_label_intervention=mean(rows[h:]), actions_by_type=dict(collections.Counter(map(act, rows))))
            r = random.Random("exp2|BR|%d" % sd); S = r.sample(T, N // 2); M.contrast("BR", sd, S, lambda s: [cont(s), itv(s)], row); b = B[-1]
            assert b["train_examples"] == STUDY_UNTIED[k][sd] and b["branch_runs"] == 2 * N == B[-2]["branch_runs"], (k, sd, b)
            rows = [dict(id=x["id"], ck=x["ck"], text=t, y=sum(o) / 2, o2=o) for x in map(json.loads, open(out("f%d" % k, "BR_s%d" % sd, "sample.jsonl"))) for t, o in zip(x["texts"], x["o2"])]
            assert len(rows) == N and [x["id"] for x in rows[::2]] == [s["meta"]["id"] for s in S] and all(act(x) == "continue" for x in rows[::2]) and not any(act(x) == "continue" for x in rows[1::2])
            st = {key(s): s for s in S}
            for x in rows: assert [y["o2"] for y in st[x["id"], x["ck"]]["actions"] if y["text"] == x["text"]] == [x["o2"]]      # labels are the state's own outcomes
            M.dump(out("f%d" % k, "BRo_s%d.jsonl" % sd), rows)
            row(group="BRo", seed=sd, states=N // 2, sequences=N, branch_runs=2 * N, train_examples=N, mean_label=mean(rows), mean_label_continue=mean(rows[::2]), mean_label_intervention=mean(rows[1::2]),
                states_with_equal_labels=sum(a["y"] == c["y"] for a, c in zip(rows[::2], rows[1::2])), actions_by_type=dict(collections.Counter(map(act, rows))))
        I = {instruction(s) for n in ("train", "val") for _, s in A[n]}; G = {goal[s["meta"]["id"]] for n in ("train", "val") for _, s in A[n]}; te = [s for _, s in A["test"]]
        fi = [s for s in te if instruction(s) in I]; fg = [s for s in te if goal[s["meta"]["id"]] in G]; nid = lambda R: len({s["meta"]["id"] for s in R}); d = lambda R: dict(states=len(R), trunks=len({s["meta"]["id"] for _, s in R}), tasks=len({s["meta"]["task_key"] for _, s in R}))
        ok = {s["meta"]["id"]: bool(s["meta"]["official_success"]) for _, s in A["val"]}; ot = {s["meta"]["id"]: bool(s["meta"]["official_success"]) for s in te}
        info[k] = dict(test_tasks=sorted(tk["test"]), train=d(A["train"]), val=d(A["val"]), test=d(A["test"]), val_trunks_success=sum(ok.values()), val_trunks_failure=len(ok) - sum(ok.values()), test_trunks_success=sum(ot.values()), test_trunks_failure=len(ot) - sum(ot.values()),
                       train_actions=sum(len(s["actions"]) for s in T), N=N, test_states_instruction_in_train_val=len(fi), test_trunks_instruction_in_train_val=nid(fi), test_states_goal_in_train_val=len(fg), test_trunks_goal_in_train_val=nid(fg),
                       test_states_left_without_shared_instruction=len(te) - len(fi), test_tasks_left_without_shared_instruction=len({s["meta"]["task_key"] for s in te if instruction(s) not in I}))
        print("FOLD", k, json.dumps(info[k]))
    assert len(tested) == len(pool) and set(tested.values()) == {1}, "a state is not tested exactly once"
    assert [info[k]["test_states_instruction_in_train_val"] for k in range(1, 6)] == STUDY_INS and [info[k]["test_states_goal_in_train_val"] for k in range(1, 6)] == STUDY_GOAL, "overlap counts differ from the feasibility study"
    same = {}
    for a, b in [("states_train.jsonl",) * 2, ("states_val.jsonl",) * 2, ("states_test.jsonl", "states_test_unseen.jsonl")] + [(n, n) for sd in SEEDS for n in ("AR_s%d.jsonl" % sd, "BR_s%d/sample.jsonl" % sd, "BR_s%d/pairs_train.jsonl" % sd)]:
        same[a] = sha(out("f1", a)) == sha(OLD + "/data/" + b) == fz["data/" + b]
    print("FOLD1_IDENTICAL_TO_FIRST_DESIGN", same)
    if not all(same.values()) or len(same) != 12: raise SystemExit("fold 1 is not byte-identical to first_design/data")
    ob = json.load(open(OLD + "/data/budget.json"))["budget"]; cd = [dict(b, fold=1) for b in ob if b["group"] in "CD"]; assert len(cd) == 2
    for b in B:
        if b["fold"] == 1 and b["group"] in ("AR", "BR"): o = next(x for x in ob if (x["group"], x["seed"]) == (b["group"], b["seed"])); assert all(b[q] == o[q] for q in o if q in b and q != "fold"), (b, o)
    fs = sorted(os.path.join(d, f) for d, _, Fs in os.walk(DATA) for f in Fs if f.endswith(".jsonl") and "/f" in d)
    json.dump(dict(folds=info, budget=B + cd, fold1_identical=same, sha256={os.path.relpath(f, DATA): sha(f) for f in fs}), open(out("folds_info.json"), "w"), indent=1); print("MK_FOLDS_OK files", len(fs))


if __name__ == "__main__": main()
