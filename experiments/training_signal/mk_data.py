"""Training-signal experiment, data of the first design (CPU). 1) Re-run the pair builder in-process and take ALL its states (not only those with informative pairs);
2) draw the per-seed samples of groups AR, BR (primary) and A, B (secondary); 3) write the budget table.  Output: $INTERJECT_RUNS/training_signal/first_design/data.
Input: branch records $INTERJECT_DATA/gen_vis2 and gen_visr, pairs $INTERJECT_DATA/pairs_vis2 (which the re-run builder must reproduce byte for byte).
States: states_{train,val,test_unseen}.jsonl.  Actions are in a fixed order (continue, retry, rephrase, subgoal, pregrasp; then text), never sorted
by outcome (the builder's own groups files are sorted by success, which would let score ties pick the right answer).
  action.p     = mean of repeats j=0,1 (every action has exactly these two; not affected by the adaptive top-up)   -> used by AR, BR, A, B, tau, all metrics
  action.p_all = mean of all repeats, n_all their number                                                            -> used by C (D uses the original pairs file)
Usage: mk_data.py          mk_folds.py and mk_ho.py also import this file as a library."""
import collections, hashlib, json, os, random, shutil, sys
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get("INTERJECT_ROOT") or os.path.dirname(os.path.dirname(H)); DATA_ROOT = os.path.abspath(os.environ.get("INTERJECT_DATA") or os.path.join(ROOT, "data")); RUNS = os.path.abspath(os.environ.get("INTERJECT_RUNS") or os.path.join(ROOT, "runs"))
sys.path.insert(0, os.path.join(ROOT, "libero_pro", "sup")); sys.path.insert(0, os.path.join(ROOT, "libero_pro", "pairs")); os.chdir(ROOT)
import build_pairs_vpg2 as V2  # noqa: E402
BP = V2.BP; OUT = os.path.join(RUNS, "training_signal", "first_design", "data"); OLD = os.path.join(DATA_ROOT, "pairs_vis2"); SEEDS = (0, 1, 2)
ORDER = {"continue": 0, "retry": 1, "rephrase": 2, "subgoal": 3, "pregrasp": 4}
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
dump = lambda f, R: open(f, "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in R))


def states_of(gen, old):
    """Run the existing builder on the glob list gen; old: directory it must reproduce byte for byte (or None).  -> {split: states}, dropped."""
    keep = {}; ins = V2.install
    def install(sp, hold, rule, C, stash): keep["st"] = stash; return ins(sp, hold, rule, C, stash)
    V2.install = install; tmp = os.path.join(OUT, "_rebuild"); os.makedirs(tmp, exist_ok=True)
    sys.argv = ["build_pairs_vpg2.py", "--gen"] + gen + ["--out", tmp]; V2.main()
    same = {f: sha(os.path.join(tmp, f)) == sha(os.path.join(old, f)) for f in sorted(os.listdir(old)) if f.endswith(".jsonl")} if old else {}
    print("REBUILD_IDENTICAL", same)
    if not all(same.values()): raise SystemExit("the re-run builder does not reproduce pairs_vis2")
    shutil.rmtree(tmp); W = collections.defaultdict(list); drop = collections.Counter()
    for s in keep["st"]["S"]:
        A = []
        for x in s["acts"]:
            o2 = [int(o) for o, j in x["outcomes"] if j in (0, 1)]
            if sorted(j for _, j in x["outcomes"] if j in (0, 1)) != [0, 1]: drop["action_without_exactly_j0_j1"] += 1; continue
            A.append(dict(text=x["text"], arm=x["arm"], p=sum(o2) / 2, n=2, o2=o2, p_all=x["p"], n_all=x["n"], cand_source=x["cand_source"]))
        A.sort(key=lambda y: (ORDER[json.loads(y["text"])["action"]], y["text"])); m = dict(s["meta"], split=s["split"])
        if len(A) < 2 or sum(y["arm"] == "cont" for y in A) != 1: drop["state_unusable"] += 1; continue
        if not all(os.path.isfile(v) for v in (m.get("imgs") or {"": ""}).values()): drop["state_without_image"] += 1; continue
        W[s["split"]].append(dict(messages=s["messages"], meta=m, informative=bool(s["informative"]), actions=A))
    return W, dict(drop)


def build():
    W, drop = states_of([os.path.join(DATA_ROOT, "gen_vis2/out_*.jsonl"), os.path.join(DATA_ROOT, "gen_visr/out_*.jsonl")], OLD)
    for sp in V2.SPLITS: dump(os.path.join(OUT, "states_%s.jsonl" % sp), W[sp])
    return W, drop


class PA: margin = 0.5; min_conf = 0.85      # the normal rule (D's pairs file); here only to count what the first version of B kept
class P0: margin = 0.5; min_conf = 0.0       # B and BR: no confidence cut-off, the confidence weight stays


def contrast(name, sd, S, two, row):
    """Pairs of a two-actions-per-state sample.  S: states; two(s) -> the two actions."""
    rows = []; pairs = []; c = collections.Counter(); act = lambda t: json.loads(t)["action"]; types = collections.Counter()
    for s in S:
        ys = two(s); X = [dict(y, n=2, outcomes=[(o, j) for j, o in enumerate(y["o2"])]) for y in ys]; X.sort(key=lambda y: -y["p"]); q = BP.informative_pairs(X, P0)
        if bool(q) != (X[0]["p"] != X[1]["p"]): raise SystemExit("an untied pair was dropped")
        rows.append(dict(id=s["meta"]["id"], ck=s["meta"]["ck"], texts=[y["text"] for y in ys], o2=[y["o2"] for y in ys], pair=bool(q))); types.update(act(y["text"]) for y in ys); c["tie"] += not q
        for x, y, cf in q:
            pairs.append(dict(messages=s["messages"], meta=s["meta"], chosen=x["text"], rejected=y["text"], weight=round(BP.pair_weight(x, y, cf, "conf"), 3), conf=round(cf, 4), flip=False, p_chosen=x["p"], p_rejected=y["p"], n_chosen=2, n_rejected=2))
            cc, cr = act(x["text"]) == "continue", act(y["text"]) == "continue"; old = cf >= PA.min_conf; c["old"] += old; c["cont_chosen"] += cc; c["cont_rejected"] += cr; c["old_cont_chosen"] += old and cc; c["old_cont_rejected"] += old and cr
    d = os.path.join(OUT, "%s_s%d" % (name, sd)); os.makedirs(d, exist_ok=True); dump(d + "/sample.jsonl", rows); dump(d + "/pairs_train.jsonl", pairs)
    row(group=name, seed=sd, states=len(S), actions=2 * len(S), branch_runs=4 * len(S), train_examples=len(pairs), tied_states=c["tie"], continue_chosen=c["cont_chosen"], continue_rejected=c["cont_rejected"],
        with_old_cutoff_0_85=dict(pairs=c["old"], continue_chosen=c["old_cont_chosen"], continue_rejected=c["old_cont_rejected"]), weight_sum=round(sum(x["weight"] for x in pairs), 2), actions_by_type=dict(types))


def main():
    os.makedirs(OUT, exist_ok=True); W, drop = build(); T = W["train"]; args = json.load(open(os.path.join(OLD, "stats.json")))["args"]
    if (args["margin"], args["min_conf"], args["pair_weight"], args["label"]) != (PA.margin, PA.min_conf, "conf", "cap"): raise SystemExit("pair rule changed")
    N = len(T) // 2 * 2; B = []; k = lambda s: (s["meta"]["id"], s["meta"]["ck"])
    def row(**kw): B.append(kw); print("BUDGET", json.dumps(kw))
    runs = lambda R: sum(y["n_all"] for s in R for y in s["actions"]); npair = sum(1 for _ in open(os.path.join(OLD, "pairs_train.jsonl")))
    for sd in SEEDS:
        r = random.Random("exp2|A|%d" % sd); S = r.sample(T, N); rows = []
        for s in S: y = r.choice(s["actions"]); rows.append(dict(id=k(s)[0], ck=k(s)[1], text=y["text"], y=y["p"], o2=y["o2"]))
        dump(os.path.join(OUT, "A_s%d.jsonl" % sd), rows); c = collections.Counter(json.loads(x["text"])["action"] for x in rows)
        row(group="A", seed=sd, states=N, actions=N, branch_runs=2 * N, train_examples=N, tied_states=None, mean_label=round(sum(x["y"] for x in rows) / N, 4), actions_by_type=dict(c))
        r = random.Random("exp2|B|%d" % sd); S = r.sample(T, N // 2); contrast("B", sd, S, lambda s: r.sample(s["actions"], 2), row)
        # primary pair.  AR: every state one action, continue with probability 1/2 (exactly half of the randomly ordered states), else a uniformly random executed intervention.  BR: half the states, both.
        cont = lambda s: next(y for y in s["actions"] if y["arm"] == "cont"); itv = lambda s: r.choice([y for y in s["actions"] if y["arm"] != "cont"])
        r = random.Random("exp2|AR|%d" % sd); S = r.sample(T, N); rows = []; h = N // 2
        for i, s in enumerate(S): y = cont(s) if i < h else itv(s); rows.append(dict(id=k(s)[0], ck=k(s)[1], text=y["text"], y=y["p"], o2=y["o2"]))
        dump(os.path.join(OUT, "AR_s%d.jsonl" % sd), rows); c = collections.Counter(json.loads(x["text"])["action"] for x in rows); mean = lambda R: round(sum(x["y"] for x in R) / len(R), 4)
        row(group="AR", seed=sd, states=N, actions=N, branch_runs=2 * N, train_examples=N, mean_label=mean(rows), mean_label_continue=mean(rows[:h]), mean_label_intervention=mean(rows[h:]), actions_by_type=dict(c))
        r = random.Random("exp2|BR|%d" % sd); S = r.sample(T, N // 2); contrast("BR", sd, S, lambda s: [cont(s), itv(s)], row)
    na = sum(len(s["actions"]) for s in T)
    row(group="C", seed="all", states=len(T), actions=na, branch_runs=runs(T), train_examples=na, mean_label=round(sum(y["p_all"] for s in T for y in s["actions"]) / na, 4))
    row(group="D", seed="all", states=len(T), actions=na, branch_runs=runs(T), train_examples=npair)
    info = {sp: dict(states=len(W[sp]), trunks=len({s["meta"]["id"] for s in W[sp]}), tasks=len({s["meta"]["task_key"] for s in W[sp]}), actions=sum(len(s["actions"]) for s in W[sp]), informative=sum(s["informative"] for s in W[sp])) for sp in V2.SPLITS}
    tr = {s["meta"]["task_key"] for sp in ("train", "val") for s in W[sp]} & {s["meta"]["task_key"] for s in W["test_unseen"]}; ids = {s["meta"]["id"] for s in T} & {s["meta"]["id"] for s in W["val"]}
    if tr or ids: raise SystemExit("LEAK %s %s" % (tr, ids))
    fs = sorted(os.path.join(d, f) for d, _, F in os.walk(OUT) for f in F if f.endswith(".jsonl") and f != "states_ho_new.jsonl")
    json.dump(dict(info=info, dropped=drop, budget=B, sha256={os.path.relpath(f, OUT): sha(f) for f in fs}), open(os.path.join(OUT, "budget.json"), "w"), indent=1); print("INFO", json.dumps(info), "DROP", drop); print("MK_DATA_OK")


if __name__ == "__main__": main()
