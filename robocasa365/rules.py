"""Fixed rules of the RoboCasa365 supervisor (PROTOCOL.md, 2026-12-25), written before any outcome of the regenerated branch data was read.  Standard library only.
SPLIT   by task, from the job table alone (task key, category, number of trunks per task; no outcome):
        tasks are grouped by (category, number of trunks), groups in sorted order; inside a group tasks are sorted by sha256(SALT + task_key); all tasks in this order are dealt 0,1,2,3,0,1,...
        CROSS-FITTING: model f is trained without fold f and scores fold f; the four unseen-task score files are pooled for ONE tau.
python robocasa365/rules.py        prints the split counts and writes split.json (ids only)
Input: jobs.csv (one line per trunk), heldout_task_keys.json, heldout_task_names.json, all in this folder."""
import collections, csv, hashlib, json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get("INTERJECT_ROOT") or os.path.dirname(H); DATA = os.path.abspath(os.environ.get("INTERJECT_DATA") or os.path.join(ROOT, "data")); JOBS = H + "/jobs.csv"
GEN = DATA + "/robocasa365/gen_vpg"; OLD = DATA + "/robocasa365/gen_vpg_before_render_fix"; N_TRUNKS = 324; NFOLD = 4; SALT = "rcv_task_split_c1225|"
RULE = "validation by TASK, one of 4 folds; tasks grouped by (category, trunks), sorted by sha256('%s'+task_key), dealt round robin" % SALT
OUTCOME = "p2"       # outcome read by the calibration: "p2" = repeats 0 and 1 only, which every action has (unbiased); "p" = all repeats (calibrate.py). decided 2026-12-25 15:59, before any gain of the new data was read
BOUND = "simultaneous"  # 5% bound that holds for all thresholds together (corrects for choosing the best one); "pointwise" = calibrate.py's bound, reported only. decided 2026-12-25 15:59, before any gain of the new data was read
DEPLOY_FOLD = 0      # closed loop: tau from the four folds pooled, adapter of fold 0 (image version is the primary one). decided 2026-12-25 15:59, before any gain of the new data was read
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()


def jobs(): return list(csv.DictReader(open(JOBS, encoding="utf-8")))
def key(j): return "%s:%d" % (j["category"], int(j["task_index"]))


def folds():
    """task_key -> fold"""
    n = collections.Counter(key(j) for j in jobs()); g = collections.defaultdict(list)
    for k, v in n.items(): g[(k.split(":")[0], v)].append(k)
    order = [k for q in sorted(g) for k in sorted(g[q], key=lambda t: hashlib.sha256((SALT + t).encode()).hexdigest())]
    return {k: i % NFOLD for i, k in enumerate(order)}


def forbidden():
    """held-out task keys and task names; no trunk of the job table may belong to them.  (The 50 evaluation tasks are checked where the pairs are built.)"""
    r = json.load(open(H + "/heldout_task_keys.json")); return set(r["holdout_tasks"]), set(json.load(open(H + "/heldout_task_names.json")))


def table():
    F = folds(); J = jobs(); hk, hn = forbidden(); T = {}
    if len(J) != N_TRUNKS or len({j["id"] for j in J}) != N_TRUNKS or {key(j) for j in J} & hk or {j["task"] for j in J} & hn: raise SystemExit("RULES_STOP job table")
    for f in range(NFOLD):
        x = [j for j in J if F[key(j)] == f]; t = {key(j) for j in x}
        T[f] = dict(tasks=len(t), trunks=len(x), scenes=len({(j["task"], j["ep_seed"]) for j in x}), atomic_tasks=sum(k[0] == "a" for k in t), trunks_per_task=dict(sorted(collections.Counter(collections.Counter(key(j) for j in x).values()).items())))
    return T


if __name__ == "__main__":
    T = table(); F = folds(); print(json.dumps(T, indent=1)); s = lambda q: sum(T[f][q] for f in range(1, NFOLD))
    print("VALIDATION tasks %d trunks %d | TRAINING tasks %d trunks %d" % (T[0]["tasks"], T[0]["trunks"], s("tasks"), s("trunks")))
    json.dump(dict(rule=RULE, jobs=os.path.relpath(JOBS, ROOT), jobs_sha256=sha(JOBS), folds=T, task_fold=dict(sorted(F.items()))), open(H + "/split.json", "w"), indent=1)
