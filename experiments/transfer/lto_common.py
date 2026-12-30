"""Shared constants and the held-out guard.  Every script of this directory imports it."""
import hashlib, json, os, re
CODE = os.path.dirname(os.path.abspath(__file__)); P = os.environ.get("INTERJECT_ROOT") or os.path.dirname(os.path.dirname(CODE))      # code of this experiment; repository root
DATA, RUNS = (os.path.abspath(os.environ.get("INTERJECT_" + x.upper()) or os.path.join(P, x)) for x in ("data", "runs"))
H = os.path.join(RUNS, "transfer")      # working directory: data/, runs/, tmp/, logs/, FROZEN.txt, result.json
FOLDS = (2, 3, 4, 5); SEEDS = (0, 1, 2)
HOLD = frozenset("10:0 10:4 goal:2 goal:6 object:0 object:4 spatial:3 spatial:7".split())      # never used here in any role
PILOT = RUNS + "/lpv2_image"; GEN = DATA + "/gen_vis[2r]/out_*.jsonl"; E2 = RUNS + "/training_signal"
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
read = lambda f: [json.loads(l) for l in open(f)]


def base_task(m):
    """Base task from meta, recomputed three ways (suite + task number, task_key, trunk id); any disagreement or a held-out task stops the program."""
    a = "%s:%d" % (m["suite"].split("_")[1], int(m["task"])); q = m["id"].split("|"); t = [x for x in q if re.fullmatch(r"t\d+", x)]
    s = [x for x in q if x.startswith("libero_")]
    if len(t) != 1 or len(s) != 1 or "%s:%s" % (s[0].split("_")[1], t[0][1:]) != a or m.get("task_key", a) != a: raise SystemExit("inconsistent task in %s" % m["id"])
    if a in HOLD: raise SystemExit("HELD-OUT TASK %s in %s" % (a, m["id"]))
    return a


def folds():
    """fold -> its 8 left-out tasks (folds 2-5 of the training-signal experiment).  Fold 1 is the held-out set and is only used for the check."""
    F = json.load(open(os.path.join(CODE, "folds.json")))["fold"]
    if {t for t in F if F[t] == 1} != HOLD: raise SystemExit("fold 1 is not the held-out set")
    o = {f: sorted(t for t in F if F[t] == f) for f in FOLDS}
    if any(len(v) != 8 for v in o.values()) or len({t for v in o.values() for t in v}) != 32 or HOLD & {t for v in o.values() for t in v}: raise SystemExit("bad folds")
    return o


def guard(rows, tasks, what):
    """All rows belong to `tasks` (and to no held-out task)."""
    bad = {base_task(x["meta"]) for x in rows} - set(tasks)
    if bad: raise SystemExit("%s: tasks %s do not belong here" % (what, sorted(bad)))


def check_fold(f):
    """Roles of one fold's files.  -> number of rows per file"""
    F = folds(); out = set(F[f]); inn = {t for g in FOLDS if g != f for t in F[g]}; d = H + "/data/f%d/" % f; R = {n: read(d + n + ".jsonl") for n in ("pairs_train", "groups_val", "states_val", "states_out")}
    for n in ("pairs_train", "groups_val", "states_val"): guard(R[n], inn, n)
    guard(R["states_out"], out, "states_out"); ids = {n: {x["meta"]["id"] for x in v} for n, v in R.items()}
    if ids["pairs_train"] & (ids["groups_val"] | ids["states_val"]) or ids["states_out"] & (ids["pairs_train"] | ids["states_val"]) or not ids["groups_val"] <= ids["states_val"]: raise SystemExit("a trunk has two roles in fold %d" % f)
    if any(x["meta"]["split"] != "train" for x in R["pairs_train"]) or any(x["meta"]["split"] != "val" for x in R["states_val"] + R["groups_val"]): raise SystemExit("wrong split label")
    if inn & out or len(inn) != 24: raise SystemExit("folds overlap")
    return {n: len(v) for n, v in R.items()}
