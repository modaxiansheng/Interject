"""Job tables for the closed loop (CPU).  python mk_tables.py pilot <out.csv> [per_cell=25]   |   python mk_tables.py smoke <out.csv> [n_object=6] [n_spatial=2]
pilot: held-out tasks only, per_cell episodes for every suite, env_seed = init_state + 100, ids pilot1|...; no episode of the official table.  jobs_pilot.csv in this folder is its output.
smoke: a few rows of the data-generation job table (env_seed = init_state + 50, no held-out task), to try the pipeline.
Reads from INTERJECT_DATA: jobs_full.csv (official episode table), pairs_v1/stats.json (its holdout_tasks), and for smoke jobs_gen2.csv.
Columns of the output: id, suite, task, init_state, env_seed, max_steps."""
import csv, json, os, sys
ROOT = os.environ.get("INTERJECT_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); DATA = os.environ.get("INTERJECT_DATA") or os.path.join(ROOT, "data")
rd = lambda f: list(csv.DictReader(open(os.path.join(DATA, f))))
COL = ["id", "suite", "task", "init_state", "env_seed", "max_steps"]; kind, out = sys.argv[1:3]; arg = [int(x) for x in sys.argv[3:]]
off = rd("jobs_full.csv"); hold = set(json.load(open(os.path.join(DATA, "pairs_v1/stats.json")))["holdout_tasks"]); key = lambda r: "%s:%d" % (r["suite"].split("_")[1], int(r["task"]))
rows = []
if kind == "pilot":
    n = (arg or [25])[0]
    for su in sorted({r["suite"] for r in off}):
        ts = sorted({int(r["task"]) for r in off if r["suite"] == su and key(r) in hold}); caps = {int(r["task"]): r["max_steps"] for r in off if r["suite"] == su}
        for j, t in enumerate(ts):
            m = n // len(ts) + (j < n % len(ts))                                  # m initial states spread evenly over 0..49
            for i in range(m): s = i * 50 // m; rows.append(dict(id="pilot1|%s|t%d|s%d|e%d" % (su, t, s, s + 100), suite=su, task=t, init_state=s, env_seed=s + 100, max_steps=caps[t]))
    assert all(key(r) in hold and r["env_seed"] == r["init_state"] + 100 for r in rows)
else:
    want = dict(zip(("object", "spatial"), arg or [6, 2])); seen = set()
    for b, n in want.items():
        c = [r for r in rd("jobs_gen2.csv") if r["suite"].split("_")[1] == b and key(r) not in hold]; k = 0
        for w in "10" * n:                                                       # alternate between episodes whose official run succeeded / failed, one per (suite, task)
            for r in c:
                if k < n and r["official_success"] == w and (r["suite"], r["task"]) not in seen: seen.add((r["suite"], r["task"])); rows.append({x: r[x] for x in COL}); k += 1; break
    assert all(key(r) not in hold and int(r["env_seed"]) >= 50 for r in rows)
ids = {r["id"] for r in rows}; assert len(ids) == len(rows) and not ids & {r["id"] for r in off} and not {(r["suite"], str(r["task"]), str(r["env_seed"])) for r in rows} & {(r["suite"], r["task"], r["env_seed"]) for r in off}
with open(out, "w", newline="") as f: w = csv.DictWriter(f, COL); w.writeheader(); w.writerows(rows)
cells = {}
for r in rows: cells[r["suite"]] = cells.get(r["suite"], 0) + 1
print(kind, len(rows), "rows, cells", cells, "tasks", sorted({key(r) for r in rows}))
