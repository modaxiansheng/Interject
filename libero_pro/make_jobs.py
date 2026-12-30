"""Job table with new trunks for branch collection (CPU, seconds). Eight columns, the same format as collect_branches.py make-jobs.
Only base tasks that are not held out are used (the held-out tasks are read from holdout_tasks in --stats; with 4 perturbations x 8 tasks, 32 cells are left out).
A trunk never repeats a (suite, task, init_state) of the tables given by --used.
LIBERO-PRO has only 50 initial states per task (specific_reset_id = first + env_seed % 50 in br_env.make_inproc) and the evaluation uses all of them
(env_seed = init_state), so there are two sources of new trunks, and one must be chosen:
  --pool official : baseline evaluation episodes from --official that are not used yet (the id is that of the evaluation episode, full|...|r0).
                    These are evaluation episodes: if they are used, exclude the table from the closed-loop comparison (--exclude-ids).
  --pool reseed   : uses no evaluation episode. Same unused initial states, but env_seed = init_state + 50*k (k = --reseed-k, default 1), so the seeds of
                    environment and policy differ. id = gen2|<suite>|t<task>|s<init_state>|e<env_seed>|r0. The columns official_success and official_steps
                    are those of the evaluation episode with the same initial state, for reference only: they are not results of this trunk, so
                    trunk_matches_official has no meaning in the output; use trunk_success_in_cap.
Usage: python make_jobs.py --pool <official|reseed> --out <csv> [--fail-per-task 3 --succ-per-task 1 --max-per-cell 0 --nshard 46 --used a.csv b.csv ...]"""
import argparse, csv, glob, json, os, sys
A = os.path.dirname(os.path.abspath(__file__)); V = os.path.join(A, "pregrasp")
sys.path.insert(0, V); sys.path.insert(0, os.path.join(A, "sup")); sys.path.insert(0, os.path.join(A, "branch"))
ROOT = os.environ.get("INTERJECT_ROOT") or os.path.dirname(A)
DATA = os.environ.get("INTERJECT_DATA") or os.path.join(ROOT, "data"); RUNS = os.environ.get("INTERJECT_RUNS") or os.path.join(ROOT, "runs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, choices=["official", "reseed"]); ap.add_argument("--out", required=True)
    ap.add_argument("--official", default=os.path.join(RUNS, "full_official", "out_*.jsonl"))
    ap.add_argument("--stats", default=os.path.join(DATA, "pairs_v1", "stats.json"))
    ap.add_argument("--used", nargs="*", default=[os.path.join(DATA, "gen_a", "jobs.csv"), os.path.join(DATA, "jobs_gen.csv")])
    ap.add_argument("--fail-per-task", type=int, default=3); ap.add_argument("--succ-per-task", type=int, default=1); ap.add_argument("--max-per-cell", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=46); ap.add_argument("--reseed-k", type=int, default=1)
    a = ap.parse_args()
    import collect_branches as G                          # only the pure function select_jobs (also used by make-jobs)
    hold = set(json.load(open(a.stats))["holdout_tasks"])  # for example "10:0", "goal:2"
    key = lambda su, t: "%s:%d" % (su.split("_")[1], int(t))
    used = set(); n_used_files = 0
    for f in a.used:
        if not os.path.exists(f): raise SystemExit("MISSING --used %s" % f)
        n_used_files += 1
        for r in csv.DictReader(open(f, encoding="utf-8")): used.add((r["suite"], int(r["task"]), int(r["init_state"])))
    rows = []; seen = set()
    for f in sorted(glob.glob(a.official)):
        for l in open(f):
            try: r = json.loads(l)
            except ValueError: continue
            if r.get("program_error") or r.get("success") is None or r["id"] in seen: continue
            seen.add(r["id"]); rows.append(r)
    n_all = len(rows)
    rows = [r for r in rows if key(r["suite"], r["task"]) not in hold and (r["suite"], int(r["task"]), int(r["init_state"])) not in used]
    jobs, info = G.select_jobs(rows, a.fail_per_task, a.succ_per_task, a.max_per_cell, None, "cap", (), a.nshard)
    out = []
    for r in jobs:
        s = int(r["init_state"]); assert int(r["env_seed"]) == s and 0 <= s < 50
        if a.pool == "official": out.append([r["id"], r["suite"], r["task"], s, s, r["max_steps"], int(bool(r["success"])), r["steps"]])
        else:
            e = s + 50 * a.reseed_k
            out.append(["gen2|%s|t%d|s%d|e%d|r0" % (r["suite"], int(r["task"]), s, e), r["suite"], r["task"], s, e, r["max_steps"], int(bool(r["success"])), r["steps"]])
    # check: no held-out task, no trunk used before, unique ids, and with reseed no id of an evaluation episode
    assert all(key(x[1], x[2]) not in hold for x in out) and all((x[1], int(x[2]), int(x[3])) not in used for x in out) and len({x[0] for x in out}) == len(out)
    if a.pool == "reseed": assert not any(x[0] in seen for x in out) and all(int(x[4]) >= 50 for x in out)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "suite", "task", "init_state", "env_seed", "max_steps", "official_success", "official_steps"]); w.writerows(out)
    cells = {}
    for x in out: cells[x[1]] = cells.get(x[1], 0) + 1
    print(json.dumps({"pool": a.pool, "out": a.out, "jobs": len(out), "official_fail": sum(1 - x[6] for x in out), "official_succ": sum(x[6] for x in out), "official_rows_read": n_all,
                      "candidates_after_filter": len(rows), "used_keys": len(used), "used_files": n_used_files, "holdout_tasks": sorted(hold), "base_tasks": len({key(x[1], x[2]) for x in out}),
                      "cells": len(cells), "per_cell": dict(sorted(cells.items())), "ids_are_official_eval_episodes": a.pool == "official"}, ensure_ascii=False))


if __name__ == "__main__": main()
