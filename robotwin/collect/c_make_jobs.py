"""Job table of the branch generation (CPU, stdlib): the 40 training tasks x clean,rand, seeds 50016-50047. jobs.csv in this folder is its output.
One unit = one (task, config, block of 16 seeds) = one shard number = one process = one out file, so every quota (4 fail / 2 succ, per process and out file) covers
16 seeds of one group. usage: python c_make_jobs.py <out.csv>"""
import csv, os, sys, zlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import rt_common as RC  # noqa: E402
hold = set(RC.holdout_tasks()); tasks = [t for t in RC.TASKS if t not in hold]; assert len(tasks) == 40
rows = []; u = 0
for b in (0, 1):
    for t in sorted(tasks, key=lambda t: zlib.crc32(t.encode())):
        for c in ("clean", "rand"):
            for i in range(16):
                s = RC.check_train_seed(50016 + 16 * b + i); rows.append(dict(id=RC.uid_of(t, c, s), task=t, config=c, seed=s, group_rank=i, shard=u))
            u += 1
assert len({r["id"] for r in rows}) == len(rows) == 2560 and u == 160
with open(sys.argv[1], "x", newline="") as f: w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
print("rows", len(rows), "units", u, "seeds", min(r["seed"] for r in rows), max(r["seed"] for r in rows), "holdout excluded", sorted(hold))
