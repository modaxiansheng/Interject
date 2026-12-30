"""job tables. python mk_tables.py pilot <n per task> | official (needs the simulator environment) <out.csv>. pilot = held-out generation tasks with generation seeds, taken from the full generation table named by RC_JOBS_GEN; official = the 2500 evaluation episodes (only writes the table)."""
import csv, json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import run_rcv as W
K = ["id", "task", "task_index", "category", "split", "build_seed", "ep_seed", "horizon", "rep"]; kind, out = sys.argv[1], sys.argv[-1]; rd = lambda p: list(csv.DictReader(open(os.path.join(W.RCD, p))))
if kind == "pilot":
    n = int(sys.argv[2]); by = {}; [by.setdefault(r["task"], []).append(r) for r in rd(os.environ["RC_JOBS_GEN"]) if r["task"] in W.HOLD]; R = [r for t in sorted(by) for r in sorted(by[t], key=lambda r: (int(r["rep"]), int(r["ep_seed"])))[:n]]; W.check_table(R, "pilot")
else:
    from robocasa.utils.dataset_registry_utils import get_task_horizon
    R = [dict(id=e["id"], task=e["task"], task_index=e["task_index"], category=e["category"], split="pretrain", build_seed=7, ep_seed=e["ep_seed"], horizon=get_task_horizon(e["task"]), rep=0) for e in W.CL.episodes("pretrain", 7, 50)]
with open(out, "w", newline="") as f: w = csv.DictWriter(f, K); w.writeheader(); w.writerows([{k: r[k] for k in K} for r in R])
print(kind, len(R), "episodes ->", out)
