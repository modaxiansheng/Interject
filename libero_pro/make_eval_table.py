"""Episode table of the full LIBERO-PRO evaluation: 4 base suites x 4 perturbations x 10 tasks x 50 initial states = 8000 rows.
Columns: id,suite,task,init_state,env_seed,max_steps. env_seed = init_state, id = full|<suite>|t<task>|s<init_state>|a|r0 ("a": plain policy, "r0": first run).
The rows go through all suites and tasks for one initial state before the next one, so that any first part of the table and every shard is mixed.
Usage: python make_eval_table.py [out.csv, default $INTERJECT_DATA/jobs_full.csv]"""
import csv, os, sys

STEPS = {"spatial": 220, "object": 280, "goal": 300, "10": 520}   # step limit of each base suite
PERTURBATIONS = ("lan", "object", "swap", "task")
ROOT = os.environ.get("INTERJECT_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("INTERJECT_DATA") or os.path.join(ROOT, "data")


def rows():
    for s in range(50):
        for t in range(10):
            for base, cap in STEPS.items():
                for p in PERTURBATIONS:
                    suite = "libero_%s_%s" % (base, p); yield ["full|%s|t%d|s%d|a|r0" % (suite, t, s), suite, t, s, s, cap]


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DATA, "jobs_full.csv"); os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["id", "suite", "task", "init_state", "env_seed", "max_steps"]); w.writerows(rows())
    print("wrote", out)
