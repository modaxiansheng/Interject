"""Task folds of the RoboTwin supervisor (cross-fitting), from task NAMES only; no outcome is read. python3 -I split_rt.py -> ../split.json (robotwin/split.json).
SALT is part of the rule and must stay as it is."""
import collections, hashlib, json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H + "/../collect"); import rt_common as R
SALT = "rt_family_split_c1225|"; hold = set(R.holdout_tasks()); T = [t for t in R.TASKS if t not in hold]; assert len(T) == 40 and len(hold) == 10
fam = collections.defaultdict(list)
for t in T: fam[R.family_of(t)].append(t)
order = sorted(fam, key=lambda f: (-len(fam[f]), hashlib.sha256((SALT + f).encode()).hexdigest())); n = [0] * 4; F = {}
for f in order:      # whole families; each goes to the fold with the fewest tasks so far (ties: the lower number)
    k = n.index(min(n)); n[k] += len(fam[f])
    for t in fam[f]: F[t] = k
assert not {R.family_of(t) for t in T if F[t] == 0} & {R.family_of(t) for t in T if F[t] != 0}
print("families", len(fam), "tasks per fold", n, "families that also have a held-out task", sorted({R.family_of(t) for t in hold} & set(fam)))
json.dump(dict(salt=SALT, heldout=sorted(hold), task_fold=dict(sorted(F.items())), families={f: sorted(v) for f, v in sorted(fam.items())}), open(H + "/../split.json", "w"), indent=1)
