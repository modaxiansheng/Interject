"""RoboCasa version of build_pairs: runs main() of libero_pro/sup/build_pairs.py with some functions replaced in this process (the file is not changed):
  1) prompts of the RoboCasa version (rc_common.patch_sup_common: proprioception and progress only, no objects or scene list, no pregrasp in the menu);
  2) the test "nearly the same state" for decision-flip pairs, sdist: only checkpoints of the same scene (same split, task and episode seed = same kitchen and objects) are compared.
     One scene can have several trunks (--trunks-per-seed of the job table, other policy noise), so pairs across trunks are possible; other seeds are other kitchens and cannot be compared.
     Distance = largest coordinate difference of end effector (relative to the base), base and all objects (ck.oracle.obj_pos: simulator state for labels, never in a prompt);
     not comparable if the gripper is open in one and closed in the other, or if the success flags differ;
  3) task key = "<atomic|composite>:<index in all_tasks>" (suite = rc_<category>_<split>); held-out tasks are stratified by atomic / composite;
  4) the val split is made by whole scenes (all trunks of a scene go to the same side), otherwise flip pairs of one scene would be lost (split_differs);
  5) truncated windows: if a branch window is shorter than the horizon (SUP_RC_BRANCH_MAX>0), "no success in the window" does not mean "failure within the horizon":
     checkpoints with truncated branches (window_truncated) are dropped (--keep-truncated keeps them); counts per intervention are in <out>/rc_stats.json;
  6) <out>/rc_stats.json also holds the sha256 of the imported modules and the values of dep_sha256 found in the records;
  7) ids are unique: load of build_pairs.py keeps the first record without error of every id; the number of dropped ones is duplicate_ids_dropped in rc_stats.json.
The pipeline runs this file through build_pairs_rcv.py (prompt with camera pregrasp) and build.py (split by task).
Usage: python rc_build_pairs.py --gen '<data>/out_*.jsonl' --out <folder> [--keep-truncated] [other arguments of build_pairs.py]
"""
import collections, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "collect"))
import rc_common as RC  # noqa: E402

RC.patch_sup_common()
import build_pairs as BP  # noqa: E402

KEEP_TRUNC = "--keep-truncated" in sys.argv
if KEEP_TRUNC: sys.argv.remove("--keep-truncated")
RCSTATS = {"truncated_branches_by_arm": collections.Counter(), "branches_by_arm": collections.Counter(), "checkpoints_dropped_truncated": 0,
           "keep_truncated": KEEP_TRUNC, "dep_sha256_this_run": RC.DEP_SHA, "dep_sha256_in_records": collections.Counter(), "scenes": 0, "trunks": 0}


def scene_of(r):
    """Same scene = same split, task and episode seed (gym.make(seed=7) + reset(seed=episode seed) fix kitchen and objects)."""
    return r.get("scene") or "%s|%s|%s" % (r.get("split"), r.get("task_name"), r.get("env_seed"))


def sdist_rc(s1, s2):
    r1, r2 = s1["rec"], s2["rec"]
    if scene_of(r1) != scene_of(r2): return None
    o1, o2 = s1["ck"]["obs"], s2["ck"]["obs"]
    if (o1.get("gripper") or {}).get("closed") != (o2.get("gripper") or {}).get("closed"): return None
    q1, q2 = s1["ck"].get("oracle") or {}, s2["ck"].get("oracle") or {}
    if q1.get("success") != q2.get("success"): return None
    if not o1.get("eef") or not o2.get("eef"): return None
    d = max(abs(x - y) for x, y in zip(o1["eef"], o2["eef"]))
    if o1.get("base") and o2.get("base"): d = max(d, max(abs(x - y) for x, y in zip(o1["base"], o2["base"])))
    p1, p2 = q1.get("obj_pos") or {}, q2.get("obj_pos") or {}
    if set(p1) != set(p2): return None
    for nm in p1: d = max(d, max(abs(x - y) for x, y in zip(p1[nm], p2[nm])))
    return d


_orig_load, _orig_assign = BP.load, BP.assign_splits


def load_rc(a):
    recs = _orig_load(a); sc = set(); RCSTATS["duplicate_ids_dropped"] = getattr(a, "duplicate_ids_dropped", 0)
    assert len({r["id"] for r in recs}) == len(recs), "rc_build_pairs: id dedupe failed"
    for r in recs:
        sc.add(scene_of(r)); RCSTATS["dep_sha256_in_records"][json.dumps(r.get("dep_sha256"), sort_keys=True)[:400]] += 1
        trunc_ck = set()
        for b in r.get("branches", []):
            if b.get("skipped"): continue
            RCSTATS["branches_by_arm"][b["arm"]] += 1
            if b.get("window_truncated"): RCSTATS["truncated_branches_by_arm"][b["arm"]] += 1; trunc_ck.add(b["ck"])
        if trunc_ck and not KEEP_TRUNC:
            RCSTATS["checkpoints_dropped_truncated"] += len(trunc_ck)
            r["branches"] = [b for b in r["branches"] if b.get("ck") not in trunc_ck]
            r["checkpoints"] = [c for c in r["checkpoints"] if c["step"] not in trunc_ck]
    RCSTATS["scenes"] = len(sc); RCSTATS["trunks"] = len(recs)
    return recs


def assign_rc(recs, hold, inf_ids, a):
    """train / val by scene: one representative record per scene (id = scene key) goes to the original function, the result is given to all trunks of the scene."""
    reps = {}; inf_sc = set()
    for r in recs:
        k = scene_of(r); reps.setdefault(k, dict(r, id=k))
        if r["id"] in inf_ids: inf_sc.add(k)
    sp = _orig_assign(list(reps.values()), hold, inf_sc, a)
    return {r["id"]: sp[scene_of(r)] for r in recs}


BP.sdist = sdist_rc; BP.load = load_rc; BP.assign_splits = assign_rc


def main():
    BP.main()
    out = sys.argv[sys.argv.index("--out") + 1]
    st = {k: (dict(v) if isinstance(v, collections.Counter) else v) for k, v in RCSTATS.items()}
    st["truncated_frac_by_arm"] = {k: round(RCSTATS["truncated_branches_by_arm"][k] / n, 4) for k, n in RCSTATS["branches_by_arm"].items() if n}
    with open(os.path.join(out, "rc_stats.json"), "w") as f: json.dump(st, f, indent=1, ensure_ascii=False)
    print("RC_STATS", json.dumps({k: st[k] for k in ("scenes", "trunks", "checkpoints_dropped_truncated", "truncated_frac_by_arm")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
