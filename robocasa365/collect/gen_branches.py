"""Checkpoint choice, adaptive number of repeats and early stop of the branch collection. Pure functions: no simulator, no model.
gen_branches_rc.py and closed_loop_rc.py pass all parameters explicitly; the defaults below are those of the LIBERO-PRO collection.
Rules (SUP_ADAPTIVE=1, the default):
  checkpoints   grid + "stall" candidates of the trunk, none at step 0 and none fewer than min_left steps before the limit; at most maxck are kept, stalls first,
                then grid points at least min_gap steps away from the chosen ones;
  repeats       first round: every intervention min(K1, K) times. If the success rates of the interventions are not all the same, each one is topped up to its K
                (K_MAIN for continue, retry and the first candidate of each kind, K_OTHER for the others). The noise seed of a branch depends only on
                (trunk, checkpoint, intervention, candidate, repeat), not on whether it was a top-up;
  early stop    if every branch of the first round failed at the first ABANDON_N checkpoints, the other checkpoints of the trunk are skipped.
A label always means: did the task succeed when this intervention was executed once from this state. Only the number of repeats depends on the first round.
SUP_ADAPTIVE=0: checkpoints evenly spread over all candidates and a fixed number of repeats."""
import os

ADAPTIVE = os.environ.get("SUP_ADAPTIVE", "1") == "1"   # adaptive scheme (default); 0 = fixed number of repeats
CK = int(os.environ.get("SUP_CK", "60")); MAXCK = int(os.environ.get("SUP_MAXCK", "3" if ADAPTIVE else "4"))
MIN_LEFT = int(os.environ.get("SUP_MIN_LEFT", "80")); MIN_GAP = int(os.environ.get("SUP_MIN_GAP", "30"))
K1 = int(os.environ.get("SUP_K1", "2")); ABANDON_N = int(os.environ.get("SUP_ABANDON_N", "2"))
K_MAIN = int(os.environ.get("SUP_K", "4")); K_OTHER = int(os.environ.get("SUP_K_OTHER", "2"))


def k_of(arm, ci):
    """Repeats of an intervention: K_MAIN for cont / retry and the first candidate of each kind, else K_OTHER."""
    return K_MAIN if arm in ("cont", "retry") or ci == 0 else K_OTHER


# ================================================================ checkpoints and repeats (pure functions)
def ck_trigger(step, stalled, cap, grid=None, min_left=None, adaptive=None):
    """Is step `step` of the trunk (before its action is executed) a checkpoint candidate? Returns "grid" / "stall" / None.
    adaptive: never at step 0 and never with cap - step < min_left; "grid" at multiples of grid, otherwise "stall" if stalled.
    adaptive=False: grid from step 0 plus stalls, no min_left."""
    grid = CK if grid is None else grid; min_left = MIN_LEFT if min_left is None else min_left; adaptive = ADAPTIVE if adaptive is None else adaptive
    if adaptive and (step <= 0 or cap - step < min_left): return None
    if step % grid == 0: return "grid"
    return "stall" if stalled else None


def _spread(m, n):
    """n indices spread evenly over m items in order (first and last included; n=1 takes the first)."""
    if n <= 0 or m <= 0: return []
    if n >= m: return list(range(m))
    if n == 1: return [0]
    return sorted(set(int(round(i * (m - 1) / (n - 1))) for i in range(n)))


def select_checkpoints(cands, maxck=None, adaptive=None, min_gap=None):
    """Choose at most maxck of the candidates cands (ascending steps; each has at least step / trigger, maybe stalled); returns indices in ascending order.
    adaptive: stall candidates first (trigger=stall, or a grid step that is also stalled=True), evenly spread if there are too many;
              free places are filled evenly from the other (grid) candidates that are at least min_gap steps away from the chosen ones.
    adaptive=False: evenly spread over all candidates."""
    maxck = MAXCK if maxck is None else maxck; adaptive = ADAPTIVE if adaptive is None else adaptive; min_gap = MIN_GAP if min_gap is None else min_gap
    if not adaptive:
        if len(cands) <= maxck: return list(range(len(cands)))
        return sorted(set(int(round(i * (len(cands) - 1) / (maxck - 1))) for i in range(maxck))) if maxck > 1 else [0]
    stall = [i for i, c in enumerate(cands) if c.get("trigger") == "stall" or c.get("stalled")]
    pick = [stall[j] for j in _spread(len(stall), maxck)]
    if len(pick) < maxck:
        rest = [i for i in range(len(cands)) if i not in stall and all(abs(cands[i]["step"] - cands[q]["step"]) >= min_gap for q in pick)]
        pick += [rest[j] for j in _spread(len(rest), maxck - len(pick))]
    return sorted(pick)


def split_rounds(runs, k1=None, adaptive=None, kof=None):
    """Expand the interventions of a checkpoint, runs=[(arm, cand, ci, cand_source, obj)], into (first round, top-up round); elements are (run, j).
    adaptive: first round j=0..min(k1, K)-1, top-up round j=min(k1, K)..K-1, with K = kof(arm, ci).
    adaptive=False: everything is in the first round (K repeats), the top-up round is empty."""
    k1 = K1 if k1 is None else k1; adaptive = ADAPTIVE if adaptive is None else adaptive; kof = kof or k_of
    first = []; top = []
    for r in runs:
        k = kof(r[0], r[2]); n1 = min(k1, k) if adaptive else k
        first += [(r, j) for j in range(n1)]; top += [(r, j) for j in range(n1, k)]
    return first, top


def k1_summary(results):
    """First-round results=[(arm, ci, success within the limit)] -> {"rates": {"cont": 0.5, "rephrase#0": 1.0, ...}, "n": branches, "uniform", "all_fail", "all_success"}.
    uniform = all interventions have the same success rate (all 0, all 1, or e.g. all 1/2); without results uniform=True and all_fail=False."""
    by = {}
    for arm, ci, ok in results: by.setdefault(arm if arm in ("cont", "retry") else "%s#%d" % (arm, ci), []).append(bool(ok))
    rates = {k: sum(v) / len(v) for k, v in by.items()}; vals = set(rates.values()); n = sum(len(v) for v in by.values())
    return {"rates": {k: round(v, 3) for k, v in rates.items()}, "n": n, "uniform": len(vals) <= 1,
            "all_fail": bool(by) and vals == {0.0}, "all_success": bool(by) and vals == {1.0}}


def need_topup(summary):
    """Top up only if the first-round success rates are not all the same."""
    return not summary["uniform"]


def should_abandon(all_fail_flags, n=None):
    """Flags "every branch of the first round failed" of the processed checkpoints (in step order) -> skip the others? True if the first n all failed (n=0: never)."""
    n = ABANDON_N if n is None else n
    return n > 0 and len(all_fail_flags) >= n and all(all_fail_flags[:n])


def process_checkpoints(cks, prepare, execute, adaptive=None, k1=None, abandon_n=None, kof=None):
    """Process the chosen checkpoints cks of one trunk in step order. Everything that touches the simulator is in the two callbacks, so fake callbacks can test this function.
      prepare(sv) -> (checkpoint record cko, runs, skipped): proposes candidates, saves images; only called for checkpoints that are really processed;
      execute(sv, run, j) -> branch record (at least success_in_cap): repeat j of run=(arm, cand, ci, cand_source, obj) from the snapshot in sv.
    adaptive: runs the first round of split_rounds, then k1_summary / need_topup decide about the top-up (its branches are appended, j goes on);
      cko gets k1 and topped_up; should_abandon is asked before every checkpoint.
    adaptive=False: every intervention runs K times, cko gets no extra fields.
    Returns (ck_out, branches, info), info = {n_topped_up, abandoned_after_ck, abandoned_ck_steps, n_skipped}."""
    adaptive = ADAPTIVE if adaptive is None else adaptive
    ck_out = []; branches = []; flags = []; info = {"n_topped_up": 0 if adaptive else None, "abandoned_after_ck": None, "abandoned_ck_steps": [], "n_skipped": 0}
    for i, sv in enumerate(cks):
        if adaptive and should_abandon(flags, abandon_n):
            info["abandoned_after_ck"] = cks[i - 1]["step"]; info["abandoned_ck_steps"] = [x["step"] for x in cks[i:]]; break
        cko, runs, skipped = prepare(sv); ck_out.append(cko)
        for x in skipped: branches.append(dict(x, ck=sv["step"])); info["n_skipped"] += 1
        first, top = split_rounds(runs, k1, adaptive, kof); r1 = []
        for run, j in first:
            b = execute(sv, run, j); branches.append(b); r1.append((run[0], run[2], b["success_in_cap"]))
        if adaptive:
            summ = k1_summary(r1); cko["k1"] = summ; cko["topped_up"] = bool(top) and need_topup(summ); flags.append(summ["all_fail"])
            if cko["topped_up"]:
                info["n_topped_up"] += 1
                for run, j in top: branches.append(execute(sv, run, j))
    return ck_out, branches, info


def plan_arms(meta, arms, has_pos):
    """Interventions to run at a checkpoint. Returns (runs, skipped):
      runs    = [(arm, cand, ci, cand_source, obj)];
      skipped = records {"arm", "cand", "ci", "cand_source", "obj", "skipped": reason} of pregrasp candidates whose object is unknown (obj is None in meta)
                or has no position (has_pos(obj) is false); they are not run and do not count as a pregrasp result."""
    runs = []; skipped = []
    for arm in arms:
        if arm in ("cont", "retry"): runs.append((arm, None, 0, "fixed", None)); continue
        for m in meta:
            if m["arm"] != arm: continue
            if arm == "pregrasp":
                obj = m.get("obj"); why = None
                if obj is None: why = "pregrasp_object_unresolved"
                elif not has_pos(obj): why = "pregrasp_object_no_position"
                if why:
                    skipped.append({"arm": arm, "cand": m["text"], "ci": m["ci"], "cand_source": m["cand_source"], "obj": obj, "skipped": why}); continue
            runs.append((arm, m["text"], m["ci"], m["cand_source"], m.get("obj")))
    return runs, skipped
