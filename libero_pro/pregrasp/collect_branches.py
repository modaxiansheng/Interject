"""Collect the training data of the supervisor: replay evaluation episodes as trunks, branch several interventions at checkpoints from the same
simulator state, and record the outcome of every branch together with the observation the supervisor will see.
Environment and snapshots: branch/br_env.py. Scene readings and motions: sup/sim_ops.py. Candidate texts: sup/sup_common.py. Camera-only pregrasp:
vexec.py / vloc.py. The records are marked tag=sup_gen; they are training data, not benchmark results.

Two commands:
  1) Job table (reads only the results of the plain policy; no GPU, no simulator):
       python collect_branches.py make-jobs --official "$INTERJECT_RUNS/full_official/out_*.jsonl" --out "$INTERJECT_DATA/jobs_gen.csv" \
              [--fail-per-task 3] [--succ-per-task 1] [--suites libero_goal_lan,...] [--max-per-cell N] \
              [--suite-quota 'libero_10=2:1,libero_goal_lan=3:1:20'] [--exclude-done 'other_run/out_*.jsonl'] [--order cap|legacy] [--nshard 24]
     For each (cell, task) it takes some failed and some successful baseline episodes, chosen deterministically by a hash of the id. A cell is one suite
     with one perturbation, e.g. libero_goal_lan; there are 16.
     --suite-quota   quota per suite, "key=failures:successes[:limit per cell]". The key is a full suite name (libero_10_lan) or a base suite
                     (libero_10 or 10); the longest match wins.
     --max-per-cell  largest number of trunks per cell (default 0 = no limit; if exceeded, the tasks take turns).
     --exclude-done  ids that are already finished (no error) in these outputs are left out.
     --order cap     (default) suites with a small step limit first; within the same limit the cells take turns, shuffled by a hash of the id and shifted
                     by --nshard (= the number of shards used later, default SUP_NSHARD or 24), so that each shard rows[k::n] visits all cells (see select_jobs).
                     --order legacy sorts by suite and task.
     make_jobs.py builds a table of new trunks that leaves out the held-out tasks.
  2) Branches (GPU; plan about 10 GB of GPU memory per process):
       SUP_GPU=<physical gpu number> SUP_SHARD=k/n python collect_branches.py run <jobs.csv> <out.jsonl> \
              [--cand-source llm|rule|bddl_oracle] [--cand-port 47811] [--vpg-port 47851] [--goal-status]
     Trunks that are already finished (no error) in out.jsonl are skipped, so the same command resumes a stopped run.
     Weight check at the start: the sha256 of PI05_CHECKPOINT_PATH/model.safetensors is compared with the official record (--official-sha-file, default
     model.safetensors.sha256 in the same folder); the hash is cached. If they differ the program refuses to run (NONOFFICIAL_WEIGHTS) unless
     --allow-nonofficial or SUP_ALLOW_NONOFFICIAL=1 is given; weights.repo then names the file that was really used.
     GPU check: after the first environment and after the first policy call, nvidia-smi pmon must show this process (and its children) only on SUP_GPU;
     otherwise it exits with WRONG_GPU.

Source of the candidates (--cand-source; recorded for every candidate and every branch as cand_source):
  llm (default)  proposals from the server infer_sup.py at 127.0.0.1:--cand-port (Qwen3.5-4B base model without adapter; mode=propose, 3 samples merged).
                 Its input is only the given, possibly perturbed, task instruction, the list of object names and the description of the current state.
                 If the server is not available or proposes too few, rule templates fill the gaps (cand_source=rule).
  rule           only rule templates (instruction text and object names).
  bddl_oracle    upper-bound ablation, off by default: candidates made from the BDDL goal predicates. On the lan and task cells this gives away the true
                 task specification, so it cannot be a main result.
--goal-status: ablation, off by default: the proposal prompt also says which BDDL goal conditions hold (source recorded as llm_goalstatus).

Each trunk (one episode id):
  trunk - replay of the episode with the settings of evaluate_policy.py: policy seed crc32(id) set once at the start, step limit = max_steps (cap).
          The record says whether the success agrees with the baseline record. The random streams of the in-process and the subprocess environment
          are not exactly the same, so step-by-step agreement is not guaranteed.
          Checkpoints (SUP_ADAPTIVE=1, default; pure functions ck_trigger / select_checkpoints):
            candidates = a grid checkpoint every SUP_CK steps (the first at step SUP_CK, none at step 0) and "stall" checkpoints (end effector moved
            less than 1.5 cm net in the last 30 steps); none with fewer than SUP_MIN_LEFT (default 80) steps left before cap; only before the trunk succeeds;
            at most SUP_MAXCK (default 3) per trunk: stall checkpoints first (evenly spread in order if there are too many), the rest filled with grid
            checkpoints that are at least SUP_MIN_GAP=30 steps from the chosen ones, evenly spread.
          SUP_ADAPTIVE=0: grid from step 0 plus stalls, at most SUP_MAXCK (default 4) evenly spread over all candidates, no SUP_MIN_LEFT.
  Number of repeats (SUP_ADAPTIVE=1; pure functions split_rounds / k1_summary / should_abandon):
    First round: every intervention at a checkpoint runs min(SUP_K1=2, K of the intervention) times (j = 0..K1-1).
    If the success rates (within cap) of the interventions are not all the same, each intervention is topped up to its K (j = K1..K-1): cont, retry and the
    first candidate (ci=0) of each kind to SUP_K=4; the other candidates stay at SUP_K_OTHER=2. Topped-up branches have the same fields; the noise
    seed depends only on (id, checkpoint, intervention, ci, j). Each checkpoint records topped_up and k1{rates, uniform, all_fail, all_success}.
    Early stop: checkpoints are processed in step order; if in the first SUP_ABANDON_N (default 2) checkpoints every branch of the first round failed, the
    other checkpoints of the trunk are skipped (abandoned_after_ck = step of the last processed one, abandoned_ck_steps = the skipped steps).
    A label always means: did the task succeed when this intervention was executed once from this state. Only the number of repeats depends on the first round.
  SUP_ADAPTIVE=0: each intervention runs K times (SUP_K for cont, retry and ci=0, else SUP_K_OTHER), each time with another noise seed.
  All branches stop at cap + EXTRA (150) steps. Success within cap (success_in_cap, the main label, follows the benchmark protocol) and success within
  cap + EXTRA (success) are both recorded.
    cont       the policy continues and keeps the actions it has not executed yet;
    retry      open the gripper, lift, go back to the start position, then restart the policy with the original instruction;
    rephrase   clear the action queue; the policy gets a rewritten full instruction until the end (SUP_NR candidates);
    subgoal    clear the action queue; the policy follows a subgoal instruction for SUP_SUBH steps, then the original one again (SUP_NS candidates);
    vpregrasp  camera-only pregrasp, one candidate per checkpoint (ci=0): render RGB and depth of agentview, ask the localiser server (vserve.py) which
               object to grasp or approach next (a phrase from instruction and image only) and for its box, get the 3D point from depth (vloc.localise),
               open the gripper, lift, move to SUP_PREDZ metres above the point, clear the action queue and give control back to the policy with the
               original instruction. Candidate text: {"action": "pregrasp", "object": "<phrase>"}. The decision is made once per checkpoint and shared by the repeats.
               Without phrase, box or plausible point, or on a server error, the action degrades to "do nothing": exactly cont repeat j (same action queue,
               no steps charged, same noise stream); the branch then records vpg.executed=false and the reason in vpg.why.
               The checkpoint records vpg (the whole decision) and vpg_truth_log (logging only: distance to the true object, see vtruth.py).
    pregrasp   the same motion with the object position from the simulator (privileged; not run by default). SUP_NP objects, by display name; objects with
               the same name are told apart by left / right etc., and the branch also records obj, the BDDL name. If the object cannot be resolved or has
               no position, a "skipped" branch is recorded instead and counted in n_skipped_branches. pregrasp_fill = share filled by rules.
  Default SUP_ARMS: cont,retry,rephrase,subgoal,vpregrasp.
  Success is always that of the original task (the "terminated" flag of env.step), as in the evaluation.
  Observation for the supervisor: obs (progress, end effector, gripper, object positions relative to the gripper and lift, display names) and the paths of the
  main and wrist camera images (PNG; SUP_IMG=0 saves none).
  Privileged state (from the simulator): listed in sup_common.PRIVILEGED_STATE and in the field privileged_state of each record.
  The BDDL goal (goal, oracle.goal_sat of a checkpoint) is stored for the label goal_frac and for ablations; it is not in the default candidates or prompts.
  SUP_DET_CHECK=1 (test): runs cont j=0 twice at every checkpoint and records in det_check whether success, steps and the hash of the final state agree.
Output: one JSON line per trunk; images in img/ next to the output file.
"""
import argparse, csv, glob, hashlib, json, os, sys, time, zlib

VDIR = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(VDIR); HERE = os.path.join(P, "sup")
sys.path.insert(0, VDIR); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(P, "branch"))
import sup_common as SC  # noqa: E402
RUNS = os.environ.get("INTERJECT_RUNS") or os.path.join(os.environ.get("INTERJECT_ROOT") or os.path.dirname(P), "runs")

LIMIT = {"libero_goal": 300, "libero_spatial": 220, "libero_10": 520, "libero_object": 280}
EXTRA = 150
ADAPTIVE = os.environ.get("SUP_ADAPTIVE", "1") == "1"   # adaptive checkpoints and repeats (default); 0 = fixed scheme
CK = int(os.environ.get("SUP_CK", "60")); MAXCK = int(os.environ.get("SUP_MAXCK", "3" if ADAPTIVE else "4"))
MIN_LEFT = int(os.environ.get("SUP_MIN_LEFT", "80")); MIN_GAP = int(os.environ.get("SUP_MIN_GAP", "30"))
K1 = int(os.environ.get("SUP_K1", "2")); ABANDON_N = int(os.environ.get("SUP_ABANDON_N", "2"))
K_MAIN = int(os.environ.get("SUP_K", "4")); K_OTHER = int(os.environ.get("SUP_K_OTHER", "2"))
ARMS = tuple(os.environ.get("SUP_ARMS", "cont,retry,rephrase,subgoal,vpregrasp").split(","))
NR = int(os.environ.get("SUP_NR", "2")); NS = int(os.environ.get("SUP_NS", "2")); NP = int(os.environ.get("SUP_NP", "2" if "pregrasp" in ARMS else "0"))
SUBH = int(os.environ.get("SUP_SUBH", "80")); PREDZ = float(os.environ.get("SUP_PREDZ", "0.08")); SAVE_IMG = os.environ.get("SUP_IMG", "1") == "1"
CODE_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
VPG_SHA = {f: hashlib.sha256(open(os.path.join(VDIR, f), "rb").read()).hexdigest() for f in ("vloc.py", "vexec.py", "vtruth.py", "vserve.py")}
DET_CHECK = os.environ.get("SUP_DET_CHECK", "0") == "1"


def k_of(arm, ci):
    """Repeats of an intervention: K_MAIN for cont / retry and the first candidate of each kind, K_OTHER for the other candidates."""
    return K_MAIN if arm in ("cont", "retry") or ci == 0 else K_OTHER


# ================================================================ choice of checkpoints and number of repeats (pure functions, no simulator)
def ck_trigger(step, stalled, cap, grid=None, min_left=None, adaptive=None):
    """Is step number `step` of the trunk (before its action is executed) a checkpoint candidate? Returns "grid" / "stall" / None.
    adaptive: none at step 0; none if cap - step < min_left; a multiple of grid gives "grid", otherwise a stall gives "stall".
    adaptive=False: grid from step 0 plus stalls, no min_left."""
    grid = CK if grid is None else grid; min_left = MIN_LEFT if min_left is None else min_left; adaptive = ADAPTIVE if adaptive is None else adaptive
    if adaptive and (step <= 0 or cap - step < min_left): return None
    if step % grid == 0: return "grid"
    return "stall" if stalled else None


def _spread(m, n):
    """n indices spread evenly over m items (first and last included; n=1 gives the first)."""
    if n <= 0 or m <= 0: return []
    if n >= m: return list(range(m))
    if n == 1: return [0]
    return sorted(set(int(round(i * (m - 1) / (n - 1))) for i in range(n)))


def select_checkpoints(cands, maxck=None, adaptive=None, min_gap=None):
    """Choose at most maxck of the checkpoint candidates cands (in step order; each has step / trigger and may have stalled). Returns indices in rising order.
    adaptive: stall candidates first (trigger=stall, or a grid step that is also stalled), spread evenly if there are too many; places that are left are
              filled evenly from the other (grid) candidates that are at least min_gap steps from the chosen ones.
    adaptive=False: spread evenly over all candidates."""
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
    """Expand the interventions of a checkpoint, runs=[(arm, cand, ci, cand_source, obj)], into two lists (first round, top-up round) of (run, j).
    adaptive: first round j=0..min(k1, K)-1, top-up round j=min(k1, K)..K-1, with K = kof(arm, ci).
    adaptive=False: all K repeats in the first round, nothing in the top-up round."""
    k1 = K1 if k1 is None else k1; adaptive = ADAPTIVE if adaptive is None else adaptive; kof = kof or k_of
    first = []; top = []
    for r in runs:
        k = kof(r[0], r[2]); n1 = min(k1, k) if adaptive else k
        first += [(r, j) for j in range(n1)]; top += [(r, j) for j in range(n1, k)]
    return first, top


def k1_summary(results):
    """First-round results [(arm, ci, success within cap)] to {"rates": {"cont": 0.5, "rephrase#0": 1.0, ...}, "n": branches, "uniform", "all_fail", "all_success"}.
    uniform = all interventions have the same success rate (all 0, all 1, or for example all 1/2); without results uniform=True and all_fail=False."""
    by = {}
    for arm, ci, ok in results: by.setdefault(arm if arm in ("cont", "retry") else "%s#%d" % (arm, ci), []).append(bool(ok))
    rates = {k: sum(v) / len(v) for k, v in by.items()}; vals = set(rates.values()); n = sum(len(v) for v in by.values())
    return {"rates": {k: round(v, 3) for k, v in rates.items()}, "n": n, "uniform": len(vals) <= 1,
            "all_fail": bool(by) and vals == {0.0}, "all_success": bool(by) and vals == {1.0}}


def need_topup(summary):
    """Top up only if the success rates of the first round are not all the same."""
    return not summary["uniform"]


def should_abandon(all_fail_flags, n=None):
    """all_fail_flags: for each processed checkpoint, in step order, whether every first-round branch failed. True = skip the other checkpoints: the first n all failed (n=0 turns this off)."""
    n = ABANDON_N if n is None else n
    return n > 0 and len(all_fail_flags) >= n and all(all_fail_flags[:n])


def process_checkpoints(cks, prepare, execute, adaptive=None, k1=None, abandon_n=None, kof=None):
    """Process the chosen checkpoints cks of one trunk in step order. Everything that needs the simulator is in the two callbacks.
      prepare(sv) -> (checkpoint record cko, runs, skipped): makes candidates, saves images; only called for checkpoints that are really processed;
      execute(sv, run, j) -> branch record (at least success_in_cap): runs repeat j of run=(arm, cand, ci, cand_source, obj) from the snapshot of sv.
    adaptive: first round, then k1_summary / need_topup decide on the top-up round (its branches are appended too, j goes on counting); cko gets k1 and
      topped_up; should_abandon is asked before each checkpoint.
    adaptive=False: every intervention runs K times; cko gets no extra fields.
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
      skipped = records {"arm", "cand", "ci", "cand_source", "obj", "skipped": reason} of pregrasp candidates whose object cannot be resolved (obj is None)
                or has no position (has_pos(obj) is false). They are not run and do not count as pregrasp results."""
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


# ================================================================ job table
def parse_suite_quota(spec):
    """'libero_10=2:1,libero_goal_lan=3:1:20' to {key: (failures, successes, limit per cell or None)}."""
    q = {}
    for part in filter(None, (x.strip() for x in (spec or "").split(","))):
        try:
            key, v = part.split("="); xs = [int(x) for x in v.split(":")]
            if len(xs) not in (2, 3) or min(xs) < 0: raise ValueError
        except ValueError: raise SystemExit("BAD --suite-quota item %r (format: key=failures:successes[:limit per cell])" % part)
        q[key.strip()] = (xs[0], xs[1], xs[2] if len(xs) == 3 else None)
    return q


def quota_for(suite, quota, fail, succ, max_cell):
    """(failures, successes, limit per cell) of a suite such as libero_10_lan: the longest matching key of --suite-quota (full suite name, a prefix such as
    libero_10, or a base suite such as 10 / goal), otherwise the global defaults."""
    best = None
    for key, v in quota.items():
        if suite == key or suite.startswith(key + "_") or suite.split("_")[1] == key:
            if best is None or len(key) > len(best[0]): best = (key, v)
    if best is None: return fail, succ, max_cell
    f, s_, m = best[1]; return f, s_, (max_cell if m is None else m)


def select_jobs(rows, fail=3, succ=1, max_per_cell=0, quota=None, order="cap", exclude=(), nshard=24):
    """Choose and order trunks from the baseline episode records rows (pure function). Returns (jobs, statistics).
    Per (cell, task): `fail` failures and `succ` successes in the order of a hash of the id (--suite-quota can override per suite), alternating f0, s0, f1, s1, ...
    max_per_cell (0 = no limit): keep the first N, the tasks taking turns. Ids in exclude are removed first.
    order=cap: rising step limit (max_steps; libero_10 last). Within the same limit the cells take turns: row p of the table goes to cell number
               (p % nshard + p // nshard) % cells of that limit, or to the next cell that still has trunks. A shard takes rows[k::nshard], so row m of shard k
               goes to cell (k + m) % cells: every shard visits all cells in turn, short tasks before long ones. nshard should equal the number of shards
               used later; another number also works, but the shards cover the cells less evenly.
    order=legacy: sorted by (suite, task)."""
    quota = quota or {}; exclude = set(exclude)
    h = lambda r: zlib.crc32(("sel|" + r["id"]).encode())
    by = {}; n_excl = 0
    for r in rows:
        if r["id"] in exclude: n_excl += 1; continue
        by.setdefault((r["suite"], r["task"]), []).append(r)
    cell = {}
    for key in sorted(by):
        f, s_, _ = quota_for(key[0], quota, fail, succ, max_per_cell)
        rs = sorted(by[key], key=h); fs = [r for r in rs if not r["success"]][:f]; ss = [r for r in rs if r["success"]][:s_]
        seq = []
        for i in range(max(len(fs), len(ss))): seq += fs[i:i + 1] + ss[i:i + 1]
        for i, r in enumerate(seq): cell.setdefault(key[0], []).append((i, h(r), r))
    out = []; n_cut = 0
    for su in sorted(cell):
        xs = sorted(cell[su], key=lambda x: x[:2]); m = quota_for(su, quota, fail, succ, max_per_cell)[2]
        if m and len(xs) > m: n_cut += len(xs) - m; xs = xs[:m]
        out.append((su, [r for _, _, r in xs]))
    if order == "legacy": jobs = sorted((r for _, rs in out for r in rs), key=lambda r: (r["suite"], r["task"], h(r)))
    else:
        tiers = {}
        for su, rs in out:
            if rs: tiers.setdefault(max(int(r["max_steps"]) for r in rs), []).append(list(rs))   # max_steps is the same within a cell
        jobs = []; n = max(1, int(nshard))
        for cap_ in sorted(tiers):
            qs = tiers[cap_]; C = len(qs)
            while any(qs):
                pos = len(jobs); c = (pos % n + pos // n) % C
                while not qs[c]: c = (c + 1) % C
                jobs.append(qs[c].pop(0))
    per_cell = {}
    for r in jobs: c = per_cell.setdefault(r["suite"], [0, 0]); c[0 if not r["success"] else 1] += 1
    return jobs, {"groups": len(by), "excluded_ids": n_excl, "cut_by_max_per_cell": n_cut, "per_cell_fail_succ": per_cell}


def done_ids(globs):
    """Ids of the finished trunks (no error) in outputs of this program."""
    ids = set()
    for g in globs:
        for f in sorted(glob.glob(g)):
            for l in open(f):
                try: r = json.loads(l)
                except ValueError: continue
                if "error" not in r and "id" in r: ids.add(r["id"])
    return ids


def make_jobs(a):
    rows = []
    for f in sorted(glob.glob(a.official)):
        for l in open(f):
            try: r = json.loads(l)
            except ValueError: continue
            if r.get("program_error") or r.get("success") is None: continue
            rows.append(r)
    suites = set(a.suites.split(",")) if a.suites else None
    if suites: rows = [r for r in rows if r["suite"] in suites]
    excl = done_ids(a.exclude_done) if a.exclude_done else set()
    out, info = select_jobs(rows, a.fail_per_task, a.succ_per_task, a.max_per_cell, parse_suite_quota(a.suite_quota), a.order, excl, a.nshard)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp%d" % os.getpid()
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "suite", "task", "init_state", "env_seed", "max_steps", "official_success", "official_steps"])
        for r in out: w.writerow([r["id"], r["suite"], r["task"], r["init_state"], r["env_seed"], r["max_steps"], int(bool(r["success"])), r["steps"]])
    os.replace(tmp, a.out)
    nf = sum(not r["success"] for r in out)
    print("official episodes read %d, groups %d, jobs %d (official failures %d, successes %d) -> %s" % (len(rows), info["groups"], len(out), nf, len(out) - nf, a.out))
    caps = {}
    for r in out: caps[int(r["max_steps"])] = caps.get(int(r["max_steps"]), 0) + 1
    print("order=%s nshard=%d jobs_by_cap=%s excluded_done_ids=%d (of %d given) cut_by_max_per_cell=%d suite_quota=%s" % (
        a.order, a.nshard, json.dumps(dict(sorted(caps.items()))), info["excluded_ids"], len(excl), info["cut_by_max_per_cell"], a.suite_quota or "-"))
    print("per_cell [fail, succ]:", json.dumps(dict(sorted(info["per_cell_fail_succ"].items()))))


# ================================================================ branches
def run(a):
    gpu = int(os.environ["SUP_GPU"])
    k, n = map(int, os.environ.get("SUP_SHARD", "0/1").split("/"))
    rows = list(csv.DictReader(open(a.jobs, encoding="utf-8")))[k::n]; out = a.out; done = set()
    if os.path.exists(out):
        for l in open(out):
            try: r = json.loads(l)
            except ValueError: continue
            if "error" not in r: done.add(r["id"])
    rows = [r for r in rows if r["id"] not in done]
    print("shard %d/%d: %d to run, %d done; cand_source=%s port=%s goal_status=%s" % (k, n, len(rows), len(done), a.cand_source, a.cand_port, a.goal_status), flush=True)
    print("scheme:", json.dumps({"adaptive": ADAPTIVE, "ck": CK, "maxck": MAXCK, "min_left": MIN_LEFT, "min_gap": MIN_GAP, "k1": K1, "abandon_n": ABANDON_N,
                                 "k_main": K_MAIN, "k_other": K_OTHER, "np": NP}), flush=True)
    if not rows: print("WORKER_END", flush=True); return
    # check the weights before anything is loaded (the sha256 is cached, see sup_common.verify_weights)
    weights = SC.verify_weights(os.environ["PI05_CHECKPOINT_PATH"], a.official_sha_file, a.allow_nonofficial, a.weights_label_ref)
    import numpy as np
    import br_env as BE
    BE.setup(gpu)
    import sim_ops as SO
    import vloc as VL, vexec as VX, vtruth as VT
    import torch
    torch.cuda.set_device(gpu)
    from rpent.robots.components.pi05_vla_server import PI05_EMBODIMENTS, build_model_cfg
    from rlinf.models.embodiment.openpi import get_model
    wdir = os.environ["PI05_CHECKPOINT_PATH"]; weights["dir"] = wdir
    model = get_model(build_model_cfg(model_path=wdir, emb_cfg=PI05_EMBODIMENTS["libero"]), torch_dtype=None).cuda().eval()
    print("model ready on cuda:%d" % torch.cuda.current_device(), flush=True)
    if a.cand_source == "llm":
        try: print("cand server ping:", SC.ask_server(a.cand_port, {"mode": "ping"}, timeout=10), flush=True)
        except (OSError, ValueError) as e: print("CAND_SERVER_UNAVAILABLE (candidates fall back to rule templates; each is recorded with cand_source=rule):", repr(e)[:200], flush=True)
    if "vpregrasp" in ARMS:   # do not run without the localiser (otherwise every vpregrasp would be degraded)
        try: print("vpg server ping:", SC.ask_server(a.vpg_port, {"mode": "ping"}, timeout=20), flush=True)
        except (OSError, ValueError) as e: raise SystemExit("VPG_SERVER_UNAVAILABLE port %s: %r (start it first: CUDA_VISIBLE_DEVICES=<gpu> python libero_pro/pregrasp/vserve.py <port>)" % (a.vpg_port, e))
    imgroot = os.path.join(os.path.dirname(os.path.abspath(out)), "img")
    chk = {"env": False, "infer": False}

    def infer(obs, instr, stream, n_call):
        o = {"main_images": np.asarray(obs["main_images"]).astype(np.uint8), "wrist_images": np.asarray(obs["wrist_images"]).astype(np.uint8),
             "extra_view_images": None, "states": np.asarray(obs["states"], dtype=np.float32), "task_descriptions": [instr]}
        if stream is not None:   # branch: seed every call by (stream, call number); trunk: keep the seed set at the start of the episode (as evaluate_policy.py)
            s = (zlib.crc32(stream.encode()) + 7919 * n_call) % (2 ** 31 - 1); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
        with torch.no_grad():
            actions, _ = model.predict_action_batch(o, mode="eval")
        if not chk["infer"]: SC.gpu_guard(gpu, "post-inference"); chk["infer"] = True
        return list(actions.detach().cpu().numpy().astype(np.float32)[0])

    for row in rows:
        uid, suite, task, seed, cap = row["id"], row["suite"], int(row["task"]), int(row["env_seed"]), int(row["max_steps"])
        lim = cap + EXTRA; t1 = time.time(); pseed = zlib.crc32(uid.encode())
        rec = {"id": uid, "suite": suite, "perturbation": suite.split("_")[2], "task": task, "init_state": int(row["init_state"]), "env_seed": seed,
               "cap": cap, "limit": lim, "official_success": bool(int(row["official_success"])), "official_steps": int(row["official_steps"]),
               "policy_seed": pseed, "gpu": gpu, "weights": weights, "code_sha256": CODE_SHA, "prompt_version": SC.PROMPT_VERSION, "tag": "sup_gen",
               "cfg": {"adaptive": ADAPTIVE, "ck": CK, "maxck": MAXCK, "min_left": MIN_LEFT if ADAPTIVE else None, "min_gap": MIN_GAP if ADAPTIVE else None,
                       "k1": K1 if ADAPTIVE else None, "abandon_n": ABANDON_N if ADAPTIVE else None, "k_main": K_MAIN, "k_other": K_OTHER, "arms": list(ARMS), "nr": NR, "ns": NS, "np": NP, "subh": SUBH,
                       "predz": PREDZ, "extra": EXTRA, "cand_source": a.cand_source, "cand_port": a.cand_port, "goal_status": a.goal_status},
               "privileged_state": SC.PRIVILEGED_STATE, "gen_variant": "vpg_lp_1224", "vpg_code_sha256": VPG_SHA,
               "vpg_cfg": {"port": a.vpg_port, "estimator": VL.ESTIMATOR, "cam": VX.CAM, "size": VX.SIZE, "predz": PREDZ, "safe_dz": VX.SAFE_DZ, "xy_tol_log": VX.XY_TOL,
                           "ws_xy": VL.WS_XY, "z_range": VL.Z_RANGE, "reach_xy": [VL.MIN_REACH_XY, VL.MAX_REACH_XY], "z_window": [VL.Z_BELOW, VL.Z_ABOVE],
                           "inputs": "instruction text + agentview RGB/depth + camera intrinsics/extrinsics + eef position + robot base position; no object state"},
               "goal_info_use": "BDDL goal / oracle.goal_sat stored for labels (goal_frac) and ablations only; not used in default candidates or prompts",
               "time": time.strftime("%F %T")}
        env = None
        try:
            torch.manual_seed(pseed); torch.cuda.manual_seed_all(pseed); np.random.seed(pseed % (2 ** 32))
            env = BE.make_inproc(task, seed, suite); obs, _ = env.reset()
            if not chk["env"]: SC.gpu_guard(gpu, "env built"); chk["env"] = True
            sc = SO.Scene(env, BE, cap, lim)
            instr = str(obs["task_descriptions"][0]); rec["instruction"] = instr
            rec["goal"] = sc.goal; rec["scene_names"] = sc.dmap; rec["movable"] = sc.movable

            def save_img(o, step):
                if not SAVE_IMG: return None
                from PIL import Image
                d = os.path.join(imgroot, uid.replace("|", "_")); os.makedirs(d, exist_ok=True); paths = {}
                for key in ("main_images", "wrist_images"):
                    p = os.path.join(d, "ck%03d_%s.png" % (step, key.split("_")[0])); Image.fromarray(np.asarray(o[key])[0].astype(np.uint8)).save(p); paths[key.split("_")[0]] = p
                return paths

            # ---------------- trunk (replay with the evaluation settings, up to cap)
            plan = []; steps = 0; ok_t = False; n_calls = 0; n_switch = 0; gcmd = -1.0; hist = [sc.eef()]; cands_ck = []; last_ck = -10 ** 9
            while steps < cap and not ok_t:
                stall = SO.Scene.stalled(hist, steps, last_ck); trig = ck_trigger(steps, stall, cap)
                if trig:
                    cands_ck.append({"step": steps, "trigger": trig, "stalled": bool(stall), "snap": BE.snapshot(env), "plan": [x.copy() for x in plan],
                                     "obs": sc.observe(steps, hist, n_calls, n_switch, gcmd), "oracle": sc.oracle(), "imgs": None,
                                     "raw_obs_img": {k2: np.asarray(obs[k2]).copy() for k2 in ("main_images", "wrist_images")}})
                    last_ck = steps
                if not plan: plan = infer(obs, instr, None, n_calls); n_calls += 1
                act = np.asarray(plan.pop(0), dtype=np.float32)
                if (act[6] > 0) != (gcmd > 0): n_switch += 1
                gcmd = float(act[6]); obs, ok_t = sc.step(act); steps += 1; hist.append(sc.eef())
            rec.update(trunk_success_in_cap=ok_t, trunk_steps=steps, trunk_matches_official=(ok_t == rec["official_success"]))
            rec["n_ck_candidates"] = len(cands_ck)
            cands_ck = [cands_ck[i] for i in select_checkpoints(cands_ck)]   # candidates that were not chosen are freed here, with their snapshots

            # ---------------- branches
            def vla(o, steps, plan, instr_use, stream, until=None):
                plan = list(plan); nc = 0; ok = False; end = min(lim, until) if until else lim
                while steps < end and not ok:
                    if not plan: plan = infer(o, instr_use, stream, nc); nc += 1
                    o, ok = sc.step(plan.pop(0)); steps += 1
                return o, steps, ok

            cnt = {"fb": 0, "pg_n": 0, "pg_rule": 0}

            def prepare(sv):
                """Make the candidates and save the images of a checkpoint. Returns (checkpoint record, interventions to run, skipped records)."""
                sv["imgs"] = save_img(sv["raw_obs_img"], sv["step"])
                need_oracle = a.cand_source == "bddl_oracle" or a.goal_status
                c, meta, info = SC.make_candidates(a.cand_source, instr, sv["obs"], NR, NS, NP, port=a.cand_port, goal_status=a.goal_status,
                                                   oracle=sv["oracle"] if need_oracle else None, seed=zlib.crc32(("cand|%s|%d" % (uid, sv["step"])).encode()))
                cnt["fb"] += info.get("n_fallback", 0); cnt["pg_n"] += info.get("n_pregrasp", 0); cnt["pg_rule"] += info.get("n_pregrasp_rule", 0)
                cko = {"step": sv["step"], "trigger": sv["trigger"], "stalled": sv["stalled"], "obs": sv["obs"], "oracle": sv["oracle"], "cands": c, "cand_meta": meta,
                       "cand_info": info, "imgs": sv["imgs"]}
                if "vpregrasp" in ARMS:
                    # ---- decision of the camera-only pregrasp (instruction, camera and end effector only; the inputs are listed at the top of vexec.py)
                    BE.restore(env, sv["snap"])
                    v = VX.decide(sc, BE.mj(env), instr, os.path.join(imgroot, uid.replace("|", "_"), "ck%03d_vpg.png" % sv["step"]), a.vpg_port)
                    sv["vpg"] = v; text = SC.action_text({"action": "pregrasp", "object": v["phrase"]})
                    c["vpregrasp"] = [text]; meta.append({"arm": "vpregrasp", "ci": 0, "text": text, "cand_source": "qwen_vision"}); cko["vpg"] = v
                    cnt["vpg_n"] = cnt.get("vpg_n", 0) + 1; cnt["vpg_ok"] = cnt.get("vpg_ok", 0) + (v["target"] is not None)
                    # ---- logging only (the action is already fixed): distance from the predicted point to the true object
                    cko["vpg_truth_log"] = VT.truth_log(v, sv["obs"], sc.goal)
                arms, skipped = plan_arms(meta, ARMS, lambda nm: sc.opos(nm) is not None)
                return cko, arms, skipped

            def execute(sv, run_, j):
                """Execute repeat j of an intervention from the snapshot of checkpoint sv and return the branch record. The noise seed depends only on (id, checkpoint, intervention, ci, j)."""
                arm, cand, ai, csrc, obj = run_
                o = BE.restore(env, sv["snap"]); steps = sv["step"]; stream = "%s/%d/%s/%d/%d" % (uid, sv["step"], arm, ai, j)
                b = {"ck": sv["step"], "arm": arm, "cand": cand, "ci": ai, "j": j, "cand_source": csrc}; tb = time.time()
                if obj is not None: b["obj"] = obj
                if arm == "cont":
                    o, steps, ok = vla(o, steps, sv["plan"], instr, stream)
                elif arm == "rephrase":
                    o, steps, ok = vla(o, steps, [], cand, stream)
                elif arm == "subgoal":
                    o, steps, ok = vla(o, steps, [], cand, stream, until=steps + SUBH); b["switch_back_step"] = steps
                    if not ok and steps < lim: o, steps, ok = vla(o, steps, [], instr, stream + "/back")
                elif arm == "vpregrasp":
                    v = sv["vpg"]
                    if v["target"] is None:   # degraded: do nothing = the same as cont (keep the action queue, charge no steps, use the noise stream of cont repeat j)
                        b["interv_end_step"] = steps; b["vpg"] = {"executed": False, "why": v["why"], "steps_charged": 0, "noise_stream": "cont"}
                        o, steps, ok = vla(o, steps, sv["plan"], instr, "%s/%d/cont/0/%d" % (uid, sv["step"], j))
                    else:
                        s0 = steps; o, steps, ok, xi = VX.execute(sc, o, steps, v["target"], PREDZ); b["interv_end_step"] = steps
                        b["vpg"] = dict(xi, executed=True, why=None, steps_charged=steps - s0, success_during_motion=bool(ok))
                        if not ok and steps < lim: o, steps, ok = vla(o, steps, [], instr, stream)
                        b["vpg"]["vla_steps_after"] = steps - b["interv_end_step"]; b["vpg"]["eef_final"] = [round(float(x), 4) for x in sc.eef()]
                else:
                    o, steps, ok, miss = (sc.retry(o, steps) if arm == "retry" else sc.pregrasp(o, steps, obj, PREDZ)); b["interv_end_step"] = steps
                    if miss is not None: b["pregrasp_miss_m"] = miss
                    if not ok and steps < lim: o, steps, ok = vla(o, steps, [], instr, stream)
                gs = sc.goal_sat()
                b.update(success=bool(ok), steps=steps, success_in_cap=bool(ok and steps <= cap),
                         goal_frac=1.0 if ok else (round(sum(gs) / len(gs), 3) if gs else None), wall_s=round(time.time() - tb, 1))
                if DET_CHECK: b["end_sig"] = hashlib.sha256(BE.mj_state(env).tobytes()).hexdigest()[:16]
                return b

            def execute_det(sv, run_, j):
                """SUP_DET_CHECK=1: run cont j=0 a second time from the same snapshot and compare (the second run is not stored as data)."""
                b = execute(sv, run_, j)
                if DET_CHECK and run_[0] == "cont" and j == 0:
                    b2 = execute(sv, run_, j)
                    b["det_check"] = {"same": all(b[x] == b2[x] for x in ("success", "steps", "end_sig")), "steps": [b["steps"], b2["steps"]], "end_sig": [b["end_sig"], b2["end_sig"]]}
                return b

            rec["n_ck_selected"] = len(cands_ck)
            ck_out, branches, pinfo = process_checkpoints(cands_ck, prepare, execute_det if DET_CHECK else execute)
            n_fb, pg_n, pg_rule, n_skip = cnt["fb"], cnt["pg_n"], cnt["pg_rule"], pinfo["n_skipped"]
            rec.update(n_topped_up=pinfo["n_topped_up"], abandoned_after_ck=pinfo["abandoned_after_ck"], abandoned_ck_steps=pinfo["abandoned_ck_steps"])
            rec.update(n_ck=len(ck_out), checkpoints=ck_out, branches=branches, cand_fallback_count=n_fb, n_skipped_branches=n_skip,
                       pregrasp_fill={"n_pregrasp": pg_n, "n_rule": pg_rule, "rule_frac": round(pg_rule / pg_n, 4) if pg_n else None},
                       vpg_fill={"n_ck": cnt.get("vpg_n", 0), "n_target_ok": cnt.get("vpg_ok", 0)})
        except Exception as error:  # noqa: BLE001  (SystemExit is not caught: WRONG_GPU ends the program)
            import traceback
            rec.update(error=repr(error)[:300], tb=traceback.format_exc()[-1500:])
        finally:
            try: env.env.close()
            except Exception: pass  # noqa: BLE001
        rec["wall_s"] = round(time.time() - t1, 1); rec["gpu_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        with open(out, "a") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        summ = {x: rec.get(x) for x in ("id", "trunk_success_in_cap", "official_success", "trunk_steps", "n_ck", "n_ck_selected", "n_topped_up", "abandoned_after_ck",
                                        "cand_fallback_count", "pregrasp_fill", "vpg_fill", "n_skipped_branches", "wall_s", "error")}
        summ["branches"] = sum(1 for b in rec.get("branches", []) if not b.get("skipped"))   # branches that were executed (without skipped records)
        print(json.dumps(summ, ensure_ascii=False), "branches", len(rec.get("branches", [])), flush=True)
    print("WORKER_END", flush=True)


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make-jobs"); m.add_argument("--official", required=True); m.add_argument("--out", required=True)
    m.add_argument("--fail-per-task", type=int, default=3); m.add_argument("--succ-per-task", type=int, default=1); m.add_argument("--suites", default="")
    m.add_argument("--max-per-cell", type=int, default=0, help="largest number of trunks in each of the 16 cells (0 = no limit)")
    m.add_argument("--suite-quota", default="", help="quota per suite: key=failures:successes[:limit per cell], separated by commas, e.g. libero_10=2:1")
    m.add_argument("--exclude-done", nargs="*", default=[], help="leave out ids that are finished in these outputs of the run command (globs)")
    m.add_argument("--nshard", type=int, default=int(os.environ.get("SUP_NSHARD", "24")), help="number of shards used later (--order cap uses it so that every shard visits all cells; default SUP_NSHARD or 24)")
    m.add_argument("--order", choices=["cap", "legacy"], default="cap", help="cap (default): small step limits first, cells take turns within a limit; legacy: sorted by suite and task")
    r = sp.add_parser("run"); r.add_argument("jobs"); r.add_argument("out")
    r.add_argument("--cand-source", choices=SC.CAND_SOURCES, default=os.environ.get("SUP_CAND_SOURCE", "llm"),
                   help="source of the candidates: llm (default; base model through a server on this machine) / rule / bddl_oracle (upper-bound ablation)")
    r.add_argument("--cand-port", type=int, default=int(os.environ.get("SUP_CAND_PORT", "47811")))
    r.add_argument("--vpg-port", type=int, default=int(os.environ.get("SUP_VPG_PORT", "47851")), help="port of the localiser server for vpregrasp (vserve.py)")
    r.add_argument("--goal-status", action="store_true", help="ablation: the proposal prompt also says which BDDL goal conditions hold (off by default)")
    r.add_argument("--allow-nonofficial", action="store_true", default=os.environ.get("SUP_ALLOW_NONOFFICIAL", "0") == "1",
                   help="run even if the sha256 of the weights differs from the official record (weights.repo then names the real file); refused by default")
    r.add_argument("--official-sha-file", default=os.environ.get("SUP_OFFICIAL_SHA_FILE", os.path.join(os.environ.get("PI05_CHECKPOINT_PATH", ""), "model.safetensors.sha256")))
    r.add_argument("--weights-label-ref", default=os.path.join(RUNS, "full_official", "out_*.jsonl"),
                   help="baseline results from which the weights.repo label is taken when the sha256 matches")
    a = ap.parse_args()
    make_jobs(a) if a.cmd == "make-jobs" else run(a)


if __name__ == "__main__":
    main()
