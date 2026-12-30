"""Closed-loop evaluation on LIBERO-PRO: a frozen vision-language-action policy (pi0.5) runs full episodes; at checkpoints a supervisor
server (vcl_serve.py) is asked whether to interrupt, and its decision is executed.  One JSON line per episode is appended to --out.

Sub-commands
  run      evaluate one shard of a job table.  --policy supervisor = with interruptions, --policy none = the plain policy in the same process and
           the same simulator set-up (the paired control).
  compare  pair two sets of result files by episode id: success rates, paired difference, exact McNemar test.

Job table (csv): id, suite, task, init_state, env_seed, max_steps.  Each episode starts with torch seed policy_seed = crc32(id).
The step cap is max_steps; steps used by intervention motions count too.  Success = the "terminated" flag returned by env.step.
The simulator runs inside this process (branch/br_env.py, as in data generation), because retry / pregrasp motions need direct access.  Its random
number stream is not the same as that of the subprocess environment of evaluate_policy.py, so use --policy none as the control, not that script.

When the supervisor is asked (--timing adaptive, the rule used for data generation; pure functions grid_candidates / grid_plan and class QueryTimer)
  Candidate steps: never step 0; never with fewer than --min-left (80) steps left; a grid step (multiple of --ck) or a "stall" (net end-effector
  displacement below 1.5 cm over the last 30 steps and at least 30 steps since the last candidate step; a grid candidate resets this clock even
  if no query is sent).  At most --max-queries (3) queries per episode:
    - a stall is always asked about while queries are left;
    - a grid step is asked about only if it is in the plan: max-queries steps spread evenly over all grid candidates of this cap
      (cap 520 -> steps 60 / 240 / 420, cap 300 -> 60 / 120 / 180, cap 220 -> 60 / 120);
    - the last query is kept for a stall, unless the grid step is the last grid candidate.
  Difference from data generation: there the checkpoints are picked after the trunk has finished, here the choice is made online, so with more
  stalls than queries the earliest stalls are used.  A planned grid step that is jumped over by an intervention motion is dropped.
  No query is sent inside a subgoal window (--subh steps).  --timing legacy: a query every --ck steps from step 0, no minimum of steps left.

Decisions: continue, retry, rephrase(text), subgoal(text), pregrasp(object phrase)
  After retry / pregrasp and at the end of a subgoal window the policy gets the original instruction again; after rephrase it keeps the new one.
  rephrase / subgoal candidates come from the proposer (the base model on the same server); missing ones are filled with text templates.
  pregrasp uses the camera only: a local server (loc_entry.py) names and boxes one object, the depth image gives the target point.  It is in the
  menu only if a feasible target exists, and it is executed only if the supervisor returns exactly that candidate; otherwise continue.
  At most --max-interventions (1) interventions; after that no further query is sent (counted in n_queries_skipped_budget).

Server failures
  The same request is repeated: unreachable -> ping every --sup-retry-wait seconds for at most --sup-wait-s seconds; error reply -> --sup-retries more
  tries.  If it succeeds the episode is valid (sup_retries counts the repeats).  If not, the episode gets program_error="supervisor_unavailable"
  and success=None; it is never counted as "continue".  Such episodes are run again on resume and left out by compare.  The process exits if a
  server stays unreachable, comes back with other settings, or fails in --sup-max-consec episodes in a row.

Resume
  Every record carries the identity of its run (code, policy weights, adapter, tau, prompt and image settings, job table).  A valid record with the
  same identity is skipped; a valid record with another identity stops the run (RESUME_IDENTITY_MISMATCH).

--gpu is the physical GPU index; after the first environment and after the first inference nvidia-smi is used to check that this process runs on that
GPU only (WRONG_GPU otherwise).  The sha256 of PI05_CHECKPOINT_PATH/model.safetensors is compared with --official-sha-file at start.

Usage (normally through scripts/libero_pro/06_closed_loop.sh, which also starts the servers)
  python cl_vpg.py run --jobs jobs.csv --out OUT/out_0.jsonl --gpu 0 --shard 0/12 --policy none
  python cl_vpg.py run --jobs jobs.csv --out OUT/out_0.jsonl --gpu 0 --shard 0/12 --sup-port 47861 --vpg-port 47881 --max-interventions 1
  python cl_vpg.py run ... --dry-run          only parse the arguments and list the episodes (no simulator, no model, no GPU)
  python cl_vpg.py compare --base 'PLAIN/out_*.jsonl' --ours 'SUP/out_*.jsonl' --holdout-from $INTERJECT_DATA/pairs_v1 --exclude-ids GEN/out_*.jsonl
    Reported groups: held-out tasks, training tasks without the trunk episodes used for data generation, all.  Give --exclude-ids every
    data-generation output (or job table) that went into training.
"""
import argparse, collections, csv, glob, hashlib, json, math, os, re, socket, sys, time, zlib

VH = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(VH); HERE = os.path.join(P, "sup")      # P = libero_pro/
ROOT = os.environ.get("INTERJECT_ROOT") or os.path.dirname(P)
DATA = os.environ.get("INTERJECT_DATA") or os.path.join(ROOT, "data"); RUNS = os.environ.get("INTERJECT_RUNS") or os.path.join(ROOT, "runs")
for _d in (os.path.join(P, "pregrasp"), os.path.join(P, "branch"), HERE, VH): sys.path.insert(0, _d)
import sup_common as SC  # noqa: E402
import vcl_common as VC  # noqa: E402

CODE_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
HOSTNAME = socket.gethostname()
UNAVAILABLE = "supervisor_unavailable"                                     # program_error of an episode whose supervisor / proposer / localiser stayed unavailable
LEGACY_FAIL_SOURCES = ("server_error_continue", "server_unreachable_continue")   # records that contain one of these are not valid
ID_KEYS = ("cond", "code_sha256", "weights_sha256", "adapter_sha256", "jobs_sha256", "identity_sha256", "env_code_sha256", "sup_code_sha256") + tuple("sup_" + k for k in VC.SHOW)   # identity fields checked on resume and in compare


class SupervisorUnavailable(Exception):
    """A server is still unavailable after the retries.  kind = unreachable (no connection / timeout) | server_error (error reply) | adapter_changed (the server came back with other settings)."""
    def __init__(self, kind, what, errors):
        super().__init__("%s %s: %s" % (kind, what, (errors or [""])[-1])); self.kind, self.what, self.errors = kind, what, list(errors)


def file_sha(path):
    """sha256 of a small file (job table, adapter); None if the file does not exist."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
        return h.hexdigest()
    except OSError: return None


def adapter_sha256(ad):
    """Identity of an adapter: sha256 of lora.pt (LoRA) or model_state.pt (full weights) in the folder; empty / "base" -> "base"; no file -> "missing:<path>".
    A relative path is taken from INTERJECT_ROOT."""
    if not ad or ad == "base": return "base"
    p = ad if os.path.isabs(ad) else os.path.join(ROOT, ad)
    for f in ([p] if os.path.isfile(p) else [os.path.join(p, "lora.pt"), os.path.join(p, "model_state.pt")]):
        v = file_sha(f)
        if v: return v
    return "missing:%s" % ad


def norm_cond(c):
    """cond without the adapter path (it differs between machines; adapter_sha256 identifies the adapter): supervisor:score:<path>:cands=llm -> supervisor:score:*:cands=llm."""
    m = re.match(r"^(supervisor:[^:]+:).*(:cands=.*)$", c or "")
    return m.group(1) + "*" + m.group(2) if m else c


def rec_problem(r):
    """Is this record a valid result (used by resume and compare)?  None = valid, otherwise the reason."""
    pe = r.get("program_error")
    if pe: return "program_error:" + (UNAVAILABLE if str(pe).startswith(UNAVAILABLE) else "other")
    if r.get("success") is None: return "success_none"
    for iv in r.get("interventions") or []:
        if iv.get("source") in LEGACY_FAIL_SOURCES: return "legacy_supervisor_fallback"     # server failure recorded as continue
        ci = iv.get("cand_info") or {}
        if ci.get("requested") == "llm" and ci.get("llm_error"): return "legacy_cand_service_fallback"   # proposer failure replaced by templates
    return None


def rec_identity(r):
    return {"cond": norm_cond(r.get("cond")), "code_sha256": r.get("code_sha256"), "weights_sha256": (r.get("weights") or {}).get("sha256"),
            "adapter_sha256": r.get("adapter_sha256"), "jobs_sha256": r.get("jobs_sha256"), **(r.get("id_flat") or {})}


def identity_mismatch(r, expect):
    """expect = {key: list of allowed values} (only these keys are checked).  Returns the keys that differ; a missing field counts as different."""
    if not expect: return []
    idt = rec_identity(r); return [k for k, v in expect.items() if v is not None and idt.get(k) not in (v if isinstance(v, (list, tuple, set)) else [v])]


def load_expect(x):
    """--expect-*: a JSON file or a JSON string (output of run --print-expect); empty -> None."""
    if not x: return None
    d = json.load(open(x)) if os.path.exists(x) else json.loads(x)
    return {k: v for k, v in d.items() if k in ID_KEYS}


def site_of(path):
    """Where a result file was made: files in a folder named cluster/ were copied from another machine, all others are local."""
    return "cluster" if "/cluster/" in os.path.abspath(path) else "local"


# ================================================================ jobs
def load_jobs(a):
    k, n = map(int, a.shard.split("/"))
    if not (0 <= k < n): raise SystemExit("BAD --shard %s" % a.shard)
    rows = list(csv.DictReader(open(a.jobs, encoding="utf-8")))
    need = {"id", "suite", "task", "init_state", "env_seed", "max_steps"}
    if rows and not need <= set(rows[0]): raise SystemExit("job table lacks columns: %s" % sorted(need - set(rows[0])))
    if a.suites: rows = [r for r in rows if r["suite"] in set(a.suites.split(","))]
    if getattr(a, "first_rows", 0): rows = rows[:a.first_rows]   # only the first N rows (cut before sharding)
    rows = rows[k::n]; done = set()
    # Done = a valid record (rec_problem is None) whose identity equals a.expect, in this shard's --out or in a --skip-ids-from file (for example results made
    # on another machine).  Such files only decide which episodes are left to run; nothing is copied from them.  Missing files are ignored.
    # All other records are counted by source and reason in a.skip_stats.  Without a.expect only validity is checked.
    srcs = [a.out] + sorted({f for g in (getattr(a, "skip_ids_from", None) or []) for f in glob.glob(g)} - {a.out})
    a.skip_ids_files = srcs[1:]; n_skip = 0; expect = getattr(a, "expect", None)
    stats = collections.defaultdict(collections.Counter)
    ids = {r["id"] for r in rows}
    for f in srcs:
        if not os.path.exists(f): continue
        st = stats["own_out" if f == a.out else site_of(f)]
        for l in open(f):
            try: r = json.loads(l)
            except ValueError: continue
            if r.get("id") not in ids: continue
            why = rec_problem(r)
            if why is None:
                mm = identity_mismatch(r, expect)
                if mm: why = "mismatch:" + ",".join(mm)
            st[why or "ok"] += 1
            if why is None:
                if f != a.out and r["id"] not in done: n_skip += 1
                done.add(r["id"])
    a.n_skipped_by_other_files = n_skip; a.skip_stats = {k: dict(v) for k, v in stats.items()}
    todo = [r for r in rows if r["id"] not in done]
    if a.limit: todo = todo[:a.limit]
    return rows, todo, done


def check_args(a):
    if a.policy == "supervisor" and not a.sup_port: raise SystemExit("--policy supervisor needs --sup-port (port of vcl_serve.py)")
    if a.cand_port is None: a.cand_port = a.sup_port
    VC.check_args(a)
    if a.cand_source == "bddl_oracle": print("NOTE: --cand-source bddl_oracle is an upper-bound ablation (candidates from the task goal file), not a main result", flush=True)


def official_sha(a):
    """First column of the sha256 record file of the released policy weights (the weights themselves are not read); None if unreadable."""
    try: return open(a.official_sha_file).read().split()[0].strip().lower()
    except (OSError, IndexError): return None


def own_expect(a, weights_sha=None, adapter_sha=None):
    """Identity of this process: resume accepts only records that match it (--print-expect prints it, for --expect-base / --expect-ours)."""
    acc = [CODE_SHA]   # other code = other results
    e = {"cond": [norm_cond(cond_name(a, {"adapter": "*"}))], "code_sha256": acc, "jobs_sha256": [a.jobs_sha256]}
    if weights_sha: e["weights_sha256"] = [weights_sha]
    if getattr(a, "id_flat", None): e.update({k: [v] for k, v in a.id_flat.items()})
    if a.policy != "none" and adapter_sha: e["adapter_sha256"] = [adapter_sha]
    return e


def cond_name(a, sup_info=None):
    if a.policy == "none": return "inproc_no_takeover"
    ad = (sup_info or {}).get("adapter") or "base"
    return "supervisor:%s:%s:cands=%s%s" % (a.sup_mode, ad, "clean_" + a.cand_source + "+vpregrasp", "")


def dry_run(a):
    rows, todo, done = load_jobs(a)
    by = collections.Counter(r["suite"] for r in todo); caps = collections.Counter(int(r["max_steps"]) for r in todo)
    print(json.dumps({"dry_run": True, "jobs": a.jobs, "out": a.out, "gpu": a.gpu, "shard": a.shard, "policy": a.policy, "cond": cond_name(a),
                      "sup_port": a.sup_port, "sup_mode": a.sup_mode, "cand_source": a.cand_source, "cand_port": a.cand_port, "goal_status": a.goal_status,
                      "ck": a.ck, "timing": a.timing, "min_left": a.min_left, "max_queries": a.max_queries, "first_rows": a.first_rows, "skip_ids_files": len(getattr(a, "skip_ids_files", [])), "skipped_by_other_files": getattr(a, "n_skipped_by_other_files", 0),
                      "result_records_by_source": getattr(a, "skip_stats", {}), "expect": getattr(a, "expect", None), "hostname": HOSTNAME,
                      "sup_retry": {"wait_s": a.sup_wait_s, "retry_wait_s": a.sup_retry_wait, "server_error_retries": a.sup_retries, "max_consec": a.sup_max_consec}, "subh": a.subh, "predz": a.predz, "shard_rows": len(rows), "done": len(done), "to_run": len(todo),
                      "to_run_by_suite": dict(sorted(by.items())), "max_steps_hist": dict(sorted(caps.items())),
                      "first_ids": [r["id"] for r in todo[:3]]}, ensure_ascii=False, indent=1))
    # show the query steps of an episode without stalls
    cap = int(todo[0]["max_steps"]) if todo else 300
    for c in sorted({int(r["max_steps"]) for r in todo} or {cap}):
        t = QueryTimer(c, a.ck, a.min_left, a.max_queries, a.timing)
        print("query timing cap=%d: %s | no-stall queries at %s" % (c, json.dumps(t.describe()), [x[0] for x in simulate_queries(c, (), a.ck, a.min_left, a.max_queries, a.timing)[0]]))
    w = {"repo": "(dry-run: weights not checked; add --check-weights)"}
    if a.check_weights:   # reads the file on the CPU only
        w = SC.verify_weights(os.environ.get("PI05_CHECKPOINT_PATH", ""), a.official_sha_file,
                              a.allow_nonofficial, a.weights_label_ref)
        print("weights:", json.dumps(w, ensure_ascii=False))
    if todo:   # record keys must cover the baseline record keys
        miss = check_keys(make_rec(a, todo[0], cond_name(a), w, None), a.keys_ref)
        print("record keys vs official (%s): %s" % (a.keys_ref or "OFFICIAL_KEYS", "ALIGNED" if not miss else "MISSING %s" % miss))
    if a.ping and a.sup_port:
        try: print("sup server ping:", SC.ask_server(a.sup_port, {"mode": "ping"}, timeout=10))
        except (OSError, ValueError) as e: print("sup server unreachable:", repr(e)[:200])
    print("DRY_RUN_OK", flush=True)



# keys of a baseline record (evaluate_policy.py); a closed-loop record contains all of them plus the supervisor fields
OFFICIAL_KEYS = ("code_sha256", "cond", "env_seed", "gpu", "gpu_mem_gib", "id", "init_state", "instruction", "max_steps", "perturbation",
                 "policy_seed", "program_error", "steps", "success", "suite", "tag", "task", "task_files", "time", "wall_s", "weights")


def make_rec(a, r, cond, weights, sup_info):
    """Record skeleton of one episode: all baseline keys are present from the start (None until the episode ends), so a failed episode has them too."""
    uid = r["id"]
    rec = {"id": uid, "tag": a.tag, "suite": r["suite"], "perturbation": r["suite"].split("_")[2], "task": int(r["task"]), "init_state": int(r["init_state"]),
           "env_seed": int(r["env_seed"]), "max_steps": int(r["max_steps"]), "cond": cond, "policy_seed": zlib.crc32(uid.encode()), "gpu": a.gpu,
           "weights": weights, "code_sha256": CODE_SHA, "task_files": os.environ.get("LIBERO_CONFIG_PATH", ""), "time": time.strftime("%F %T"),
           "instruction": None, "success": None, "steps": None, "program_error": None, "wall_s": None, "gpu_mem_gib": None,
           "env_impl": "inproc(branch/br_env.py make_inproc)", "prompt_version": SC.PROMPT_VERSION,
           "hostname": HOSTNAME, "jobs_sha256": getattr(a, "jobs_sha256", None), "adapter_sha256": getattr(a, "adapter_sha256", None) if a.policy != "none" else None,
           "sup_retries": 0,
           "supervisor": None if a.policy == "none" else {"port": a.sup_port, "mode": a.sup_mode, "server": sup_info, "cand_source": a.cand_source,
                                                          "cand_port": a.cand_port, "goal_status": a.goal_status, "menu": not a.no_menu,
                                                          "ck": a.ck, "timing": a.timing, "min_left": a.min_left if a.timing == "adaptive" else None, "subh": a.subh, "predz": a.predz, "nr": a.nr, "ns": a.ns, "np": a.np,
                                                          "pregrasp_menu": a.pregrasp_menu if a.sup_mode == "score" else "cands",
                                                          "max_queries": a.max_queries, "max_interventions": a.max_interventions},
           "privileged_state": None, "camera_only_inputs": VC.CAMERA_ONLY if a.policy != "none" else None, "variant": "vpg_cl", "identity": getattr(a, "identity", None), "id_flat": getattr(a, "id_flat", None)}
    return rec


def check_keys(rec, ref_file=""):
    """Baseline keys missing from rec (empty = none); if ref_file exists, its first record is checked too."""
    ref = set(OFFICIAL_KEYS)
    if ref_file and os.path.exists(ref_file):
        with open(ref_file) as f: ref |= set(json.loads(f.readline()))
    return sorted(ref - set(rec))

# ================================================================ query timing (pure functions and a small state machine, no simulator)
def _spread(m, n):
    """n indices spread evenly over range(m) (same as _spread in the data generator)."""
    if n <= 0 or m <= 0: return []
    if n >= m: return list(range(m))
    if n == 1: return [0]
    return sorted(set(int(round(i * (m - 1) / (n - 1))) for i in range(n)))


def grid_candidates(cap, ck, min_left):
    """Grid candidate steps for this cap: not step 0, not with fewer than min_left steps left."""
    return [s for s in range(ck, cap, ck) if cap - s >= min_left]


def grid_plan(cap, ck, min_left, max_queries):
    """Planned grid steps: max_queries of the grid candidates, spread evenly (0 = all).  Without stalls this is what the data generator selects."""
    g = grid_candidates(cap, ck, min_left)
    return g if not max_queries else [g[i] for i in _spread(len(g), max_queries)]


class QueryTimer:
    """Query timing of one episode.  Call check(step, stalled_fn, in_sub) once per step before acting; returns {"trigger": "grid"|"stall", "stalled": bool} or None.
    stalled_fn(last_cand) -> is the arm stalled (last_cand = the previous candidate step).
    adaptive: see the file header.  legacy: a grid query every ck steps from step 0, plus stalls; max_queries=0 = no limit; no min_left."""

    def __init__(self, cap, ck=60, min_left=80, max_queries=3, timing="adaptive"):
        self.cap, self.ck, self.min_left, self.max_queries, self.timing = int(cap), int(ck), int(min_left), int(max_queries), timing
        self.nq = 0; self.last_cand = -10 ** 9; self.next_grid = 0   # next_grid is used by legacy only
        self.grid = grid_candidates(self.cap, self.ck, self.min_left) if timing == "adaptive" else list(range(0, self.cap, self.ck))
        self.plan = grid_plan(self.cap, self.ck, self.min_left, self.max_queries) if timing == "adaptive" else self.grid
        self.n_cand = 0; self.n_stall_missed = 0   # number of candidate steps; stalls not asked about because no query was left

    def check(self, step, stalled_fn, in_sub=False):
        if self.timing != "adaptive": return self._legacy(step, stalled_fn, in_sub)
        if in_sub or step <= 0 or self.cap - step < self.min_left: return None
        is_grid = step % self.ck == 0; st = bool(stalled_fn(self.last_cand))
        if not (is_grid or st): return None
        self.last_cand = step; self.n_cand += 1               # every candidate step resets the stall clock, as in data generation
        if self.max_queries and self.nq >= self.max_queries:
            self.n_stall_missed += int(st); return None
        last_slot = bool(self.max_queries) and self.nq == self.max_queries - 1
        if st: ask = True                                      # stalls first
        elif is_grid and step >= self.grid[-1]: ask = True     # last grid candidate: ask if a query is left
        else: ask = step in self.plan and not last_slot        # planned grid step; the last query is kept for a stall
        if not ask: return None
        self.nq += 1
        return {"trigger": "grid" if is_grid else "stall", "stalled": st}

    def _legacy(self, step, stalled_fn, in_sub):
        trig = None
        if not in_sub and (not self.max_queries or self.nq < self.max_queries):
            if step >= self.next_grid: trig = "grid"
            elif stalled_fn(self.last_cand): trig = "stall"
        if step >= self.next_grid: self.next_grid = (step // self.ck + 1) * self.ck
        if not trig: return None
        self.last_cand = step; self.nq += 1; self.n_cand += 1
        return {"trigger": trig, "stalled": trig == "stall"}

    def describe(self):
        return {"timing": self.timing, "ck": self.ck, "min_left": self.min_left if self.timing == "adaptive" else None, "max_queries": self.max_queries,
                "grid_candidates": self.grid, "grid_plan": self.plan}


def simulate_queries(cap, stall_steps=(), ck=60, min_left=80, max_queries=3, timing="adaptive", sub_windows=(), end=None):
    """Run the query timing without a simulator (dry run).  stall_steps = steps at which the end effector has not moved; as in sim_ops.Scene.stalled a stall
    also needs at least 30 steps since the previous candidate.  Returns ([(step, trigger, stalled)], timer)."""
    t = QueryTimer(cap, ck, min_left, max_queries, timing); out = []; ss = set(stall_steps)
    for step in range(0, cap if end is None else min(cap, end)):
        q = t.check(step, lambda last, step=step: step >= 30 and step in ss and step - last >= 30, any(a <= step < b for a, b in sub_windows))
        if q: out.append((step, q["trigger"], q["stalled"]))
    return out, t


# ================================================================ closed loop
def decide_execution(kind, n_iv, max_interventions=0, resolved=None, has_position=None):
    """What is executed after the supervisor chose kind (pure function).  Returns (action, note or None); continue = nothing is executed and nothing is counted.
      - --max-interventions reached                                 -> continue
      - pregrasp that is not the listed camera candidate (resolved) -> continue
      - pregrasp without a target position (has_position)           -> continue"""
    if kind != "continue" and max_interventions and n_iv >= max_interventions: return "continue", "max_interventions reached"
    if kind == "pregrasp" and not resolved: return "continue", "pregrasp object not resolved"
    if kind == "pregrasp" and not has_position: return "continue", "pregrasp object has no position"
    return kind, None


def _ping(port, a, want_sha=None):
    """Ping reply, or None if the server cannot be reached.  With want_sha the adapter of the server must match, otherwise SupervisorUnavailable(adapter_changed)."""
    try: info = SC.ask_server(port, {"mode": "ping"}, timeout=max(30.0, a.timeout))
    except (OSError, ValueError): return None
    if want_sha is not None and adapter_sha256(info.get("adapter")) != want_sha:
        raise SupervisorUnavailable("adapter_changed", "port %s" % port, ["adapter %r sha256 != %s" % (info.get("adapter"), want_sha[:16])])
    return info


def call_with_retry(fn, port, a, what, want_sha=None, sleep=time.sleep):
    """fn() -> (result, error text or None, kind unreachable|server_error).  On an error the same request is repeated (same seed, same input, so the episode does not change):
      - unreachable: ping every a.sup_retry_wait seconds until the server is back (the launcher restarts dead servers) or a.sup_wait_s seconds have passed;
      - server_error: the server is alive but returned an error; try again after a.sup_retry_wait seconds, at most a.sup_retries times.
    Returns (result, list of earlier errors), or raises SupervisorUnavailable."""
    errs = []; t0 = time.time(); n_err = 0
    while True:
        res, err, kind = fn()
        if not err: return res, errs
        errs.append("%s: %s" % (kind, str(err)[:200]))
        print("SUP_RETRY %s %s (failure %d)" % (what, errs[-1], len(errs)), flush=True)
        if kind == "server_error":
            n_err += 1
            if n_err > a.sup_retries: raise SupervisorUnavailable("server_error", what, errs)
            sleep(a.sup_retry_wait); continue
        while True:   # unreachable: wait for the server
            if time.time() - t0 >= a.sup_wait_s: raise SupervisorUnavailable("unreachable", what, errs)
            sleep(a.sup_retry_wait)
            if _ping(port, a, want_sha) is not None: break


def same_server(a, sid):
    if sid != a.server_id: raise SupervisorUnavailable("adapter_changed", "port %s" % a.sup_port, ["server identity %s != %s" % (str(sid)[:16], str(a.server_id)[:16])])


def ask_supervisor(a, q, want_sha=None):
    """One query to the supervisor, with retries.  Returns (reply, list of earlier errors)."""
    def once():
        try: rep = SC.ask_server(a.sup_port, q, timeout=a.timeout)
        except (OSError, ValueError) as e: return None, repr(e), "unreachable"
        if rep.get("error"): return rep, rep["error"], "server_error"
        same_server(a, rep.get("server_id"))
        if not isinstance(rep.get("action"), dict) or not rep.get("scores"): return rep, "reply without action / scores", "server_error"
        return rep, None, None
    return call_with_retry(once, a.sup_port, a, "supervisor", want_sha)


def candidates_with_retry(a, instr, ob, orc, seed):
    """Candidates, with retries.  Only llm_error (no connection -> unreachable, error reply -> server_error) counts as a failure; template candidates that
    fill missing slots while the server works (n_fallback > 0) are normal and are not retried."""
    def once():
        cands, meta, cinfo = VC.make_candidates(instr, ob, a.nr, a.ns, a.cand_port, seed, imgs=a._imgs, timeout=a.timeout)
        err = cinfo.get("llm_error") if a.cand_source == "llm" else None
        if not err: same_server(a, cinfo.get("server_id")); return (cands, meta, cinfo), None, None
        kind = "unreachable" if re.match(r"^(ConnectionRefused|ConnectionReset|ConnectionAborted|BrokenPipe|TimeoutError|timeout|socket\.timeout|OSError|JSONDecodeError|no port)", str(err)) else "server_error"
        return None, err, kind
    return call_with_retry(once, a.cand_port, a, "candidates")


def run(a):
    # Check the policy weights and ask the servers who they are before choosing the episodes: resume accepts only records of the same identity.
    weights = SC.verify_weights(os.environ["PI05_CHECKPOINT_PATH"], a.official_sha_file, a.allow_nonofficial, a.weights_label_ref)
    sup_info = None; a.adapter_sha256 = None
    if a.policy == "supervisor":
        # The server handles one request at a time, so a ping may have to queue: use the long --timeout.
        try: sup_info = SC.ask_server(a.sup_port, {"mode": "ping"}, timeout=max(30.0, a.timeout)); print("sup server:", sup_info, flush=True)
        except (OSError, ValueError) as e: raise SystemExit("SUP_SERVER_UNREACHABLE 127.0.0.1:%s %r (start vcl_serve.py first)" % (a.sup_port, e))
        VC.check_server(a, sup_info); a.adapter_sha256 = adapter_sha256(sup_info.get("adapter")); print("adapter sha256:", a.adapter_sha256, flush=True)
        if a.adapter_sha256.startswith("missing:"): raise SystemExit("ADAPTER_FILE_MISSING %s (no lora.pt / model_state.pt at the path reported by the server)" % sup_info.get("adapter"))
    loc_info = None; a.server_id = None
    if a.policy == "supervisor":
        if a.adapter_sha256 != sup_info["adapter_sha256"]: raise SystemExit("REFUSE: adapter file on disk is not the one the server loaded")
        a.server_id = sup_info["server_id"]
        try: loc_info = SC.ask_server(a.vpg_port, {"mode": "ping"}, timeout=max(30.0, a.timeout))
        except (OSError, ValueError) as e: raise SystemExit("LOC_SERVER_UNREACHABLE 127.0.0.1:%s %r" % (a.vpg_port, e))
        if not loc_info.get("ok"): raise SystemExit("LOC_SERVER_BAD %s" % loc_info)
    a.identity = VC.build_identity(a, weights.get("sha256"), sup_info, loc_info); a.id_flat = VC.flat_identity(a.identity); print("identity:", json.dumps(a.id_flat), flush=True)
    a.expect = own_expect(a, weights.get("sha256"), a.adapter_sha256)
    rows, todo, done = load_jobs(a); VC.refuse_mismatch(a)
    print("shard %s: %d to run, %d already done; policy=%s; result records by source %s" % (a.shard, len(todo), len(done), a.policy, json.dumps(a.skip_stats)), flush=True)
    if not todo: print("WORKER_END", flush=True); return
    import numpy as np
    import br_env as BE
    BE.setup(a.gpu)
    import sim_ops as SO
    import vexec as VE
    import torch
    torch.cuda.set_device(a.gpu)
    from rpent.robots.components.pi05_vla_server import PI05_EMBODIMENTS, build_model_cfg
    from rlinf.models.embodiment.openpi import get_model
    wdir = os.environ["PI05_CHECKPOINT_PATH"]
    model = get_model(build_model_cfg(model_path=wdir, emb_cfg=PI05_EMBODIMENTS["libero"]), torch_dtype=None).cuda().eval()
    print("model ready on cuda:%d" % torch.cuda.current_device(), flush=True)
    cond = cond_name(a, sup_info); chk = {"env": False, "infer": False}; n_consec_err = 0; n_void = 0

    def infer(obs, instr):
        o = {"main_images": np.asarray(obs["main_images"]).astype(np.uint8), "wrist_images": np.asarray(obs["wrist_images"]).astype(np.uint8),
             "extra_view_images": None, "states": np.asarray(obs["states"], dtype=np.float32), "task_descriptions": [instr]}
        with torch.no_grad():
            actions, _ = model.predict_action_batch(o, mode="eval")
        if not chk["infer"]: SC.gpu_guard(a.gpu, "post-inference"); chk["infer"] = True
        return list(actions.detach().cpu().numpy().astype(np.float32)[0])

    for r in todo:
        uid, suite, task, state, seed, cap = r["id"], r["suite"], int(r["task"]), int(r["init_state"]), int(r["env_seed"]), int(r["max_steps"])
        pseed = zlib.crc32(uid.encode()); t1 = time.time()
        rec = make_rec(a, r, cond, weights, sup_info)
        env = None; ivs = []; timer = None; unavailable = None; st = {}
        try:
            torch.manual_seed(pseed); torch.cuda.manual_seed_all(pseed); np.random.seed(pseed % (2 ** 32))
            env = BE.make_inproc(task, seed, suite); obs, _ = env.reset()
            if not chk["env"]: SC.gpu_guard(a.gpu, "env built"); chk["env"] = True
            sc = SO.Scene(env, BE, cap, cap)            # intervention motions also obey the step cap
            instr = str(obs["task_descriptions"][0]); rec["instruction"] = instr
            st = {"plan": [], "steps": 0, "ok": False, "n_calls": 0, "n_switch": 0, "gcmd": -1.0, "active": instr, "sub_until": None}
            hist = [sc.eef()]

            def on_step(a2):   # every step of an intervention motion: log the end-effector path and gripper switches, as for policy actions
                if (a2[6] > 0) != (st["gcmd"] > 0): st["n_switch"] += 1
                st["gcmd"] = float(a2[6]); hist.append(sc.eef())

            timer = QueryTimer(cap, a.ck, a.min_left, a.max_queries, a.timing); n_iv = 0
            while st["steps"] < cap and not st["ok"]:
                steps = st["steps"]
                if st["sub_until"] is not None and steps >= st["sub_until"]:   # subgoal window over: back to the original instruction
                    st["active"] = instr; st["plan"] = []; st["sub_until"] = None
                    if ivs: ivs[-1]["switch_back_step"] = steps
                qt = None
                if a.policy == "supervisor":
                    qt = timer.check(steps, lambda last: SO.Scene.stalled(hist, steps, last), st["sub_until"] is not None)
                if qt and a.max_interventions and n_iv >= a.max_interventions: st["n_skip_q"] = st.get("n_skip_q", 0) + 1; qt = None   # budget used: any answer would be forced to continue
                if qt:
                    trig = qt["trigger"]; tq = time.time()
                    ob = VC.clean_obs(steps, cap, hist, st["n_calls"], st["n_switch"], st["gcmd"]); imgs = VC.save_imgs(obs, a.img_dir, uid, steps); a._imgs = imgs
                    orc = None; tc = time.time()
                    (cands, meta, cinfo), cerrs = candidates_with_retry(a, instr, ob, orc, zlib.crc32(("cand|%s|%d" % (uid, steps)).encode()))
                    t_cand = round(time.time() - tc, 3); tv = time.time()
                    vpg, lerrs = VC.vpg_candidate(VE, sc, BE.mj(env), instr, a.img_dir, uid, steps, a.vpg_port, cands, meta, timeout=a.timeout, retry=lambda fn: call_with_retry(fn, a.vpg_port, a, "localiser"))
                    if vpg.get("why") == "loc_server_error": raise SupervisorUnavailable("unreachable", "vpregrasp locate server port %s" % a.vpg_port, [str(vpg.get("error"))])
                    t_vpg = round(time.time() - tv, 3)
                    q = {"mode": "score", "instruction": instr, "obs": ob, "cands": cands, "imgs": imgs}
                    # a failing server raises SupervisorUnavailable after the retries; it is never recorded as "continue"
                    rep, serrs = ask_supervisor(a, q, a.adapter_sha256)
                    act = rep["action"]
                    src = "supervisor_" + a.sup_mode
                    if a.sup_mode == "generate" and not rep.get("parse_ok", True): src = "parse_fail_continue"
                    iv = {"step": steps, "trigger": trig, "stalled": qt["stalled"], "decision": act, "source": src, "latency_s": rep.get("latency_s"), "wall_s": None,
                          "server_error": rep.get("error"), "raw": rep.get("raw"), "cands": cands, "cand_meta": meta,
                          "cand_info": {k: v for k, v in cinfo.items() if k != "llm_raw"}, "active_instruction_before": st["active"]}
                    if cerrs or serrs or lerrs: iv["retry_errors"] = cerrs + lerrs + serrs; rec["sup_retries"] += len(iv["retry_errors"])
                    iv.update(obs=ob, imgs=imgs, imgs_sha=VC.imgs_sha(imgs), vpg=vpg, t_candidates_s=t_cand, t_vpg_s=t_vpg, **{k: rep.get(k) for k in ("scores", "margin", "tau", "gate", "raw_action", "score_mode", "vis_mode", "n_images", "n_prompt_tokens", "logp_adapter", "logp_base", "prompt_sha", "prompt_user", "test_bonus")})
                    kind = act.get("action", "continue")
                    # where the chosen text came from: the cand_source of the menu entry, or supervisor_written if it is not in the menu
                    if kind in ("rephrase", "subgoal"):
                        m = [x for x in meta if x["arm"] == kind and SC.norm_instruction(x["text"]) == SC.norm_instruction(act.get("instruction", ""))]
                        iv["chosen_cand_source"] = m[0]["cand_source"] if m else "supervisor_written"
                    elif kind == "pregrasp":
                        iv["resolved"] = VC.vpg_chosen(act, vpg); iv["chosen_cand_source"] = "qwen_vision"
                    else: iv["chosen_cand_source"] = "fixed"
                    if kind == "pregrasp" and iv["resolved"]:
                        iv["has_position"] = True   # camera target exists (resolved = it is the listed camera candidate)
                    kind, note = decide_execution(kind, n_iv, a.max_interventions, iv.get("resolved"), iv.get("has_position"))
                    iv["executed"] = kind
                    if note: iv["note"] = note
                    if kind == "retry":
                        obs, st["steps"], ok, _ = sc.retry(obs, steps, on_step); st["ok"] = ok
                        st["plan"] = []; st["active"] = instr; n_iv += 1; iv["interv_end_step"] = st["steps"]
                    elif kind == "pregrasp":
                        obs, st["steps"], ok, miss = VE.execute(sc, obs, steps, vpg["target"], a.predz, on_step); st["ok"] = ok; iv["vpg_exec"] = dict(miss, steps_charged=st["steps"] - steps, success_during_motion=bool(ok)); miss = miss["miss_m"]
                        st["plan"] = []; st["active"] = instr; n_iv += 1; iv["interv_end_step"] = st["steps"]; iv["pregrasp_miss_m"] = miss
                    elif kind == "rephrase":
                        st["plan"] = []; st["active"] = str(act["instruction"]); n_iv += 1
                    elif kind == "subgoal":
                        st["plan"] = []; st["active"] = str(act["instruction"]); st["sub_until"] = steps + a.subh; n_iv += 1
                    iv["wall_s"] = round(time.time() - tq, 2); ivs.append(iv)
                    if st["ok"] or st["steps"] >= cap: break
                if not st["plan"]: st["plan"] = infer(obs, st["active"]); st["n_calls"] += 1
                act_v = np.asarray(st["plan"].pop(0), dtype=np.float32)
                if (act_v[6] > 0) != (st["gcmd"] > 0): st["n_switch"] += 1
                st["gcmd"] = float(act_v[6]); obs, ok = sc.step(act_v); st["steps"] += 1; st["ok"] = ok; hist.append(sc.eef())
            rec.update(success=bool(st["ok"]), steps=st["steps"], program_error=None)
        except SystemExit: raise
        except SupervisorUnavailable as e:   # not a result: the episode is run again on resume
            print("EPISODE_SUPERVISOR_UNAVAILABLE", uid, str(e)[:200], flush=True); unavailable = e
            rec.update(success=None, program_error=UNAVAILABLE, supervisor_unavailable={"kind": e.kind, "what": e.what, "errors": e.errors[-5:], "step": st.get("steps")})
        except Exception as error:  # noqa: BLE001  a program error is not a task failure: run again on resume
            import traceback
            print("EPISODE_ERROR", uid, repr(error)[:200], flush=True)
            rec.update(success=None, program_error=repr(error)[:300], traceback=traceback.format_exc()[-1200:])
        finally:
            try: env.env.close()
            except Exception: pass  # noqa: BLE001
        if timer is not None and a.policy == "supervisor": rec["query_timing"] = dict(timer.describe(), n_candidates=timer.n_cand, n_stall_missed=timer.n_stall_missed)
        rec.update(n_queries_skipped_budget=st.get("n_skip_q", 0), n_queries=len(ivs), n_interventions=sum(1 for x in ivs if x.get("executed") not in (None, "continue")), interventions=ivs,
                   n_pregrasp_unresolved=sum(1 for x in ivs if x.get("resolved") is False),
                   n_pregrasp_no_position=sum(1 for x in ivs if x.get("has_position") is False))
        rec["wall_s"] = round(time.time() - t1, 1); rec["gpu_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        with open(a.out, "a") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(json.dumps({x: rec.get(x) for x in ("id", "success", "steps", "n_queries", "n_interventions", "wall_s", "program_error")}, ensure_ascii=False), flush=True)
        n_consec_err = n_consec_err + 1 if unavailable is not None else 0; n_void += rec["program_error"] is not None
        if unavailable is not None and (unavailable.kind != "server_error" or n_consec_err >= a.sup_max_consec):
            # every further episode would fail the same way: exit without WORKER_END, the launcher runs the shard again
            print("SUPERVISOR_UNAVAILABLE_EXIT kind=%s consecutive=%d" % (unavailable.kind, n_consec_err), flush=True)
            sys.exit(3)
    print("WORKER_END voided=%d" % n_void, flush=True)


# ================================================================ paired comparison
def _load(globs, expect=None, stats=None):
    """Read results in glob order; for the same id a later valid record replaces an earlier one.  Only valid records (rec_problem is None) that match expect
    are kept, the others are counted in stats by source and reason.  Returns {id: record}; the key _site (local / cluster) is added to each record."""
    d = {}; stats = stats if stats is not None else {}
    for g in globs:
        for f in sorted(glob.glob(g)):
            site = site_of(f); st = stats.setdefault(site, collections.Counter()); hosts = stats.setdefault("hostnames_" + site, collections.Counter())
            for l in open(f):
                try: r = json.loads(l)
                except ValueError: st["bad_json_line"] += 1; continue
                st["lines"] += 1
                why = rec_problem(r)
                if why is None:
                    mm = identity_mismatch(r, expect)
                    if mm: why = "mismatch:" + ",".join(mm)
                if why: st["rejected:" + why] += 1; continue
                st["accepted"] += 1; hosts[r.get("hostname") or "(no hostname)"] += 1
                if r["id"] in d: st["duplicate_id_overrides_earlier"] += 1
                r = dict(r); r["_site"] = site; d[r["id"]] = r
    return d


def print_load_stats(name, stats):
    for site in ("local", "cluster"):
        st = stats.get(site)
        if not st: continue
        rej = {k[len("rejected:"):]: v for k, v in sorted(st.items()) if k.startswith("rejected:")}
        print("RECORDS %-5s %-7s lines=%d accepted=%d rejected=%d %s hosts=%s" % (name, site, st.get("lines", 0), st.get("accepted", 0), sum(rej.values()),
                                                                             json.dumps(rej, ensure_ascii=False), json.dumps(dict(stats.get("hostnames_" + site, {})), ensure_ascii=False)))


def continue_selfcheck(B, O, ids):
    """Determinism check: an episode in which the supervisor was never asked, or always chose continue, runs the same actions as the plain policy (a query uses no
    random numbers of the policy or the simulator, and continue does not cut the action chunk), so success and steps must be equal.
    Only meaningful if base was made with --policy none.  Returns n / identical / different and the first ids that differ."""
    out = {}
    for name, sel in (("never_queried", lambda r: not r.get("interventions")),
                      ("all_continue", lambda r: bool(r.get("interventions")) and all((iv.get("decision") or {}).get("action") == "continue" for iv in r["interventions"]))):
        g = [i for i in ids if sel(O[i])]; diff = [i for i in g if (bool(B[i]["success"]), B[i].get("steps")) != (bool(O[i]["success"]), O[i].get("steps"))]
        xs = [i for i in g if B[i].get("_site") != O[i].get("_site")]
        out[name] = {"n": len(g), "identical": len(g) - len(diff), "different": len(diff), "cross_site": len(xs),
                     "different_same_site": sum(1 for i in diff if i not in set(xs)),
                     "examples": [{"id": i, "base": [B[i]["success"], B[i].get("steps")], "ours": [O[i]["success"], O[i].get("steps")]} for i in diff[:5]]}
    return out


def _mcnemar(b, c):
    """p value of the exact McNemar test (two-sided binomial).  b = only base succeeded, c = only ours succeeded."""
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def task_key(r):
    """Base suite + task number, for example goal:3 or 10:7; all perturbations of a task share one key (same as build_pairs.task_key)."""
    return "%s:%d" % (r["suite"].split("_")[1], int(r["task"]))


def load_holdout(path):
    """--holdout-from: output folder of build_pairs or its stats.json -> (set of held-out tasks, path of stats.json)."""
    p = path if path.endswith(".json") else os.path.join(path, "stats.json")
    st = json.load(open(p))
    if "holdout_tasks" not in st: raise SystemExit("no holdout_tasks in %s" % p)
    return set(st["holdout_tasks"]), p


def load_ids(paths):
    """--exclude-ids: files or globs.  .jsonl = data-generation output: the trunk ids that were really run (preferred); .csv = the id column of a job table
    (also excludes episodes that were planned but not run)."""
    ids = set(); files = []
    for g in paths:
        fs = sorted(glob.glob(g))
        if not fs: raise SystemExit("--exclude-ids: no such file: %s" % g)
        for f in fs:
            if f.endswith(".jsonl"):
                for l in open(f, encoding="utf-8"):
                    try: x = json.loads(l)
                    except ValueError: continue
                    if x.get("id"): ids.add(x["id"])
            else:
                rows = list(csv.DictReader(open(f, encoding="utf-8")))
                if rows and "id" not in rows[0]: raise SystemExit("%s has no id column" % f)
                ids |= {r["id"] for r in rows}
            files.append(f)
    return ids, files


def paired_stats(B, O, ids):
    """Paired by id, for every suite and ALL: n, success rates, difference, discordant counts, exact McNemar p."""
    by = collections.defaultdict(lambda: [0, 0, 0, 0, 0])   # n, base_succ, ours_succ, base_only, ours_only
    for i in ids:
        for key in (B[i]["suite"], "ALL"):
            x = by[key]; sb, so = bool(B[i]["success"]), bool(O[i]["success"])
            x[0] += 1; x[1] += sb; x[2] += so; x[3] += sb and not so; x[4] += so and not sb
    out = {}
    for k in sorted(by, key=lambda s: (s == "ALL", s)):
        n, sb, so, b, c = by[k]
        out[k] = {"n": n, "base": round(sb / n, 4), "ours": round(so / n, 4), "diff": round((so - sb) / n, 4),
                  "base_only": b, "ours_only": c, "mcnemar_p": round(_mcnemar(b, c), 4)}
    if "ALL" not in out: out["ALL"] = {"n": 0, "base": None, "ours": None, "diff": None, "base_only": 0, "ours_only": 0, "mcnemar_p": None}
    return out


def compare(a):
    """Compare two result sets paired by episode id, in three groups:
      holdout_tasks          tasks held out from training (holdout_tasks of --holdout-from): the main group;
      train_tasks_non_trunk  episodes of training tasks that are not in --exclude-ids (trunk episodes used for data generation are left out);
      all                    all paired episodes.
    Without --holdout-from only "all" (and "non_trunk" if --exclude-ids is given)."""
    eb, eo = load_expect(getattr(a, "expect_base", "")), load_expect(getattr(a, "expect_ours", "")); sb, so = {}, {}; a.same_site_only = getattr(a, "same_site_only", False)
    B, O = _load(a.base, eb, sb), _load(a.ours, eo, so); VC.check_compare(B, O); ids = sorted(set(B) & set(O))
    # pairs with one result file inside and one outside a folder named cluster/ are counted; --same-site-only leaves them out
    xsite = [i for i in ids if B[i]["_site"] != O[i]["_site"]]
    if a.same_site_only: ids = [i for i in ids if B[i]["_site"] == O[i]["_site"]]
    jstat = lambda st: {k: (dict(v) if isinstance(v, collections.Counter) else v) for k, v in st.items()}
    out = {"base_records": len(B), "ours_records": len(O), "paired": len(ids), "main_result_group": None, "groups": {},
           "load_stats": {"base": jstat(sb), "ours": jstat(so)}, "expect": {"base": eb, "ours": eo},
           "cross_site_pairs": len(xsite), "same_site_only": bool(a.same_site_only),
           "paired_by_site": dict(collections.Counter("%s/%s" % (B[i]["_site"], O[i]["_site"]) for i in ids))}
    base_inproc = bool(B) and all(r.get("cond") == "inproc_no_takeover" for r in B.values())
    if base_inproc and any(r.get("supervisor") for r in O.values()): out["selfcheck_continue_vs_inproc_none"] = continue_selfcheck(B, O, ids)
    hold = None; trunk = set()
    if a.holdout_from:
        hold, hp = load_holdout(a.holdout_from); out["holdout_from"] = hp; out["holdout_tasks"] = sorted(hold)
    if a.exclude_ids:
        trunk, files = load_ids(a.exclude_ids); out["exclude_ids_files"] = files; out["n_exclude_ids"] = len(trunk)
    groups = [("all", ids, "all paired episodes")]
    if hold is not None:
        h = [i for i in ids if task_key(B[i]) in hold]
        t = [i for i in ids if task_key(B[i]) not in hold and i not in trunk]
        groups = [("holdout_tasks", h, "held-out tasks (main group)"),
                  ("train_tasks_non_trunk", t, "training tasks, episodes not used as trunks" + ("" if a.exclude_ids else " (no --exclude-ids given: trunk episodes are not left out)"))] + groups
        out["main_result_group"] = "holdout_tasks"
        out["n_excluded_trunk_in_train_tasks"] = sum(1 for i in ids if task_key(B[i]) not in hold and i in trunk)
    elif a.exclude_ids:
        groups = [("non_trunk", [i for i in ids if i not in trunk], "episodes not used as trunks (no --holdout-from given: held-out tasks are not separated)")] + groups
    for name, gids, desc in groups:
        g = {"desc": desc, "n": len(gids), "per_suite": paired_stats(B, O, gids)}
        if trunk: g["n_trunk_ids_in_group"] = sum(1 for i in gids if i in trunk)
        out["groups"][name] = g
    out["per_suite"] = out["groups"]["all"]["per_suite"]
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print_load_stats("base", sb); print_load_stats("ours", so)
    if xsite: print("CROSS_SITE_PAIRS %d (one result file is inside a folder named cluster/, the other is not; %s)" % (len(xsite), "left out" if a.same_site_only else "counted, use --same-site-only to leave them out"))
    sc = out.get("selfcheck_continue_vs_inproc_none")
    if sc:
        for k, v in sc.items():
            print("SELFCHECK %-14s n=%d identical=%d different=%d (same-site different=%d, cross-site=%d)%s" % (
                k, v["n"], v["identical"], v["different"], v["different_same_site"], v["cross_site"], "   <- should be 0, check simulator / random numbers" if v["different_same_site"] else ""))
    for name, g in out["groups"].items():
        x = g["per_suite"]["ALL"]
        print("SUMMARY %-22s n=%-5d base=%s ours=%s diff=%s mcnemar_p=%s%s" % (name, g["n"], x["base"], x["ours"], x["diff"], x["mcnemar_p"],
                                                                         "   <- main group" if name == out["main_result_group"] else ""))
    return out


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--jobs", default=os.path.join(DATA, "jobs_full.csv")); r.add_argument("--out", required=True)
    r.add_argument("--gpu", type=int, required=True); r.add_argument("--shard", default="0/1"); r.add_argument("--tag", default="sup_closed_loop")
    r.add_argument("--policy", choices=["supervisor", "none"], default="supervisor", help="none = plain policy without supervisor (paired control)")
    r.add_argument("--sup-port", type=int, default=0); r.add_argument("--sup-mode", choices=["score", "generate"], default="score")
    r.add_argument("--cand-source", choices=SC.CAND_SOURCES, default="llm"); r.add_argument("--cand-port", type=int, default=None, help="default: same as --sup-port")
    r.add_argument("--goal-status", action="store_true", help="ablation of another supervisor version; refused by this one")
    r.add_argument("--no-menu", action="store_true", help="no candidate menu; refused by this version")
    r.add_argument("--ck", type=int, default=int(os.environ.get("SUP_CK", "60"))); r.add_argument("--subh", type=int, default=int(os.environ.get("SUP_SUBH", "80")))
    r.add_argument("--predz", type=float, default=float(os.environ.get("SUP_PREDZ", "0.08")))
    r.add_argument("--nr", type=int, default=2); r.add_argument("--ns", type=int, default=2); r.add_argument("--np", type=int, default=2, help="number of pregrasp candidates; set to 0 here, the camera candidate is added separately")
    r.add_argument("--pregrasp-menu", choices=["all", "cands"], default="all", help="replaced by 'camera' for --policy supervisor")
    r.add_argument("--allow-nonofficial", action="store_true", help="run even if the sha256 of the policy weights differs from the record file")
    r.add_argument("--official-sha-file", default=os.environ.get("SUP_OFFICIAL_SHA_FILE", os.path.join(os.environ.get("PI05_CHECKPOINT_PATH", ""), "model.safetensors.sha256")))
    r.add_argument("--weights-label-ref", default=os.path.join(RUNS, "full_official", "out_*.jsonl"), help="baseline result files from which the weights.repo label is taken when the sha256 matches")
    r.add_argument("--check-weights", action="store_true", help="dry run: also check the sha256 of the policy weights")
    r.add_argument("--timing", choices=["adaptive", "legacy"], default=os.environ.get("SUP_CL_TIMING", "adaptive"),
                   help="when to query: adaptive (the rule used for data generation, see the file header) or legacy (every --ck steps from step 0)")
    r.add_argument("--min-left", type=int, default=int(os.environ.get("SUP_CL_MIN_LEFT", "80")), help="no query with fewer steps left than this (adaptive; same as SUP_MIN_LEFT in data generation)")
    r.add_argument("--first-rows", type=int, default=0, help="use only the first N rows of the job table (cut before sharding; 0 = all)")
    r.add_argument("--skip-ids-from", nargs="*", default=[], help="result files (globs allowed) whose valid episodes count as done, for example results made on another machine")
    r.add_argument("--max-queries", type=int, default=None, help="queries per episode (0 = no limit; default 3 for adaptive, 0 for legacy)"); r.add_argument("--max-interventions", type=int, default=0, help="interventions per episode (0 = the gate's own limit)")
    r.add_argument("--vpg-port", type=int, default=int(os.environ.get("SUP_VPG_PORT", "47851")), help="port of the camera localiser (loc_entry.py)")
    r.add_argument("--img-dir", default="", help="where query images are written (default <out dir>/img)"); r.add_argument("--allow-test-bonus", action="store_true", help="accept a server started with VCL_TEST_BONUS (tests only)")
    r.add_argument("--timeout", type=float, default=600.0); r.add_argument("--suites", default=""); r.add_argument("--limit", type=int, default=0)
    r.add_argument("--log-obs", action="store_true", help="no effect: observations and scores are always stored"); r.add_argument("--dry-run", action="store_true"); r.add_argument("--ping", action="store_true")
    r.add_argument("--keys-ref", default=os.path.join(RUNS, "full_official", "out_0.jsonl"), help="baseline result file whose record keys are checked in a dry run")
    r.add_argument("--sup-wait-s", type=float, default=float(os.environ.get("SUP_CL_SUP_WAIT_S", "1200")), help="how long to wait for an unreachable server, seconds (ping every --sup-retry-wait seconds)")
    r.add_argument("--sup-retry-wait", type=float, default=float(os.environ.get("SUP_CL_SUP_RETRY_WAIT", "30")))
    r.add_argument("--sup-retries", type=int, default=int(os.environ.get("SUP_CL_SUP_RETRIES", "2")), help="further tries after an error reply")
    r.add_argument("--sup-max-consec", type=int, default=3, help="exit after this many episodes in a row were voided by server errors")
    r.add_argument("--expect", default="", help="dry run: identity that existing records must match (JSON file or string); a real run uses its own")
    r.add_argument("--print-expect", action="store_true", help="print the identity of this configuration as JSON and exit (weights from the record file, adapter from --expect-adapter)")
    r.add_argument("--expect-adapter", default="", help="adapter folder for --print-expect")
    c = sp.add_parser("compare"); c.add_argument("--base", nargs="+", required=True); c.add_argument("--ours", nargs="+", required=True)
    c.add_argument("--holdout-from", default="", help="output folder of the pair builder or its stats.json (holdout_tasks is read)")
    c.add_argument("--exclude-ids", nargs="*", default=[], help="data-generation outputs out_*.jsonl (preferred) or job tables .csv; several files or globs")
    c.add_argument("--expect-base", default="", help="accept only base records with this identity: JSON file or string (output of run --print-expect); empty = no check")
    c.add_argument("--expect-ours", default="", help="the same for ours")
    c.add_argument("--same-site-only", action="store_true", help="use only pairs whose two result files are both inside, or both outside, a folder named cluster/ (put files copied from another machine there)")
    a = ap.parse_args()
    if a.cmd == "compare": return compare(a)
    if a.max_queries is None: a.max_queries = int(os.environ.get("SUP_CL_MAX_QUERIES", "3" if a.timing == "adaptive" else "0"))
    check_args(a)
    a.jobs_sha256 = file_sha(a.jobs)
    if a.print_expect:
        print(json.dumps(own_expect(a, official_sha(a), adapter_sha256(a.expect_adapter) if a.policy != "none" else None), ensure_ascii=False)); return
    if a.dry_run:
        a.expect = load_expect(a.expect) if a.expect else own_expect(a)
        return dry_run(a)
    run(a)


if __name__ == "__main__":
    main()
