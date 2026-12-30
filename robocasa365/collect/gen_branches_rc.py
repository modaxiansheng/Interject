"""Branch data for the RoboCasa365 supervisor (the RoboCasa version of the LIBERO-PRO collection; checkpoint choice, adaptive repeats, early stop and record format come from gen_branches.py).
These are training data, not benchmark results (tag=sup_gen_rc). They use only tasks and seeds that are not evaluated: target50 is always refused, and episode seeds start at GEN_SEED_BASE,
which does not overlap with the evaluation / baseline seeds (7..2506, 5007..7506); run checks this again. The pipeline runs this file through gen_vpg_rc.py and gen_fix.py.

Two commands:
  1) Job table (CPU; imports robocasa for the task list and the horizons):
       python gen_branches_rc.py make-jobs --out jobs_gen.csv [--max-horizon 1500] [--long-max-horizon 3000 --long-frac 0.5]
                                           [--seeds-per-task 3] [--trunks-per-seed 2] [--split pretrain] [--tasks A,B]
     (Shards are not part of the table: run takes rows[k::n] for SUP_SHARD=k/n.)
     Task pool = the 317 tasks of RoboCasa365 without target50: all tasks with horizon <= --max-horizon, and the share --long-frac (chosen by a hash of the name) of the tasks with
     horizon in (max-horizon, long-max-horizon], so that the time budgets are closer to those of target50.
     --seeds-per-task scenes per task (seed = GEN_SEED_BASE + 1000 x index of the task in all_tasks + k) and --trunks-per-seed trunks per scene (same scene, other policy
     noise; the id ends with |r<number>). Several trunks per scene are needed for pairs "nearly the same state, another best decision": only checkpoints of the same scene
     can be compared (rc_build_pairs.sdist_rc). Order: small horizons first, tasks take turns within a horizon.
  2) Branches (needs the policy server xr_server.py; this process only simulates and renders, on GPU SUP_GPU):
       SUP_GPU=<gpu> SUP_SHARD=k/n python gen_branches_rc.py run <jobs.csv> <out.jsonl> --xr-port 10186 [--cand-source llm|rule] [--cand-port 47821]
     Trunks that are already finished (no error) are skipped, so the same command resumes.

Each trunk (one episode = task and seed):
  trunk    the loop of the policy's evaluation script (gym.make(split, seed=7) -> reset(seed=episode seed), history of 4 frames with interval 2, 16 steps per action chunk, crop 0.95,
           step limit = horizon of the task); the only difference is that the policy noise is seeded by (stream, number of the call), see rc_sim.
           Checkpoints are at chunk boundaries only (no planned action left, the policy is about to be called): grid = rc_common.ck_grid(horizon) (also used by the closed loop),
           stall = net displacement of end effector and base both < 1.5 cm in the last 48 steps;
           none at step 0, none with fewer than SUP_RC_MIN_LEFT=160 steps left; at most SUP_MAXCK=3 per trunk (stalls first, then grid points, distance >= SUP_RC_MIN_GAP=96),
           by ck_trigger / select_checkpoints of gen_branches.py with explicit parameters.
           Trunks that succeed are branched only with probability SUP_RC_SUCC_KEEP (by a hash of the id).
Branches (from the restored snapshot of the checkpoint, each repeat with its own policy noise):
    cont     the policy goes on;
    retry    open the gripper for 6 steps, raise to at least the start height, move back to the start position of the end effector relative to the base (proprioception only; P control, base fixed),
             then the policy starts again with the original instruction;
    rephrase planned actions are cleared and the policy gets a rewritten full instruction until the end of the branch;
    subgoal  planned actions are cleared, the policy gets a subgoal instruction for SUP_RC_SUBH=160 steps (10 chunks), then the original instruction again.
  Step limit of a branch: the horizon (SUP_RC_BRANCH_MAX=0; success_in_cap = success within the horizon).
           With SUP_RC_BRANCH_MAX=N>0 the window is min(horizon, checkpoint + N), and retry gets the steps of its scripted motion in addition (same number of policy steps for all
           interventions); window_truncated=true means that the window ended before the horizon without success; rc_build_pairs drops such checkpoints by default.
  Repeats: K1=2 per intervention in the first round; topped up to K=4 (cont / retry / ci=0 of each kind; others K=2) only if the success rates differ; if everything fails in the first round
           of the first 2 checkpoints, the other checkpoints are skipped.
  SUP_RC_CHECK_CONT=1: at every chosen checkpoint one extra continue with the noise stream of the trunk, compared with the trunk step by step (determinism_check, not part of the branch data).
Observation for the prompt: rc_sim.Tracker.observe (proprioception and progress). The images (left / right / wrist PNG) are stored; simulator state for labels is in oracle of the checkpoint.
"""
import argparse, csv, json, os, sys, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import rc_common as RC  # noqa: E402
SC = RC.patch_sup_common()
import gen_branches as GB  # noqa: E402  (pure functions ck_trigger / select_checkpoints / process_checkpoints / plan_arms)

XR_REPO = os.environ.get("SUP_RC_XR_REPO", os.path.join(RC.ROOT, "third_party", "Xiaomi-Robotics-1"))
XR_MODEL = os.environ.get("SUP_RC_XR_MODEL", os.path.join(RC.ROOT, "checkpoints", "Xiaomi-Robotics-1-RoboCasa365"))
CK_MODE = RC.CK_MODE; MAXCK = int(os.environ.get("SUP_MAXCK", "3"))
MIN_LEFT = int(os.environ.get("SUP_RC_MIN_LEFT", "160")); MIN_GAP = int(os.environ.get("SUP_RC_MIN_GAP", "96"))
K1 = int(os.environ.get("SUP_K1", "2")); ABANDON_N = int(os.environ.get("SUP_ABANDON_N", "2"))
K_MAIN = int(os.environ.get("SUP_K", "4")); K_OTHER = int(os.environ.get("SUP_K_OTHER", "2"))
NR = int(os.environ.get("SUP_NR", "2")); NS = int(os.environ.get("SUP_NS", "2"))
SUBH = int(os.environ.get("SUP_RC_SUBH", "160")); BRANCH_MAX = int(os.environ.get("SUP_RC_BRANCH_MAX", "0"))
SUCC_KEEP = float(os.environ.get("SUP_RC_SUCC_KEEP", "0.34")); SAVE_IMG = os.environ.get("SUP_IMG", "1") == "1"
CHECK_CONT = os.environ.get("SUP_RC_CHECK_CONT", "0") == "1"
ARMS = tuple(x for x in os.environ.get("SUP_RC_ARMS", ",".join(RC.ARMS_RC)).split(",") if x)
REPLAN, OBS_H, OBS_I, CROP, BUILD_SEED = 16, 4, 2, 0.95, 7
CODE_SHA = __import__("hashlib").sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()


def kof(arm, ci):
    return K_MAIN if arm in ("cont", "retry") or ci == 0 else K_OTHER


def keep_success_trunk(uid, frac=None):
    frac = SUCC_KEEP if frac is None else frac
    return zlib.crc32(("succ|" + uid).encode()) % 1000 < int(round(frac * 1000))


def trunk_trigger(steps, stall, cap):
    """Is this chunk boundary of the trunk a checkpoint candidate ("grid" / "stall" / None)? closed_loop_rc.query_trigger calls the same GB.ck_trigger + RC.ck_grid,
    so the query steps of a closed-loop episode that always continues are the candidate steps of the same trajectory in data generation (tests/cpu_rc_test.py checks this)."""
    return GB.ck_trigger(steps, stall, cap, grid=RC.ck_grid(cap), min_left=MIN_LEFT, adaptive=True)


def done_ids(globs, ok=lambda r: True):
    """Read all jsonl files of the output folder (not only the one of this shard) and return the finished ids, so a resumed run with another number of shards does not repeat them."""
    import glob as _g
    out = set()
    for g in globs:
        for f in sorted(_g.glob(g)):
            for l in open(f):
                try: r = json.loads(l)
                except ValueError: continue
                if isinstance(r, dict) and r.get("id") and ok(r): out.add(r["id"])
    return out


# ================================================================ job table
def order_jobs(tasks, horizons, seeds_per_task, all_index, split="pretrain", seed_base=None, trunks_per_seed=1):
    """tasks: task names; horizons: {task: horizon}; all_index: {task: index in all_tasks}. Returns the rows (dicts), small horizons first, tasks take turns within a horizon."""
    seed_base = RC.GEN_SEED_BASE if seed_base is None else seed_base
    bad = [t for t in tasks if t in RC.TARGET50]
    if bad: raise SystemExit("REFUSE: evaluation tasks (target50) must not be used for data generation: %s" % bad)
    by = {}
    for t in tasks:
        rows = []
        for k in range(seeds_per_task):
            s = seed_base + 1000 * all_index[t] + k
            if RC.seed_is_eval(s): raise SystemExit("REFUSE: seed %d is in the range of the evaluation seeds" % s)
            for rr in range(trunks_per_seed):   # rr=0 has no suffix
                uid = "rcgen|%s|%s|%d" % (split, t, s) + ("|r%d" % rr if rr else "")
                rows.append({"id": uid, "task": t, "task_index": all_index[t], "split": split, "build_seed": BUILD_SEED,
                             "ep_seed": s, "horizon": int(horizons[t]), "k": k, "rep": rr})
        by.setdefault(int(horizons[t]), []).append(sorted(rows, key=lambda r: zlib.crc32(r["id"].encode())))
    out = []
    for h in sorted(by):
        qs = [list(x) for x in sorted(by[h], key=lambda rs: zlib.crc32(rs[0]["task"].encode()))]
        while any(qs):
            for q in qs:
                if q: out.append(q.pop(0))
    return out


def make_jobs(a):
    import robocasa  # noqa: F401
    from robocasa.utils.dataset_registry import TASK_SET_REGISTRY, ATOMIC_TASK_DATASETS
    from robocasa.utils.dataset_registry_utils import get_task_horizon
    allt = list(TASK_SET_REGISTRY["all_tasks"]); idx = {t: i for i, t in enumerate(allt)}
    if set(TASK_SET_REGISTRY["target50"]) != set(RC.TARGET50): raise SystemExit("target50 differs from rc_common.TARGET50; check the task tables first")
    pool = [t for t in (a.tasks.split(",") if a.tasks else allt) if t not in RC.TARGET50]
    hz = {t: get_task_horizon(t) for t in pool}
    longp = sorted([t for t in pool if a.max_horizon < hz[t] <= a.long_max_horizon], key=lambda t: zlib.crc32(("long|" + t).encode()))
    longp = longp[:int(round(a.long_frac * len(longp)))]
    pool = [t for t in pool if hz[t] <= a.max_horizon] + longp
    rows = order_jobs(pool, hz, a.seeds_per_task, idx, a.split, trunks_per_seed=a.trunks_per_seed)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); tmp = a.out + ".tmp%d" % os.getpid()
    cols = ["id", "task", "task_index", "category", "split", "build_seed", "ep_seed", "horizon", "rep"]
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in rows: w.writerow([r["id"], r["task"], r["task_index"], "atomic" if r["task"] in ATOMIC_TASK_DATASETS else "composite",
                                   r["split"], r["build_seed"], r["ep_seed"], r["horizon"], r["rep"]])
    os.replace(tmp, a.out)
    na = sum(t in ATOMIC_TASK_DATASETS for t in pool)
    print("pool tasks %d (atomic %d, composite %d; max_horizon %d + %d long tasks in (%d, %d]) scenes %d trunks %d -> %s" % (
        len(pool), na, len(pool) - na, a.max_horizon, len(longp), a.max_horizon, a.long_max_horizon, len(pool) * a.seeds_per_task, len(rows), a.out))
    print("sum_horizon_steps %d  mean_horizon %.0f" % (sum(r["horizon"] for r in rows), sum(r["horizon"] for r in rows) / max(1, len(rows))))


# ================================================================ environment and policy client
def setup_xr():
    sys.path.insert(0, os.path.join(XR_REPO, "eval_robocasa365")); sys.path.insert(0, os.path.join(XR_REPO, "deploy"))
    import entry  # noqa: F401  (evaluation script of the policy; only its functions are imported)
    return entry


def make_infer(ec, entry):
    import numpy as np

    def infer(ps, instr, seed):
        states, images = ps.history(entry.sample_history)
        sh = np.asarray(states, dtype=np.float32); st = np.zeros((1, sh.shape[0], entry.STATE_DIM), dtype=np.float32); st[0, :, :sh.shape[-1]] = sh
        inputs = ec.processor.apply_chat_template(ec._build_messages(images, instr), tokenize=True, return_dict=True, return_tensors="pt",
                                                  do_resize=False, state=st, robot_type=ec.robot_type)
        req = dict(inputs); req["task_id"] = ec.robot_type; req["sup_seed"] = int(seed)
        acts = ec.client(**req)
        acts = np.asarray(acts[0, :, :entry.ACTION_DIM].float().cpu().numpy(), dtype=np.float32)
        if len(acts) < REPLAN: raise RuntimeError("model returned %d actions < replan %d" % (len(acts), REPLAN))
        return acts[:REPLAN]
    return infer


def check_gpu_env():
    gpu = int(os.environ["SUP_GPU"])
    if os.environ.get("MUJOCO_EGL_DEVICE_ID") != str(gpu): raise SystemExit("REFUSE: MUJOCO_EGL_DEVICE_ID must equal SUP_GPU (set by the launcher)")
    return gpu


def save_imgs(root, uid, step, obs, tag="ck"):
    if not SAVE_IMG: return None
    import numpy as np
    from PIL import Image
    d = os.path.join(root, uid.replace("|", "_")); os.makedirs(d, exist_ok=True); out = {}
    for k in ("video.robot0_agentview_left", "video.robot0_agentview_right", "video.robot0_eye_in_hand"):
        nm = k.split("robot0_")[1]; p = os.path.join(d, "%s%04d_%s.png" % (tag, step, nm)); Image.fromarray(np.asarray(obs[k]).astype(np.uint8)).save(p, optimize=True)
        out[nm] = os.path.relpath(p, root)
    return out


def vla_run(R, infer, ps, tr, instr, steps, end, stream, nc0=0):
    """Run the policy from the current state to step end or to success. Returns (steps, ok, number of calls)."""
    nc = nc0; ok = False
    while steps < end and not ok:
        if not ps.plan:
            ps.plan.extend(infer(ps, instr, R.stream_seed(stream, nc))); nc += 1; tr.n_calls += 1
        _, ok, done = R.runner.step(ps.plan.popleft(), ps, tr); steps += 1
        if done: break
    return steps, ok, nc - nc0


def step_digest(genv, ps):
    """For determinism checks: (digest of the physics, of the three images, of the 14-dim state)."""
    import rc_sim
    return (rc_sim.phys_digest(genv), zlib.crc32(b"".join(ps.img[k][-1].tobytes() for k in rc_sim.CAMERA_KEYS)), zlib.crc32(ps.st[-1].tobytes()))


# ================================================================ branches
def run(a):
    gpu = check_gpu_env()
    k, n = map(int, os.environ.get("SUP_SHARD", "0/1").split("/"))
    rows = list(csv.DictReader(open(a.jobs, encoding="utf-8")))[k::n]; out = a.out
    if a.max_jobs: rows = rows[:a.max_jobs]
    done = done_ids([a.done_glob or os.path.join(os.path.dirname(os.path.abspath(out)), "out_*.jsonl"), out], ok=lambda r: "error" not in r)
    rows = [r for r in rows if r["id"] not in done]
    for r in rows:
        if r["task"] in RC.TARGET50 or RC.seed_is_eval(int(r["ep_seed"])): raise SystemExit("REFUSE: job %s belongs to the evaluation setting" % r["id"])
    cfg = {"adaptive": True, "ck": "auto: max(96, floor(h/4) aligned to 16)" if CK_MODE == "auto" else int(CK_MODE), "maxck": MAXCK, "min_left": MIN_LEFT, "min_gap": MIN_GAP, "k1": K1, "abandon_n": ABANDON_N, "k_main": K_MAIN,
           "k_other": K_OTHER, "arms": list(ARMS), "nr": NR, "ns": NS, "np": 0, "subh": SUBH, "branch_max": BRANCH_MAX, "succ_keep": SUCC_KEEP,
           "replan": REPLAN, "obs_history": OBS_H, "obs_interval": OBS_I, "crop": CROP, "cand_source": a.cand_source, "cand_port": a.cand_port,
           "check_cont": CHECK_CONT, "goal_status": False}
    print("shard %d/%d: %d to run, %d done; cfg=%s" % (k, n, len(rows), len(done), json.dumps(cfg)), flush=True)
    if not rows: print("WORKER_END", flush=True); return
    import numpy as np
    import gymnasium as gym
    import robocasa  # noqa: F401
    from robocasa.utils.env_utils import convert_action
    import rc_sim
    entry = setup_xr()
    ec = entry.EvalClient(model_path=XR_MODEL, host="127.0.0.1", port=a.xr_port, robot_type=entry.ROBOT_TYPE, crop_ratio=CROP)
    infer = make_infer(ec, entry)
    print("model ready (xr server 127.0.0.1:%d)" % a.xr_port, flush=True)
    if a.cand_source == "llm":
        try: print("cand server ping:", SC.ask_server(a.cand_port, {"mode": "ping"}, timeout=10), flush=True)
        except (OSError, ValueError) as e:
            # An llm batch must not silently contain rule candidates: an unreachable candidate server ends the worker (exit code 3);
            # SUP_CAND_FALLBACK_OK=1 allows the fallback to rule candidates (each one is recorded with cand_source=rule).
            if os.environ.get("SUP_CAND_FALLBACK_OK", "0") != "1":
                print("CAND_SERVER_UNAVAILABLE: the candidate server cannot be reached; an llm batch does not fall back to rule templates (exit code 3):", repr(e)[:200], flush=True); sys.exit(3)
            print("CAND_SERVER_UNAVAILABLE (SUP_CAND_FALLBACK_OK=1: rule templates are used, recorded as cand_source=rule):", repr(e)[:200], flush=True)
    # SUP_RC_IMG_ROOT: folder for the images (the queue uses a temporary folder and packs it at the end of a shard); the records hold relative paths (<trunk>/<file>)
    imgroot = os.environ.get("SUP_RC_IMG_ROOT") or os.path.join(os.path.dirname(os.path.abspath(out)), "img"); chk = {"env": False}

    class NS_: pass
    for row in rows:
        uid, task, cap, eps = row["id"], row["task"], int(row["horizon"]), int(row["ep_seed"]); t1 = time.time()
        rec = {"id": uid, "suite": "rc_%s_%s" % (row["category"], row["split"]), "perturbation": "none", "task": int(row["task_index"]), "task_name": task,
               "category": row["category"], "split": row["split"], "init_state": eps, "env_seed": eps, "build_seed": int(row["build_seed"]), "cap": cap, "limit": cap,
               "gpu": gpu, "site": RC.SITE, "code_sha256": CODE_SHA, "dep_sha256": RC.DEP_SHA, "prompt_version": RC.PROMPT_VERSION, "tag": "sup_gen_rc", "cfg": cfg,
               "scene": "%s|%s|%d" % (row["split"], task, eps), "ck_grid": RC.ck_grid(cap), "rep": int(row.get("rep") or 0),
               "weights": {"repo": "XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365", "dir": XR_MODEL, "server": "sup_rc/xr_server.py (seeded)",
                           "xr_attn": os.environ.get("SUP_RC_XR_ATTN", "flash_attention_2"), "xr_weights_sha": os.environ.get("SUP_RC_XR_WEIGHTS_SHA")},
               "propose_n": int(os.environ.get("SUP_RC_PROPOSE_N", "1")), "ck_rule": RC.CK_MODE, "dep_sha": RC.DEP_SHA_DIGEST,
               "privileged_state": RC.PRIVILEGED_STATE_RC, "label_side_privileged": RC.LABEL_SIDE_PRIVILEGED, "time": time.strftime("%F %T")}
        genv = None
        try:
            genv = gym.make("robocasa/%s" % task, split=row["split"], seed=int(row["build_seed"])).unwrapped
            obs, _ = entry.reset_env(genv, eps)
            if not chk["env"]: SC.gpu_guard(gpu, "env built"); chk["env"] = True
            instr = str(obs["annotation.human.task_description"]); rec["instruction"] = instr
            objs = rc_sim.stateful_objects(genv); R = NS_(); R.runner = rc_sim.Runner(genv, convert_action); R.stream_seed = rc_sim.stream_seed
            ps = rc_sim.PolicyState(obs, OBS_H, OBS_I, entry.observation_to_state); tr = rc_sim.Tracker(obs); home = rc_sim.proprio(obs)[0].copy()
            trunk_stream = uid + "/trunk"
            # ---------------- trunk
            steps = 0; ok_t = False; cands = []; last_ck = -10 ** 9; trace = []; trunk_chunks = []; ts = time.time()
            while steps < cap and not ok_t:
                if not ps.plan:
                    stall = tr.stalled(steps, last_ck); trig = trunk_trigger(steps, stall, cap)
                    if trig:
                        cands.append({"step": steps, "trigger": trig, "stalled": bool(stall), "snap": rc_sim.snapshot(genv, objs), "ps": ps.copy(), "tr": tr.copy(),
                                      "obs": tr.observe(steps, cap), "oracle": rc_sim.oracle(genv), "n_calls": tr.n_calls}); last_ck = steps
                    ch = infer(ps, instr, rc_sim.stream_seed(trunk_stream, tr.n_calls)); ps.plan.extend(ch); tr.n_calls += 1
                    if CHECK_CONT: trunk_chunks.append(ch)
                    if tr.n_calls == 1 and not chk.get("infer"): SC.gpu_guard(gpu, "post-inference"); chk["infer"] = True
                _, ok_t, dn = R.runner.step(ps.plan.popleft(), ps, tr); steps += 1; trace.append(step_digest(genv, ps) if CHECK_CONT else None)
                if dn: break
            rec.update(trunk_success_in_cap=ok_t, trunk_steps=steps, trunk_wall_s=round(time.time() - ts, 1), n_ck_candidates=len(cands),
                       snapshot_mb=round(cands[0]["snap"].nbytes / 2 ** 20, 2) if cands else None, snapshot_objs=cands[0]["snap"].n_objs if cands else None)
            sel = [cands[i] for i in GB.select_checkpoints(cands, maxck=MAXCK, adaptive=True, min_gap=MIN_GAP)]
            if ok_t and not keep_success_trunk(uid): rec["branch_skipped"] = "trunk_success"; sel = []
            if os.environ.get("SUP_RC_CHECK_ONLY") == "1": rec["branch_skipped"] = "check_only"
            del cands
            # ---------------- determinism check (optional)
            if CHECK_CONT and sel:
                dc = []
                for sv in sel:
                    mm = genv.env.sim.model._model; mchg = [nm for nm, v in sv["snap"].model.items() if not np.array_equal(getattr(mm, nm), v)]
                    rc_sim.restore(genv, sv["snap"]); rr = {}
                    for _ in range(3):   # render the same physical state 3 times: is the rendering itself deterministic?
                        ob = genv.env._get_observations(force_update=True)
                        for cam in ("robot0_agentview_left_image", "robot0_agentview_right_image", "robot0_eye_in_hand_image"):
                            rr.setdefault(cam, set()).add(zlib.crc32(np.ascontiguousarray(ob[cam]).tobytes()))
                    render_distinct = {cam.replace("_image", ""): len(v) for cam, v in rr.items()}
                    rc_sim.restore(genv, sv["snap"]); ps2 = sv["ps"].copy(); tr2 = sv["tr"].copy(); st2 = sv["step"]; mism = {"phys": [], "img": [], "state": []}
                    ok2 = False; nc = sv["n_calls"]; act_diff = []
                    while st2 < steps and not ok2:
                        if not ps2.plan:
                            ch = infer(ps2, instr, rc_sim.stream_seed(trunk_stream, nc)); nc += 1; ps2.plan.extend(ch)
                            if nc - 1 < len(trunk_chunks): act_diff.append(float(np.max(np.abs(ch - trunk_chunks[nc - 1]))))
                        _, ok2, _ = R.runner.step(ps2.plan.popleft(), ps2, tr2); st2 += 1
                        for kk, x, y in zip(("phys", "img", "state"), step_digest(genv, ps2), trace[st2 - 1]):
                            if x != y: mism[kk].append(st2)
                    rep = [infer(sv["ps"].copy(), instr, 12345) for _ in range(3)]   # same input and seed 3 times: is the server deterministic?
                    dc.append({"ck": sv["step"], "same_input_repeat_max_diff": float(max(np.max(np.abs(rep[0] - x)) for x in rep[1:])), "model_fields_changed_since_ck": mchg[:20], "render_repeat_distinct": render_distinct, "n_compared": st2 - sv["step"], "n_mismatch": {kk: len(v) for kk, v in mism.items()},
                               "first_mismatch": {kk: (v[0] if v else None) for kk, v in mism.items()}, "chunk_max_abs_diff": act_diff[:12],
                               "success_match": ok2 == ok_t, "steps_match": st2 == steps})
                rec["determinism_check"] = dc; print("DETERMINISM", json.dumps(dc), flush=True)
            if rec.get("branch_skipped") == "check_only": sel = []
            # ---------------- branches
            cnt = {"fb": 0}

            def prepare(sv):
                sv["imgs"] = save_imgs(imgroot, uid, sv["step"], sv["ps"].last)
                c, meta, info = RC.make_candidates_rc(a.cand_source, instr, sv["obs"], NR, NS, port=a.cand_port,
                                                      seed=zlib.crc32(("cand|%s|%d" % (uid, sv["step"])).encode()))
                cnt["fb"] += info.get("n_fallback", 0)
                cko = {"step": sv["step"], "trigger": sv["trigger"], "stalled": sv["stalled"], "obs": sv["obs"], "oracle": sv["oracle"],
                       "cands": {k2: c.get(k2, []) for k2 in ("rephrase", "subgoal")}, "cand_meta": meta, "cand_info": info, "imgs": sv["imgs"]}
                runs, skipped = GB.plan_arms(meta, ARMS, lambda nm: False)
                return cko, runs, skipped

            def execute(sv, run_, j):
                arm, cand, ai, csrc, _ = run_
                rc_sim.restore(genv, sv["snap"]); ps2 = sv["ps"].copy(); tr2 = sv["tr"].copy(); st2 = sv["step"]; end = min(cap, st2 + BRANCH_MAX) if BRANCH_MAX > 0 else cap
                stream = "%s/%d/%s/%d/%d" % (uid, sv["step"], arm, ai, j); tb = time.time()
                b = {"ck": sv["step"], "arm": arm, "cand": cand, "ci": ai, "j": j, "cand_source": csrc}
                if arm == "cont":
                    st2, ok, _ = vla_run(R, infer, ps2, tr2, instr, st2, end, stream)
                elif arm == "rephrase":
                    ps2.plan.clear(); st2, ok, _ = vla_run(R, infer, ps2, tr2, cand, st2, end, stream)
                elif arm == "subgoal":
                    ps2.plan.clear(); st2, ok, _ = vla_run(R, infer, ps2, tr2, cand, st2, min(end, st2 + SUBH), stream); b["switch_back_step"] = st2
                    if not ok and st2 < end: ps2.plan.clear(); st2, ok, _ = vla_run(R, infer, ps2, tr2, instr, st2, end, stream + "/back")
                elif arm == "retry":
                    st2, ok = R.runner.retry(ps2, tr2, st2, end, home); b["interv_end_step"] = st2
                    if BRANCH_MAX > 0: end = min(cap, end + (st2 - sv["step"]))   # with a window, retry gets the steps of its scripted motion in addition (same number of policy steps as the others)
                    if not ok and st2 < end: st2, ok, _ = vla_run(R, infer, ps2, tr2, instr, st2, end, stream)
                else: raise ValueError(arm)
                b.update(success=bool(ok), steps=st2, success_in_cap=bool(ok), window_end=end, window_truncated=bool(end < cap and not ok),
                         goal_frac=None, wall_s=round(time.time() - tb, 1))
                return b

            ck_out, branches, pinfo = GB.process_checkpoints(sel, prepare, execute, adaptive=True, k1=K1, abandon_n=ABANDON_N, kof=kof)
            rec.update(n_ck_selected=len(sel), n_topped_up=pinfo["n_topped_up"], abandoned_after_ck=pinfo["abandoned_after_ck"],
                       abandoned_ck_steps=pinfo["abandoned_ck_steps"], n_ck=len(ck_out), checkpoints=ck_out, branches=branches,
                       cand_fallback_count=cnt["fb"], n_skipped_branches=pinfo["n_skipped"])
        except Exception as error:  # noqa: BLE001
            import traceback
            rec.update(error=repr(error)[:300], tb=traceback.format_exc()[-1500:])
        finally:
            try: genv.close()
            except Exception: pass  # noqa: BLE001
        rec["wall_s"] = round(time.time() - t1, 1)
        with open(out, "a") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        summ = {x: rec.get(x) for x in ("id", "trunk_success_in_cap", "trunk_steps", "trunk_wall_s", "n_ck_candidates", "n_ck", "n_topped_up",
                                        "abandoned_after_ck", "branch_skipped", "cand_fallback_count", "snapshot_mb", "wall_s", "error")}
        bs = [b for b in rec.get("branches", []) if not b.get("skipped")]
        summ["branches"] = len(bs); summ["branch_steps"] = sum(b["steps"] - b["ck"] for b in bs); summ["branch_wall_s"] = round(sum(b["wall_s"] for b in bs), 1)
        print(json.dumps(summ, ensure_ascii=False), flush=True)
    print("WORKER_END", flush=True)


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make-jobs"); m.add_argument("--out", required=True); m.add_argument("--max-horizon", type=int, default=1500)
    m.add_argument("--seeds-per-task", type=int, default=3); m.add_argument("--trunks-per-seed", type=int, default=2)
    m.add_argument("--long-max-horizon", type=int, default=3000); m.add_argument("--long-frac", type=float, default=0.5)
    m.add_argument("--split", choices=["pretrain", "target"], default="pretrain")
    m.add_argument("--tasks", default="", help="only these tasks (comma separated; target50 is refused)")
    r = sp.add_parser("run"); r.add_argument("jobs"); r.add_argument("out")
    r.add_argument("--xr-port", type=int, default=int(os.environ.get("SUP_RC_XR_PORT", "10186")))
    r.add_argument("--cand-source", choices=["llm", "rule"], default=os.environ.get("SUP_CAND_SOURCE", "llm"))
    r.add_argument("--cand-port", type=int, default=int(os.environ.get("SUP_RC_CAND_PORT", "47821")))
    r.add_argument("--max-jobs", type=int, default=0, help="run only the first N jobs of this shard (for a short test)")
    r.add_argument("--done-glob", default="", help="glob of the jsonl files used to find finished ids (default: out_*.jsonl in the folder of the output file)")
    a = ap.parse_args()
    {"make-jobs": make_jobs, "run": run}[a.cmd](a)


if __name__ == "__main__":
    main()
