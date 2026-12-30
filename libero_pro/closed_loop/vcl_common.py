"""Simulator-side helpers of the LIBERO-PRO closed loop (imported by cl_vpg.py; numpy + PIL only, no model).
Everything that leaves the simulator process towards the supervisor / proposer / locator is built here:
  clean_obs()        progress counters + end-effector displacement (robot proprioception) + last gripper command.  No object or scene state.
  save_imgs()        the two camera images the policy itself receives at this step (obs["main_images"], obs["wrist_images"]), written as PNG.
  make_candidates()  rephrase / subgoal candidates from the clean proposer (vcl_serve.py mode "propose": instruction + progress text (+ images));
                     missing slots are filled by templates that use the instruction text only (sup_common.rule_candidates with an EMPTY object table).
  vpg_candidate()    camera pregrasp: pregrasp/vexec.decide (instruction + agentview RGB/depth + calibration + eef); listed only if a feasible target exists.
It also builds and compares the identity of a result record (code, weights, settings), which resume and compare rely on.
Never used here: object poses, object names, task-goal state or any other simulator-only information."""
import hashlib, json, os, re, time
import numpy as np
import sup_common as SC

CAMERA_ONLY = ["task instruction text", "policy camera images (main, wrist) as given to the policy", "agentview RGB + depth + camera calibration (pregrasp localisation only)",
               "end-effector position history (proprioception)", "last gripper command and open/close switch count", "step counters / step cap"]
OBS_KEYS = {"progress": ("step", "cap", "n_vla_calls", "eef_move_cm_30", "eef_move_cm_60", "n_gripper_switch"), "gripper": ("closed",)}


def clean_obs(step, cap, hist, n_calls, n_switch, gcmd):
    """Same numbers as the progress / gripper part of sim_ops.Scene.observe, computed from the eef history only."""
    mv = lambda d: round(100 * float(np.linalg.norm(hist[-1] - hist[max(0, len(hist) - 1 - d)])), 2) if len(hist) > 1 else 0.0
    return {"progress": {"step": int(step), "cap": int(cap), "n_vla_calls": int(n_calls), "eef_move_cm_30": mv(30), "eef_move_cm_60": mv(60), "n_gripper_switch": int(n_switch)},
            "gripper": {"closed": bool(gcmd > 0)}}


def check_obs(obs):
    """Whitelist (client and server both call it): raise on any key that is not progress / gripper state."""
    if set(obs) != set(OBS_KEYS): raise ValueError("obs keys %s not allowed" % sorted(obs))
    for k, ks in OBS_KEYS.items():
        if set(obs[k]) != set(ks): raise ValueError("obs[%s] keys %s not allowed" % (k, sorted(obs[k])))
    return obs


def img_dir(root, uid): return os.path.join(root, uid.replace("|", "_"))


def save_imgs(obs, root, uid, step):
    """Write ck<step>_main.png / ck<step>_wrist.png from the policy observation (same names as in data generation); returns {camera: path}."""
    from PIL import Image
    d = img_dir(root, uid); os.makedirs(d, exist_ok=True); paths = {}
    for key in ("main_images", "wrist_images"):
        p = os.path.join(d, "ck%03d_%s.png" % (step, key.split("_")[0])); Image.fromarray(np.asarray(obs[key])[0].astype(np.uint8)).save(p); paths[key.split("_")[0]] = p
    return paths


def make_candidates(instruction, obs, n_r, n_s, port, seed, imgs=None, n_samples=3, timeout=600.0):
    """(cands, meta, info) in the format of sup_common.make_candidates, but the request carries only instruction + clean obs + policy camera image paths."""
    check_obs(obs); lim = {"rephrase": n_r, "subgoal": n_s}; parts = []; info = {"requested": "llm", "n_fallback": 0, "proposer": "clean(instruction+progress%s)" % ("+images offered" if imgs else "")}
    q = {"mode": "propose", "instruction": instruction, "obs": obs, "imgs": imgs, "n_samples": n_samples, "seed": int(seed) % (2 ** 31 - 1)}
    try:
        rep = SC.ask_server(port, q, timeout=timeout); info["llm_latency_s"] = rep.get("latency_s"); info["llm_raw"] = [str(x)[:300] for x in (rep.get("raw") or [])][:n_samples]
        info["server_id"] = rep.get("server_id"); info["proposer_inputs"] = rep.get("inputs"); info["propose_prompt_sha"] = rep.get("prompt_sha")
        if rep.get("error"): info["llm_error"] = str(rep["error"])[:300]
        pr = rep.get("proposals")
        if pr: parts.append(("llm_clean", SC.parse_proposals(json.dumps({k: pr.get(k, []) for k in lim}), {}) or {}))
    except (OSError, ValueError) as e:
        info["llm_error"] = repr(e)[:300]
    parts.append(("rule_instruction_only", SC.rule_candidates(instruction, {}, [], n_r, n_s, 0)))     # empty object table: text templates only
    cands = {k: [] for k in lim}; meta = []
    for src, c in parts:
        for arm in lim:
            for x in c.get(arm, []):
                if len(cands[arm]) >= lim[arm] or x in cands[arm] or SC.norm_instruction(x) == SC.norm_instruction(instruction): continue
                meta.append({"arm": arm, "ci": len(cands[arm]), "text": x, "cand_source": src}); cands[arm].append(x)
                if src != "llm_clean": info["n_fallback"] += 1
    return cands, meta, info


class RenderGuard:
    """vexec.decide renders agentview at 768x768.  robosuite then enlarges the offscreen buffer (frees and rebuilds the render context and rewrites
    model.vis.global_.offwidth/offheight) and keeps it, so later policy images would be rendered through another buffer than in a run without the query.
    This guard puts the buffer size back after the localisation render and reports whether the MuJoCo integration state was touched (it must not be).
    VCL_RENDER_GUARD=0 switches the restore off (the report fields stay).  Only rendering configuration is read / written: no object state."""

    def __init__(self, sc, mjt):
        self.mujoco, self.m, self.d = mjt; self.ctx = getattr(sc.rs.sim, "_render_context_offscreen", None)
        self.g0 = (int(self.m.vis.global_.offwidth), int(self.m.vis.global_.offheight)); self.c0 = self.size(); self.s0 = self.state()

    def size(self): return None if self.ctx is None else (int(self.ctx.con.offWidth), int(self.ctx.con.offHeight))

    def state(self):
        spec = self.mujoco.mjtState.mjSTATE_INTEGRATION; st = np.zeros(self.mujoco.mj_stateSize(self.m, spec)); self.mujoco.mj_getState(self.m, self.d, st, spec); return st

    def restore(self):
        during = self.size(); out = {"buffer_before": self.c0, "buffer_during": during, "restored": False}
        if os.environ.get("VCL_RENDER_GUARD", "1") == "1" and self.ctx is not None and during != self.c0:
            self.ctx.update_offscreen_size(*self.c0); out["restored"] = True
        if os.environ.get("VCL_RENDER_GUARD", "1") == "1": self.m.vis.global_.offwidth, self.m.vis.global_.offheight = self.g0
        out["buffer_after"] = self.size(); out["sim_state_unchanged"] = bool(np.array_equal(self.s0, self.state())); return out


def vpg_candidate(VE, sc, mjt, instruction, root, uid, step, port, cands, meta, timeout=180.0, retry=None):
    """Ask the camera localiser; add {"action": "pregrasp", "object": phrase} to cands["vpregrasp"] only when a feasible target exists.
    Returns (vexec.decide record, earlier errors); target None = degraded, nothing listed.  retry = cl_vpg.call_with_retry bound to the localiser port: it waits for a
    dead / failing localiser and finally RAISES SupervisorUnavailable (the episode is voided and the worker stops), it never degrades to "no pregrasp line"."""
    path = os.path.join(img_dir(root, uid), "ck%03d_vpg.png" % step); v = None; g = RenderGuard(sc, mjt)
    try:
        def once():
            r = VE.decide(sc, mjt, instruction, path, port, timeout=timeout)
            if r.get("why") != "loc_server_error": return r, None, None
            return None, str(r.get("error")), err_kind(r.get("error"))
        v, errs = retry(once)
    finally: guard = g.restore()
    v["render_guard"] = guard
    v["listed"] = bool(v.get("target") is not None and v.get("phrase"))
    if v["listed"]:
        text = SC.action_text({"action": "pregrasp", "object": v["phrase"]})
        cands["vpregrasp"] = [text]; meta.append({"arm": "vpregrasp", "ci": 0, "text": text, "cand_source": "qwen_vision"})
    return v, errs


def vpg_chosen(act, vpg):
    """The chosen pregrasp is executable only if it is exactly the listed camera candidate."""
    return bool(vpg and vpg.get("listed") and act.get("object") == vpg.get("phrase"))


def check_args(a):
    """Options that the camera-only loop allows (called from cl_vpg.check_args); also fills in the fixed ones."""
    if os.environ.get("SUP_VPG_TEST_DROP_BOX"): raise SystemExit("REFUSE: SUP_VPG_TEST_DROP_BOX is set")
    if a.policy != "supervisor": return
    bad = [n for n, v in (("--cand-source must be llm", a.cand_source != "llm"), ("--goal-status", a.goal_status), ("--sup-mode must be score", a.sup_mode != "score"),
                          ("--no-menu", a.no_menu), ("--timing must be adaptive", a.timing != "adaptive")) if v]
    if bad: raise SystemExit("REFUSE: " + "; ".join(bad))
    import uni_gate_vpg as UG
    if not a.max_interventions: a.max_interventions = UG.MAX_I
    if a.max_interventions != UG.MAX_I or a.max_queries != UG.MAX_Q: raise SystemExit("REFUSE: the gate rule is --max-queries %d --max-interventions %d" % (UG.MAX_Q, UG.MAX_I))
    a.np = 0; a.pregrasp_menu = "camera"
    if not a.img_dir: a.img_dir = os.path.join(os.path.dirname(os.path.abspath(a.out)), "img")


def check_server(a, info):
    """Refuse a server that is not vcl_serve.py with this gate, or one started with the test-only score bonus (unless --allow-test-bonus)."""
    import uni_gate_vpg as UG
    if info.get("gate") != UG.VERSION or not info.get("vcl"): raise SystemExit("REFUSE: supervisor server is not vcl_serve.py with gate %s: %s" % (UG.VERSION, info))
    if not info.get("server_id") or not info.get("identity"): raise SystemExit("REFUSE: server reports no identity (old vcl_serve.py?)")
    if info.get("test_bonus") and not a.allow_test_bonus: raise SystemExit("REFUSE: server runs with VCL_TEST_BONUS=%s (tests only)" % info["test_bonus"])


# ================================================================ identity of a result record
H = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(H)      # P = libero_pro/ ; the file names below are relative to it
ENV_FILES = ("closed_loop/cl_vpg.py", "sup/sim_ops.py", "sup/sup_common.py", "branch/br_env.py", "third_party_COMMITS.txt")     # decide how an episode runs in BOTH arms
SUP_FILES = ("closed_loop/vcl_common.py", "closed_loop/uni_gate_vpg.py", "pregrasp/vexec.py", "pregrasp/vloc.py", "pregrasp/vserve.py")   # supervisor arm only, worker + localiser
SERVE_FILES = ("closed_loop/vcl_serve.py", "closed_loop/uni_gate_vpg.py", "closed_loop/vcl_common.py", "gate/strict_lp.py", "pairs/strict_lp_vpg.py",
               "pairs/vis_sup_lpv.py", "sup/sup_common.py", "sup/sup_tok.py", "sup/train_sup.py")                         # hashed by the server itself when it starts
SHOW = ("tau", "vis_mode", "vis_side", "propose_image", "score_mode", "adapter_sha256", "test_bonus")                                    # server fields checked (and named) one by one


def err_kind(e):
    return "unreachable" if re.match(r"^(ConnectionRefused|ConnectionReset|ConnectionAborted|BrokenPipe|TimeoutError|timeout|socket\.timeout|OSError|JSONDecodeError|no port)", str(e)) else "server_error"


def fsha(p):
    with open(p, "rb") as f: return hashlib.sha256(f.read()).hexdigest()


def code_sha(files): return {f: fsha(os.path.join(P, f)) for f in files}
def canon_sha(d): return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
def imgs_sha(imgs): return {k: fsha(p)[:16] for k, p in imgs.items()}


def build_identity(a, weights_sha, sup_info, loc_info):
    """Everything that can change an episode's result.  Ports, GPU numbers, host names and paths are left out on purpose."""
    d = {"variant": "vpg_cl", "policy": a.policy, "jobs_sha256": a.jobs_sha256, "vla_weights_sha256": weights_sha, "env_code": code_sha(ENV_FILES)}
    if a.policy != "none":
        si = sup_info["identity"]; mine = code_sha(SERVE_FILES)
        if si["code"] != mine: raise SystemExit("REFUSE: the running server was started from other code: %s" % [f for f in mine if si["code"].get(f) != mine[f]])
        d.update(sup_code=code_sha(SUP_FILES), server=si, localiser={"model": loc_info.get("model"), "prompt_version": loc_info.get("prompt_version")},
                 knobs={k: getattr(a, k) for k in ("ck", "timing", "min_left", "max_queries", "max_interventions", "subh", "predz", "nr", "ns", "cand_source", "sup_mode")})
        d["knobs"]["render_guard"] = os.environ.get("VCL_RENDER_GUARD", "1")
    return d


def flat_identity(d):
    """The keys resume / compare check (cl_vpg.ID_KEYS): the hash of everything + the fields people change, by name."""
    s = d.get("server") or {}; out = {"identity_sha256": canon_sha(d), "env_code_sha256": canon_sha(d["env_code"])}
    for k in SHOW: out["sup_" + k] = s.get(k) if s else "plain"
    out["sup_code_sha256"] = canon_sha([d["sup_code"], s["code"]]) if s else "plain"; return out


def refuse_mismatch(a):
    """Resume: a VALID record of this shard made under another identity -> stop (never mix, never silently rerun on top of it)."""
    bad = {src: {k: v for k, v in st.items() if k.startswith("mismatch:")} for src, st in a.skip_stats.items()}; bad = {k: v for k, v in bad.items() if v}
    if bad: raise SystemExit("RESUME_IDENTITY_MISMATCH %s: %s ; use a new run name" % (a.out, json.dumps(bad)))


def check_compare(B, O):
    """compare: one identity per arm, and the two arms share simulator code, policy weights and job table; otherwise refuse."""
    err = []; F = {}
    for name, D in (("base", B), ("ours", O)):
        if not D: err.append("%s: no valid record" % name); continue
        fl = [r.get("id_flat") or {} for r in D.values()]
        for f, r in zip(fl, D.values()):
            if not f or canon_sha(r.get("identity")) != f.get("identity_sha256"): err.append("%s: record %s has no (or an inconsistent) identity" % (name, r.get("id"))); break
        for k in sorted({k for f in fl for k in f}):
            v = {json.dumps(f.get(k)) for f in fl}
            if len(v) > 1: err.append("%s: mixed %s %s" % (name, k, sorted(x[:20] for x in v)))
        if any(f.get("sup_test_bonus") not in (None, "plain") for f in fl): err.append("%s: made with VCL_TEST_BONUS" % name)
        F[name] = next(iter(D.values())).get("identity") or {}
    if len(F) == 2:
        for k in ("env_code", "vla_weights_sha256", "jobs_sha256"):
            if F["base"].get(k) != F["ours"].get(k): err.append("base and ours differ in %s" % k)
    if err: raise SystemExit("COMPARE_REFUSED\n  " + "\n  ".join(err))
