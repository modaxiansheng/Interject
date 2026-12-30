"""Pure functions of the RoboTwin 2.0 supervisor pipeline (standard library only; importable from any python and testable on a CPU).

Contents:
  1. Task table, held-out tasks chosen by whole task families (hash of the name only, no result is read), range of the training seeds (< 100000).
  2. Checkpoint rule (unit: one action chunk = 50 steps), adaptive repeats, early abandoning. Same logic as the LIBERO-PRO branch generator
     (ck_trigger / select_checkpoints / split_rounds / k1_summary / need_topup / should_abandon / process_checkpoints / plan_arms);
     only the parameters are passed explicitly and the defaults follow RoboTwin's episode lengths.
  3. Supervisor observation -> text (policy observations only: instruction, proprioception, progress; no object pose, side or success value); whitelist and check.
  4. Candidate interventions: prompt and parser of the language-model proposer, rule templates that fill empty places, common entry make_candidates.
  5. Decision prompt of the supervisor (menu) and the action text.
  6. Noise keys of the policy (depend only on trunk, checkpoint, intervention, ci, j; not on whether a repeat was added later).
"""
import json
import re
import socket
import zlib

# ================================================================ 1. tasks, split, seeds
TASKS = ("adjust_bottle beat_block_hammer blocks_ranking_rgb blocks_ranking_size click_alarmclock click_bell dump_bin_bigbin grab_roller "
         "handover_block handover_mic hanging_mug lift_pot move_can_pot move_pillbottle_pad move_playingcard_away move_stapler_pad open_laptop "
         "open_microwave pick_diverse_bottles pick_dual_bottles place_a2b_left place_a2b_right place_bread_basket place_bread_skillet "
         "place_burger_fries place_can_basket place_cans_plasticbox place_container_plate place_dual_shoes place_empty_cup place_fan "
         "place_mouse_pad place_object_basket place_object_scale place_object_stand place_phone_stand place_shoe press_stapler "
         "put_bottles_dustbin put_object_cabinet rotate_qrcode scan_object shake_bottle shake_bottle_horizontally stack_blocks_three "
         "stack_blocks_two stack_bowls_three stack_bowls_two stamp_seal turn_switch").split()
# tasks that mirror each other or differ only in the number of objects form one family; a family is held out as a whole (otherwise place_a2b_left could be in training and place_a2b_right in the test, and "unseen task" would be wrong)
FAMILIES = {"place_a2b": ("place_a2b_left", "place_a2b_right"), "shake_bottle": ("shake_bottle", "shake_bottle_horizontally"),
            "stack_blocks": ("stack_blocks_two", "stack_blocks_three"), "stack_bowls": ("stack_bowls_two", "stack_bowls_three"),
            "blocks_ranking": ("blocks_ranking_rgb", "blocks_ranking_size"), "handover": ("handover_block", "handover_mic"),
            "pick_bottles": ("pick_diverse_bottles", "pick_dual_bottles")}
HOLDOUT_SALT = "rt_holdout_v1"
N_HOLDOUT = 10
EVAL_SEED0 = 100000          # first seed of the official evaluation (--seed 0 -> 100000*(1+0)); supervisor training data never uses a seed >= this value
TRAIN_SEED0 = 50000          # first seed of the training trunks: away from the small seeds (from 0) of the official demonstrations and from the evaluation seeds
CONFIGS = {"clean": "demo_clean", "rand": "demo_randomized"}
CHUNK = 50                   # LingBot-VLA returns 50 action steps per inference and the official loop executes the whole chunk


def family_of(task):
    for f, ts in FAMILIES.items():
        if task in ts: return f
    return task


def holdout_tasks(n=N_HOLDOUT, salt=HOLDOUT_SALT, tasks=TASKS):
    """Families sorted by the hash of their name are added as a whole to the held-out set until there are exactly n tasks (a family that does not fit is skipped). No result is read."""
    fams = {}
    for t in tasks: fams.setdefault(family_of(t), []).append(t)
    out = []
    for f in sorted(fams, key=lambda f: (zlib.crc32(("%s|%s" % (salt, f)).encode()), f)):
        if len(out) + len(fams[f]) <= n: out += fams[f]
        if len(out) == n: break
    return sorted(out)


def split_of(task, holdout=None):
    return "test_unseen" if task in (holdout or holdout_tasks()) else "train"


def check_train_seed(seed):
    if not (0 <= int(seed) < EVAL_SEED0): raise ValueError("training data must use seeds < %d, got %s" % (EVAL_SEED0, seed))
    return int(seed)


# ================================================================ 2. checkpoints and adaptive repeats (logic of the LIBERO-PRO branch generator, parameters explicit)
CK_GRID = 100      # distance of the grid checkpoints (steps) = 2 action chunks
CK_MIN = 100       # no checkpoint before step 100 (the first two chunks mostly approach the object and carry little information; LIBERO has "none at step 0")
MIN_LEFT = 100     # no checkpoint within 100 steps (2 chunks) of the step limit
MAXCK = 3
MIN_GAP = 100
K1 = 2
K_MAIN = 4
K_OTHER = 2
ABANDON_N = 2
STALL_CM = 1.5     # stalled: in the last chunk both end effectors moved less than 1.5 cm (net) and no gripper opened or closed


def k_of(arm, ci, k_main=K_MAIN, k_other=K_OTHER):
    return k_main if arm in ("cont", "retry") or ci == 0 else k_other


def ck_trigger(step, stalled, cap, grid=CK_GRID, ck_min=CK_MIN, min_left=MIN_LEFT):
    """Is a chunk boundary (step is a multiple of 50) a checkpoint candidate? Returns grid / stall / None."""
    if step < ck_min or cap - step < min_left: return None
    if step % grid == 0: return "grid"
    return "stall" if stalled else None


def _spread(m, n):
    if n <= 0 or m <= 0: return []
    if n >= m: return list(range(m))
    if n == 1: return [0]
    return sorted(set(int(round(i * (m - 1) / (n - 1))) for i in range(n)))


def select_checkpoints(cands, maxck=MAXCK, min_gap=MIN_GAP):
    """Stall candidates first (evenly spaced in order if there are more than places); remaining places are filled evenly from the grid candidates at least min_gap away from the chosen ones. Returns sorted indices."""
    stall = [i for i, c in enumerate(cands) if c.get("trigger") == "stall" or c.get("stalled")]
    pick = [stall[j] for j in _spread(len(stall), maxck)]
    if len(pick) < maxck:
        rest = [i for i in range(len(cands)) if i not in stall and all(abs(cands[i]["step"] - cands[q]["step"]) >= min_gap for q in pick)]
        pick += [rest[j] for j in _spread(len(rest), maxck - len(pick))]
    return sorted(pick)


def split_rounds(runs, k1=K1, kof=k_of):
    first = []; top = []
    for r in runs:
        k = kof(r[0], r[2]); n1 = min(k1, k)
        first += [(r, j) for j in range(n1)]; top += [(r, j) for j in range(n1, k)]
    return first, top


def k1_summary(results):
    by = {}
    for arm, ci, ok in results: by.setdefault(arm if arm in ("cont", "retry") else "%s#%d" % (arm, ci), []).append(bool(ok))
    rates = {k: sum(v) / len(v) for k, v in by.items()}; vals = set(rates.values()); n = sum(len(v) for v in by.values())
    return {"rates": {k: round(v, 3) for k, v in rates.items()}, "n": n, "uniform": len(vals) <= 1,
            "all_fail": bool(by) and vals == {0.0}, "all_success": bool(by) and vals == {1.0}}


def need_topup(summary):
    return not summary["uniform"]


def should_abandon(all_fail_flags, n=ABANDON_N):
    return n > 0 and len(all_fail_flags) >= n and all(all_fail_flags[:n])


def process_checkpoints(cks, prepare, execute, k1=K1, abandon_n=ABANDON_N, kof=k_of):
    """Same as the adaptive branch of the LIBERO-PRO generator's process_checkpoints (no simulator here, the callbacks run it). Returns (ck_out, branches, info)."""
    ck_out = []; branches = []; flags = []; info = {"n_topped_up": 0, "abandoned_after_ck": None, "abandoned_ck_steps": [], "n_skipped": 0}
    for i, sv in enumerate(cks):
        if should_abandon(flags, abandon_n):
            info["abandoned_after_ck"] = cks[i - 1]["step"]; info["abandoned_ck_steps"] = [x["step"] for x in cks[i:]]; break
        cko, runs, skipped = prepare(sv); ck_out.append(cko)
        for x in skipped: branches.append(dict(x, ck=sv["step"])); info["n_skipped"] += 1
        first, top = split_rounds(runs, k1, kof); r1 = []
        for run, j in first:
            b = execute(sv, run, j); branches.append(b); r1.append((run[0], run[2], b["success_in_cap"]))
        summ = k1_summary(r1); cko["k1"] = summ; cko["topped_up"] = bool(top) and need_topup(summ); flags.append(summ["all_fail"])
        if cko["topped_up"]:
            info["n_topped_up"] += 1
            for run, j in top: branches.append(execute(sv, run, j))
    return ck_out, branches, info


def plan_arms(meta, arms, has_obj):
    """runs = [(arm, cand, ci, cand_source, obj)]; a pregrasp whose object is not in the table of graspable scene objects is recorded as skipped (not run)."""
    runs = []; skipped = []
    for arm in arms:
        if arm in ("cont", "retry"): runs.append((arm, None, 0, "fixed", None)); continue
        for m in meta:
            if m["arm"] != arm: continue
            if arm == "pregrasp" and not has_obj(m.get("obj")):
                skipped.append({"arm": arm, "cand": m["text"], "ci": m["ci"], "cand_source": m["cand_source"], "obj": m.get("obj"),
                                "skipped": "pregrasp_object_unresolved"}); continue
            runs.append((arm, m["text"], m["ci"], m["cand_source"], m.get("obj")))
    return runs, skipped


def stalled(motion_cm, grip_changed):
    """motion_cm = {"left": net end-effector motion of the last chunk in cm, "right": ...}; grip_changed = did a gripper open or close in the last chunk."""
    return all(v is not None and v < STALL_CM for v in motion_cm.values()) and not grip_changed


# ================================================================ 6. noise keys of the policy
def trunk_noise_key(uid): return "trunk|%s" % uid


def branch_noise_key(uid, ck, arm, ci, j): return "%s/%d/%s/%d/%d" % (uid, ck, arm, ci, j)


def cl_noise_key(task, cfg, seed): return "cl|%s|%s|%d" % (task, cfg, seed)


def noise_seed(key, idx):
    """The server calls torch.manual_seed(noise_seed(key, idx)) before every get_action; idx = number of the inference in this segment (counted from the segment's idx0)."""
    return (zlib.crc32(("%s#%d" % (key, idx)).encode()) * 2654435761 + idx) % (2 ** 31 - 1)


def uid_of(task, cfg, seed): return "%s|%s|%d" % (task, cfg, seed)


# ================================================================ 3. observation -> text (policy observations only)
POLICY_OBS_FIELDS = ["task instruction", "proprioception: joint positions, gripper openings, end-effector poses of both arms (the policy's state input)",
                     "progress counters (step, step limit, number of policy calls, end-effector motion over the last chunks, gripper toggles)",
                     "camera images (head + two wrist cameras) saved at checkpoints for a vision-capable supervisor"]
NOT_IN_SUPERVISOR_OBS = ["object poses", "success / goal predicates", "planner / expert results", "task-internal variables"]


# only these fields may be in the supervisor observation that is sent to a language-model server or written to a training sample (whitelist); object poses, the side of an object, success predicates and other privileged information are never allowed.
ALLOWED_OBS_KEYS = ("progress", "arms")
ALLOWED_PROGRESS_KEYS = ("step", "cap", "n_calls")
ALLOWED_ARM_KEYS = ("gripper", "eef", "eef_quat", "joints", "move_cm_1", "move_cm_2", "n_toggle")
FORBIDDEN_OBS_KEYS = ("objects", "object_side", "object_side0", "object_pose", "object_poses", "sides", "objs", "fp", "success", "info")
ALLOWED_PROPOSE_KEYS = ("mode", "instruction", "obs", "objects", "n_samples", "seed", "temperature", "top_p", "max_new", "kinds")
ALLOWED_DECIDE_KEYS = ("mode", "instruction", "obs", "cands", "allowed")


def supervisor_view(obs):
    """Keeps only the whitelisted fields (policy observation: progress + proprioception of both arms). Other keys are dropped without an error; check_supervisor_obs is the check."""
    p = obs.get("progress") or {}; arms = obs.get("arms") or {}
    return {"progress": {k: p[k] for k in ALLOWED_PROGRESS_KEYS if k in p},
            "arms": {s: {k: (arms.get(s) or {})[k] for k in ALLOWED_ARM_KEYS if k in (arms.get(s) or {})} for s in ("left", "right")}}


def check_supervisor_obs(obs):
    """Raises if the supervisor observation has a field outside the whitelist (called by data generation, closed loop and the pair builder, so that privileged information cannot reach the menu or the training data)."""
    extra = set(obs) - set(ALLOWED_OBS_KEYS)
    extra |= {"progress." + k for k in set(obs.get("progress") or {}) - set(ALLOWED_PROGRESS_KEYS)}
    for s, a in (obs.get("arms") or {}).items():
        if s not in ("left", "right"): extra.add("arms." + s)
        extra |= {"arms.%s.%s" % (s, k) for k in set(a or {}) - set(ALLOWED_ARM_KEYS)}
    if extra: raise ValueError("the supervisor observation has fields outside the whitelist (possibly privileged information): %s" % sorted(extra))
    return obs


def _cm3(v): return "(%s)" % ", ".join("%+d" % round(100 * float(x)) for x in v[:3])


def _grip(v):
    if v is None: return "unknown"
    return ("open" if v > 0.6 else "closed" if v < 0.2 else "half-open") + " (%.2f)" % float(v)


def state_text(obs):
    p = obs.get("progress") or {}
    lines = ["Progress: step %d of %d (%d%%), %d policy calls so far." % (p.get("step", 0), p.get("cap", 0),
                                                                          round(100 * p.get("step", 0) / max(1, p.get("cap", 1))), p.get("n_calls", 0))]
    for side in ("left", "right"):
        a = (obs.get("arms") or {}).get(side) or {}
        m1 = a.get("move_cm_1"); m2 = a.get("move_cm_2")
        lines.append("%s arm: gripper %s; end-effector at %s cm; moved %s cm in the last 50 steps and %s cm in the last 100 steps; gripper toggled %d times." % (
            side.capitalize(), _grip(a.get("gripper")), _cm3(a.get("eef") or [0, 0, 0]),
            "?" if m1 is None else "%.1f" % m1, "?" if m2 is None else "%.1f" % m2, a.get("n_toggle", 0)))
    return "\n".join(lines)


# ================================================================ 4. candidate interventions
ACTION_TYPES = ("continue", "retry", "rephrase", "subgoal", "pregrasp")
CAND_SOURCES = ("llm", "rule")
PROMPT_VERSION = "rt_sup_prompt_v2"   # v2: privileged fields such as the side of an object were removed from menu and observation; a subgoal has two options, left and right arm
# synonyms replace only the verb at the start of the sentence (whole word), to avoid replacements such as "use -> with" that break a sentence (an older version produced "With the ... hammer to hammer the block.")
_SYN = [("pick up", "grab"), ("grab", "pick up"), ("put", "place"), ("place", "put"), ("move", "shift"), ("lift", "raise"),
        ("press", "push down"), ("open", "pull open"), ("stack", "pile"), ("click", "press"), ("take", "pick up")]


def norm_instruction(s):
    s = re.sub(r"\s+", " ", str(s).strip()).rstrip(".")
    return s[:1].upper() + s[1:] + "." if s else s


def ok_text(s):
    s = str(s).strip()
    return 2 <= len(s.split()) <= 30 and "_" not in s and all(32 <= ord(c) < 127 for c in s)


def obj_display(name):
    return re.sub(r"\d+$", "", str(name)).replace("_", " ").strip() or str(name)


def resolve_object(text, objects):
    """Text -> key of a graspable scene object (objects = {key: display name}). An exact match comes first, otherwise a unique containment match."""
    t = re.sub(r"[^a-z0-9 ]", " ", str(text).lower()).strip(); t = re.sub(r"^(the|a|an) ", "", t)
    if not t: return None
    ex = [k for k, d in objects.items() if d.lower() == t or k.lower() == t]
    if len(ex) == 1: return ex[0]
    inc = [k for k, d in objects.items() if d.lower() in t or t in d.lower()]
    return inc[0] if len(inc) == 1 else None


def mentioned_objects(instruction, objects):
    """Keys of the objects named in the instruction, in the order of their first occurrence (reads only the instruction text; "Use the hammer to hammer the block" -> hammer first)."""
    ins = " " + re.sub(r"[^a-z0-9 ]", " ", str(instruction).lower()) + " "
    out = []
    for k, d in objects.items():
        words = [w for w in d.lower().split() if len(w) > 2]
        pos = [p for w in words for p in (ins.find(" %s " % w), ins.find(" %ss " % w)) if p >= 0]
        if pos: out.append((min(pos), k))
    return [k for _, k in sorted(out, key=lambda x: x[0])]


_ARM_RE = re.compile(r"\b(left|right) (arm|hand|gripper)s?\b", re.I)


def arms_in_instruction(instruction):
    """Arms named explicitly in the instruction (e.g. "use the left arm"); [] if none is named. Reads only the instruction text."""
    return sorted({m.group(1).lower() for m in _ARM_RE.finditer(str(instruction))})


def rephrase_rule(instruction, n_r=2):
    ins = norm_instruction(instruction); low = ins[:1].lower() + ins[1:]; body = low.rstrip(".")
    out = []
    m = re.match(r"^use (.+?) to (.+)$", body)
    if m:   # “Use X to Y.” → “Y using X.”
        out.append(norm_instruction("%s using %s" % (m.group(2), m.group(1))))
    for a, b in _SYN:
        if re.match(r"^%s\b" % re.escape(a), body):
            x = norm_instruction(b + body[len(a):])
            if x != ins and x not in out: out.append(x)
    for pre in ("Carefully ", "Please "):
        if len(out) >= n_r: break
        x = norm_instruction(pre + low)
        if x not in out: out.append(x)
    return [x for x in out if x != ins][:n_r]


def rule_candidates(instruction, objects, n_r=2, n_s=2, n_p=2):
    """Rule templates: only the instruction text and the names of graspable objects (public names of the task definition; no pose, no side).
    Arm of a subgoal: the arm named in the instruction; if none is named, both left and right are offered for the same object (the supervisor chooses in the menu). It is never derived from the object position."""
    reph = rephrase_rule(instruction, n_r)
    ment = mentioned_objects(instruction, objects); order = ment + [k for k in objects if k not in ment]
    named = arms_in_instruction(instruction); sub = []
    for k in order:
        sides = named if named else ["left", "right"]
        for side in sides:
            x = norm_instruction("Grab the %s with the %s arm" % (objects[k], side))
            if x not in sub: sub.append(x)
            if len(sub) >= n_s: break
        if len(sub) >= n_s: break
    pg = order[:n_p]
    return {"rephrase": reph[:n_r], "subgoal": sub[:n_s], "pregrasp": [objects[k] for k in pg],
            "_why_pregrasp": {objects[k]: ("mentioned" if k in ment else "other") for k in pg}}


# intervention arms: main method = the strict set of four (the supervisor sees policy observations only and the executor uses no object pose); the set of five with pregrasp is an additional arm.
STRICT_ARMS = ("cont", "retry", "rephrase", "subgoal")
ALL_ARMS = ("cont", "retry", "rephrase", "subgoal", "pregrasp")
DEFAULT_ARMS = ",".join(STRICT_ARMS)   # default of closed_loop_rt / build_pairs_rt

PROPOSE_SYSTEM = ("You help supervise a vision-language-action policy that controls a two-arm (bimanual) robot doing a tabletop task from a short English "
                  "instruction. Using only the instruction and the robot's own state, propose interventions that could help the policy finish the task: "
                  "rephrase = rewritten full-task instructions in simple imperative English; "
                  "subgoal = short instructions for the immediate next step (you may say which arm to use); "
                  "pregrasp = objects (copy a name exactly from the list) that a scripted motion should move a gripper in front of before handing control back. "
                  "Answer with one line of JSON only: {\"rephrase\": [...], \"subgoal\": [...], \"pregrasp\": [...]}.")


# candidate prompt for the strict set of four: pregrasp is not mentioned (no unused object candidate is generated, some tokens less); the object names are still given (a subgoal needs the name).
PROPOSE_SYSTEM_STRICT = ("You help supervise a vision-language-action policy that controls a two-arm (bimanual) robot doing a tabletop task from a short English "
                         "instruction. Using only the instruction and the robot's own state, propose interventions that could help the policy finish the task: "
                         "rephrase = rewritten full-task instructions in simple imperative English; "
                         "subgoal = short instructions for the immediate next step (you may say which arm to use). "
                         "Answer with one line of JSON only: {\"rephrase\": [...], \"subgoal\": [...]}.")


def objects_line(objects, pregrasp=True):
    if not pregrasp: return "Objects in this task: " + ("; ".join(objects.values()) if objects else "(none)") + "."
    return "Objects a pregrasp motion can target: " + ("; ".join(objects.values()) if objects else "(none)") + "."


def objects_dict(objects):
    """The object table may be {key: display name} or a list of display names (only the list of display names is sent to a language-model server)."""
    if isinstance(objects, dict): return dict(objects)
    return {str(x): str(x) for x in (objects or [])}


def build_propose_messages(instruction, obs, objects, kinds=None):
    """kinds = types of candidates to propose (None = all three, the exact prompt of the first version); without pregrasp the prompt of the strict set of four is used."""
    obs = check_supervisor_obs(supervisor_view(obs)); pg = kinds is None or "pregrasp" in kinds
    u = ['Task instruction given to the policy: "%s"' % instruction, objects_line(objects_dict(objects), pg), state_text(obs), "Proposals (JSON):"]
    return [{"role": "system", "content": PROPOSE_SYSTEM if pg else PROPOSE_SYSTEM_STRICT}, {"role": "user", "content": "\n".join(u)}]


def parse_proposals(text, objects):
    text = re.sub(r"<think>.*?</think>", "", str(text), flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S); a = None
    if m:
        for cand in (m.group(0), re.sub(r"\}[^}]*$", "}", m.group(0))):
            try: a = json.loads(cand); break
            except ValueError: continue
    if not isinstance(a, dict): return None
    out = {"rephrase": [], "subgoal": [], "pregrasp": []}
    for k in ("rephrase", "subgoal"):
        v = a.get(k) or []; v = [v] if isinstance(v, str) else v
        for s in v if isinstance(v, list) else []:
            if isinstance(s, str) and ok_text(s):
                s = norm_instruction(s)
                if s not in out[k]: out[k].append(s)
    v = a.get("pregrasp") or []; v = [v] if isinstance(v, str) else v
    for s in v if isinstance(v, list) else []:
        b = resolve_object(s, objects) if isinstance(s, str) else None
        if b is not None and objects[b] not in out["pregrasp"]: out["pregrasp"].append(objects[b])
    return out


def ask_server(port, payload, timeout=120.0):
    with socket.create_connection(("127.0.0.1", int(port)), timeout=timeout) as s:
        s.settimeout(timeout); s.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode()); buf = b""
        while not buf.endswith(b"\n"):
            c = s.recv(65536)
            if not c: break
            buf += c
    return json.loads(buf.decode())


def propose_payload(instruction, obs, objects, n_samples=3, seed=0, kinds=None):
    """Request to the candidate server (propose): only the instruction, the whitelisted observation and the display names; kinds (optional) = types of candidates to propose (strict set of four: without pregrasp)."""
    q = {"mode": "propose", "instruction": str(instruction), "obs": check_supervisor_obs(supervisor_view(obs)),
         "objects": [str(x) for x in objects_dict(objects).values()], "n_samples": int(n_samples), "seed": int(seed) % (2 ** 31 - 1)}
    if kinds is not None: q["kinds"] = [k for k in ("rephrase", "subgoal", "pregrasp") if k in kinds]
    assert set(q) <= set(ALLOWED_PROPOSE_KEYS)
    return q


def decide_payload(mode, instruction, obs, cands, allowed=None):
    """Request to the supervisor server (score / generate): only the instruction, the whitelisted observation, the candidate menu and the allowed intervention types."""
    q = {"mode": mode, "instruction": str(instruction), "obs": check_supervisor_obs(supervisor_view(obs)),
         "cands": {k: list(v) for k, v in (cands or {}).items() if k in ("rephrase", "subgoal", "pregrasp")}}
    if allowed is not None: q["allowed"] = [a for a in ACTION_TYPES if a in allowed]
    assert set(q) <= set(ALLOWED_DECIDE_KEYS)
    return q


def make_candidates(source, instruction, obs, objects, n_r=2, n_s=2, n_p=2, port=None, seed=0, n_samples=3, timeout=600.0, sender=None):
    """Returns (cands, meta, info), same meaning as sup_common.make_candidates; a pregrasp in meta also has obj (key of the graspable object).
    objects = {key: display name} (names of the task definition, no pose); obs may only have whitelisted fields (check_supervisor_obs).
    sender: for tests, replaces ask_server, so that a test can check what would be sent."""
    if source not in CAND_SOURCES: raise ValueError("cand source %r" % source)
    check_supervisor_obs(obs); objects = objects_dict(objects)
    lim = {"rephrase": n_r, "subgoal": n_s, "pregrasp": n_p}; parts = []; info = {"requested": source, "n_fallback": 0}
    if source == "llm" and any(lim.values()):
        if port or sender:
            # without pregrasp candidates (strict set of four) the server is told to propose only rephrase / subgoal; with them the request is exactly that of the first version
            q = propose_payload(instruction, obs, objects, n_samples, seed, kinds=None if n_p else [k for k in ("rephrase", "subgoal") if lim[k]])
            try:
                rep = (sender or ask_server)(port, q, timeout=timeout); info["llm_latency_s"] = rep.get("latency_s")
                info["llm_raw"] = [str(x)[:300] for x in (rep.get("raw") or [])][:n_samples]
                if rep.get("error"): info["llm_error"] = str(rep["error"])[:300]
                pr = rep.get("proposals")
                if pr: parts.append(("llm", parse_proposals(json.dumps(pr), objects) or {}))
            except (OSError, ValueError) as e:
                info["llm_error"] = repr(e)[:300]
        else:
            info["llm_error"] = "no port"
    parts.append(("rule", rule_candidates(instruction, objects, n_r, n_s, n_p)))
    cands = {k: [] for k in lim}; meta = []
    for src, c in parts:
        for arm in ("rephrase", "subgoal", "pregrasp"):
            for x in c.get(arm, []):
                if len(cands[arm]) >= lim[arm] or x in cands[arm] or (arm != "pregrasp" and norm_instruction(x) == norm_instruction(instruction)): continue
                m = {"arm": arm, "ci": len(cands[arm]), "text": x, "cand_source": src}
                if arm == "pregrasp":
                    m["obj"] = resolve_object(x, objects)
                    if src == "rule": m["why"] = (c.get("_why_pregrasp") or {}).get(x)
                cands[arm].append(x); meta.append(m)
                if src == "rule" and source == "llm": info["n_fallback"] += 1
    pg = [m for m in meta if m["arm"] == "pregrasp"]
    info["n_pregrasp"] = len(pg); info["n_pregrasp_rule"] = sum(m["cand_source"] == "rule" for m in pg)
    return cands, meta, info


# ================================================================ 5. decision prompt and action text
SYSTEM = ("You supervise a vision-language-action policy that controls a two-arm (bimanual) robot doing a tabletop task. "
          "At this checkpoint choose ONE action from the menu: continue (let the policy keep going), retry (open both grippers, "
          "move both arms back to their start pose, then let the policy restart with the original instruction), rephrase (give the policy "
          "a rewritten full-task instruction), subgoal (give a short instruction for the next step for 100 steps, then switch back), "
          "pregrasp (a scripted motion moves a gripper in front of the named object, then the policy continues). "
          "Answer with the chosen menu line exactly.")


def action_dict(arm, cand=None, side=None):
    if arm in ("cont", "continue"): return {"action": "continue"}
    if arm == "retry": return {"action": "retry"}
    if arm in ("rephrase", "subgoal"): return {"action": arm, "instruction": cand}
    if arm == "pregrasp": return {"action": "pregrasp", "object": cand}
    raise ValueError(arm)


def action_text(a): return json.dumps(a, ensure_ascii=False)


ARM_OF_ACTION = {"continue": "cont", "retry": "retry", "rephrase": "rephrase", "subgoal": "subgoal", "pregrasp": "pregrasp"}
ACTION_OF_ARM = {v: k for k, v in ARM_OF_ACTION.items()}


def allowed_actions(arms):
    """--arms (subset of cont,retry,rephrase,subgoal,pregrasp) -> action types allowed in the menu; continue is always allowed."""
    out = {"continue"} | {ACTION_OF_ARM[a] for a in arms if a in ACTION_OF_ARM}
    return [a for a in ACTION_TYPES if a in out]


def menu_lines(cands, allowed=None):
    al = set(allowed) if allowed is not None else set(ACTION_TYPES)
    out = [action_text(action_dict("continue"))]
    if "retry" in al: out.append(action_text(action_dict("retry")))
    for arm in ("rephrase", "subgoal", "pregrasp"):
        if arm not in al: continue
        for x in cands.get(arm) or []: out.append(action_text(action_dict(arm, x)))
    return out


def parse_action(text):
    m = re.search(r"\{.*?\}", str(text), flags=re.S)
    if not m: return None
    try: a = json.loads(m.group(0))
    except ValueError: return None
    if not isinstance(a, dict) or a.get("action") not in ACTION_TYPES: return None
    if a["action"] in ("rephrase", "subgoal") and not (isinstance(a.get("instruction"), str) and ok_text(a["instruction"])): return None
    if a["action"] == "pregrasp" and not isinstance(a.get("object"), str): return None
    return a


def build_messages(instruction, obs, cands=None, menu=True, allowed=None):
    obs = check_supervisor_obs(supervisor_view(obs))
    u = ['Task instruction given to the policy: "%s"' % instruction, state_text(obs)]
    if menu:
        u.append("Menu:"); u += menu_lines(cands or {}, allowed)
    u.append("Your choice:")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(u)}]


def action_to_run(a, meta, objects=None):
    """Action given by the supervisor -> (arm, cand, ci, cand_source, obj). Text outside the menu is accepted (ci=-1, source free; pregrasp is looked up in objects)."""
    arm = {"continue": "cont"}.get(a["action"], a["action"])
    if arm in ("cont", "retry"): return (arm, None, 0, "fixed", None)
    key = a.get("instruction") if arm != "pregrasp" else a.get("object")
    for m in meta:
        if m["arm"] == arm and m["text"] == key: return (arm, m["text"], m["ci"], m["cand_source"], m.get("obj"))
    return (arm, key, -1, "free", resolve_object(key, objects or {}) if arm == "pregrasp" else None)


if __name__ == "__main__":   # small tool: python3 rt_common.py holdout | holdout-specs <card,card...> [clean,rand] | train
    import sys as _s
    cmd = _s.argv[1] if len(_s.argv) > 1 else "holdout"
    if cmd == "holdout": print(" ".join(holdout_tasks()))
    elif cmd == "train": print(" ".join(t for t in TASKS if t not in holdout_tasks()))
    elif cmd == "holdout-specs":
        cards = _s.argv[2].split(","); cfgs = (_s.argv[3] if len(_s.argv) > 3 else "clean,rand").split(","); i = 0; out = []
        for c in cfgs:
            for t in holdout_tasks(): out.append("%s:%s:%s" % (cards[i % len(cards)], t, c)); i += 1
        print(" ".join(out))
    else: raise SystemExit("unknown %s" % cmd)
