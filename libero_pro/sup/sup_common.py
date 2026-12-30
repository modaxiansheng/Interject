"""Shared part of the supervisor (Qwen3.5-4B), used by branch collection, pair building, training, scoring and closed-loop evaluation,
so that the prompt seen in training and the prompt seen online are identical character by character.
Standard library only (no numpy / torch / transformers), so both the simulator environment and the training environment can import it.
Contents:
  * BDDL name -> plain English name (nice); display names of the scene objects (objects with the same name are told apart by position,
    and a display name can be mapped back to one object);
  * candidate interventions (rephrase / subgoal / pregrasp object) from three sources; every candidate stores its cand_source:
      llm          default: sampled from the base Qwen3.5-4B (infer_sup.py server on 127.0.0.1, mode=propose);
                   input = the given (possibly perturbed) instruction + scene object names + state description, never the BDDL goal;
      rule         fallback when the server is not available: templates that use only the instruction text and the object names;
      bddl_oracle  upper-bound ablation only (--cand-source bddl_oracle): generated from the BDDL goal predicates.
                   On the lan / task perturbations of LIBERO-PRO this hands the true task to the policy (a leak), so it is off by default;
  * checkpoint observation obs (dict) -> text (state_text); whether the BDDL goal holds is not included unless goal_status=True (ablation);
  * canonical text of an action (the output format of the supervisor), its parser, and the prompt (messages);
  * a minimal client of the inference server on 127.0.0.1; a check of which GPUs this process uses (own_gpu_use, same as in evaluate_policy.py);
  * a check of the pi0.5 weights (verify_weights: sha256 of model.safetensors against the official record, cached; called when branch
    collection and the closed loop start).
"""
import fcntl, glob, hashlib, json, os, re, socket, subprocess, time

PROMPT_VERSION = "sup_prompt_v2"   # v2: no goal status by default, objects by display name, pregrasp uses display names, candidates do not come from the BDDL goal
ACTION_TYPES = ("continue", "retry", "rephrase", "subgoal", "pregrasp")
CAND_SOURCES = ("llm", "rule", "bddl_oracle")
# privileged state information taken from the simulator (object positions etc.); written to the output metadata
PRIVILEGED_STATE = ["scene object list (names from the BDDL objects / fixtures sections, not the goal)",
                    "object positions relative to gripper, distance, lift (simulator)", "holding (position check in simulator)",
                    "gripper width (simulator)", "end-effector position (simulator)"]

# ---------------------------------------------------------------- names
_OBJ = {  # everyday names of common objects, as LIBERO instructions use them; other names are split at underscores
    "akita_black_bowl": "black bowl", "bigger_akita_black_bowl": "bigger black bowl", "black_bowl": "black bowl",
    "glazed_rim_porcelain_ramekin": "ramekin", "porcelain_mug": "white mug", "white_yellow_mug": "white and yellow mug",
    "red_coffee_mug": "red mug", "chefmate_8_frypan": "frying pan", "flat_stove": "stove", "yellow_stove": "yellow stove",
    "wooden_cabinet": "wooden cabinet", "white_cabinet": "white cabinet", "yellow_cabinet": "yellow cabinet",
    "desk_caddy": "desk caddy", "new_salad_dressing": "salad dressing", "wine_rack": "wine rack", "brown_rack": "brown rack",
}
_SIDE = {"top_side": "top of the {o}", "cook_region": "{o}", "heating_region": "{o}", "contain_region": "{o}",
         "back_contain_region": "back compartment of the {o}", "front_contain_region": "front compartment of the {o}",
         "top_region": "top drawer of the {o}", "middle_region": "middle drawer of the {o}", "bottom_region": "bottom drawer of the {o}"}
_TABLES = ("main_table", "living_room_table", "kitchen_table", "study_table", "coffee_table", "floor", "table")


def obj_name(base):
    base = re.sub(r"_\d+$", "", base)
    return _OBJ.get(base, base.replace("_", " "))


def nice(name):
    """BDDL entity name -> plain name, e.g. akita_black_bowl_1 -> black bowl; wooden_cabinet_1_top_region -> top drawer of the wooden cabinet."""
    n = str(name)
    for t in _TABLES:   # table regions: main_table_stove_front_region -> front of the stove
        m = re.match(r"^%s_(.+)_(front|back|left|right)_region$" % t, n)
        if m: return "%s side of the %s" % (m.group(2), obj_name(m.group(1))) if m.group(2) in ("left", "right") else "%s of the %s" % (m.group(2), obj_name(m.group(1)))
    m = re.match(r"^(.*?)_(\d+)_(\w+)$", n)
    if m and (m.group(3) in _SIDE or m.group(3).endswith(("_region", "_side"))):
        o = obj_name(m.group(1)); return _SIDE.get(m.group(3), "{o} (" + m.group(3).replace("_", " ") + ")").format(o=o)
    return obj_name(n)


def is_region(name):
    return bool(re.search(r"_(region|side)$", str(name)))


def is_table(name):
    n = str(name); return n in _TABLES or n.endswith("_table") or n.startswith("floor")


def owner(name):
    """Entity that a region belongs to (wooden_cabinet_1_top_region -> wooden_cabinet_1); a name that is not a region is returned unchanged."""
    m = re.match(r"^(.*?_\d+)_\w+_(region|side)$", str(name)) or re.match(r"^(.*?_\d+)_(top_side)$", str(name))
    return m.group(1) if m else str(name)


def display_names(names, pos=None):
    """Scene objects (BDDL entity names) -> display names {bddl: display}, all different, so that the name written by the supervisor can be mapped back to one object.
    When a plain name occurs more than once, objects are told apart by their position at the start of the episode (world frame; the robot base is on the
    -x side and faces +x; larger y = left of the robot; this is the robot's view, not checked against left / right in the main camera image):
      2 objects: left / right if they are at least 3 cm apart in y, otherwise near / far (near = smaller x);
      3 or more: numbered by y from left to right, "black bowl #1 from left";
      position missing: numbered in name order, "black bowl #1"."""
    pos = pos or {}; groups = {}
    for n in names: groups.setdefault(nice(n), []).append(n)
    out = {}
    for base, ns in groups.items():
        if len(ns) == 1: out[ns[0]] = base; continue
        ps = [pos.get(n) for n in ns]
        if any(p is None for p in ps):
            for i, n in enumerate(sorted(ns)): out[n] = "%s #%d" % (base, i + 1)
            continue
        if len(ns) == 2:
            a, b = ns; pa, pb = pos[a], pos[b]
            if abs(pa[1] - pb[1]) >= 0.03:
                l, r = (a, b) if pa[1] > pb[1] else (b, a); out[l] = "left " + base; out[r] = "right " + base
            else:
                nr, fr = (a, b) if pa[0] < pb[0] else (b, a); out[nr] = "near " + base; out[fr] = "far " + base
            continue
        for i, n in enumerate(sorted(ns, key=lambda n: (-pos[n][1], n))): out[n] = "%s #%d from left" % (base, i + 1)
    seen = {}
    for n in names:   # fallback that guarantees unique names
        d = out[n]
        if d in seen: seen[d] += 1; out[n] = "%s (%d)" % (d, seen[d])
        else: seen[d] = 1
    return out


def _norm(s):
    s = str(s).lower().strip().strip(".").strip()
    s = re.sub(r"^the\s+", "", s); return re.sub(r"\s+", " ", s)


def resolve_object(text, dmap):
    """Object name written by the supervisor -> BDDL entity name (dmap = {bddl: display}). Exact match (ignoring case and a leading "the"), then a unique containment match; None if ambiguous or not found."""
    t = _norm(text)
    if not t: return None
    ex = [b for b, d in dmap.items() if _norm(d) == t]
    if len(ex) == 1: return ex[0]
    if ex: return None
    inc = [b for b, d in dmap.items() if t in _norm(d) or _norm(d) in t]
    if len(inc) == 1: return inc[0]
    if len(inc) > 1:   # e.g. "left black bowl please": take the longest match if it is unique
        best = max(len(_norm(dmap[b])) for b in inc); inc = [b for b in inc if len(_norm(dmap[b])) == best]
        if len(inc) == 1 and _norm(dmap[inc[0]]) in t: return inc[0]
    return None


# ---------------------------------------------------------------- candidates from BDDL goal predicates (upper-bound ablation bddl_oracle only)
def pred_text(p, style=0):
    """One goal predicate as an instruction (style 0 / 1 = two wordings). p = ['on', a, b] / ['open', x] ..."""
    op = str(p[0]).lower(); a = nice(p[1]) if len(p) > 1 else ""; b = nice(p[2]) if len(p) > 2 else ""
    if op == "on": return ("put the %s on the %s" if style == 0 else "pick up the %s and place it on the %s") % (a, b)
    if op == "in": return ("put the %s in the %s" if style == 0 else "pick up the %s and place it into the %s") % (a, b)
    if op == "open": return ("open the %s" if style == 0 else "pull open the %s") % a
    if op == "close": return ("close the %s" if style == 0 else "push the %s closed") % a
    if op == "turnon": return ("turn on the %s" if style == 0 else "switch on the %s") % a
    if op == "turnoff": return ("turn off the %s" if style == 0 else "switch off the %s") % a
    return " ".join([op] + [nice(x) for x in p[1:]])


def pred_state(p):
    """One goal predicate worded as a state (goal list in the state description, only for the --goal-status ablation)."""
    op = str(p[0]).lower(); a = nice(p[1]) if len(p) > 1 else ""; b = nice(p[2]) if len(p) > 2 else ""
    return {"on": "%s is on the %s" % (a, b), "in": "%s is in the %s" % (a, b), "open": "%s is open" % a, "close": "%s is closed" % a,
            "turnon": "%s is turned on" % a, "turnoff": "%s is turned off" % a}.get(op, pred_text(p, 0))


def oracle_candidates(goal, sat=None, max_rephrase=2, max_subgoal=2, max_pregrasp=1):
    """[Upper-bound ablation, not used by default] Template candidates from the BDDL goal predicates. goal: list of predicates; sat: same length, whether each holds now.
    Returns {"rephrase": [...], "subgoal": [...], "pregrasp": [BDDL object names...]}."""
    goal = [list(g) for g in goal]; sat = list(sat) if sat is not None else [False] * len(goal)
    todo = [g for g, s in zip(goal, sat) if not s] or goal
    reph = []
    for st in (0, 1):
        t = " and ".join(pred_text(g, st) for g in goal)
        if t not in reph: reph.append(t)
    sub = []
    first = todo[0]
    if str(first[0]).lower() in ("on", "in") and len(first) > 2:
        sub.append("pick up the %s" % nice(first[1]))
    elif str(first[0]).lower() in ("open", "close") and "drawer" in nice(first[1]):
        sub.append("reach for the handle of the %s" % nice(first[1]))
    sub.append(pred_text(first, 0))
    if len(todo) > 1: sub.append(pred_text(todo[1], 0))
    sub = [s for i, s in enumerate(sub) if s not in sub[:i] and (len(goal) > 1 or s not in reph[:1] or s.startswith("pick up"))]
    pg = []
    for g in todo:
        if str(g[0]).lower() in ("on", "in") and len(g) > 2 and not is_region(g[1]) and g[1] not in pg: pg.append(g[1])
    return {"rephrase": reph[:max_rephrase], "subgoal": sub[:max_subgoal], "pregrasp": pg[:max_pregrasp]}


candidates = oracle_candidates   # old name, kept for compatibility; use make_candidates


# ---------------------------------------------------------------- candidates from rule templates (instruction text + object names only)
_VERBS = ("pick", "put", "place", "open", "close", "turn", "switch", "push", "pull", "stack", "move", "grab", "lift", "take", "slide", "set", "insert")
_SYN = [("pick up ", "grab "), ("put ", "place "), ("place ", "put "), ("open ", "pull open "), ("close ", "shut "),
        ("turn on ", "switch on "), ("turn off ", "switch off "), ("switch on ", "turn on "), ("switch off ", "turn off "),
        ("push ", "press "), ("stack ", "put "), ("pick ", "grab "), ("take ", "pick up "), ("move ", "put ")]


def norm_instruction(s):
    s = str(s).strip().lower().rstrip(".").strip(); return re.sub(r"\s+", " ", s)


def mentioned(instruction, dmap, only=None):
    """Scene objects (BDDL names) mentioned in the instruction, in order of appearance. The full plain name is tried first, then its head word (last word, e.g. bowl);
    at the same position a full match comes before a head-word match."""
    ins = " " + re.sub(r"[^a-z0-9 ]", " ", norm_instruction(instruction)) + " "; hits = []
    for b, d in dmap.items():
        if only is not None and b not in only: continue
        base = nice(b); i = ins.find(" " + base + " "); kind = 0
        if i < 0:
            head = base.split()[-1]; i = ins.find(" " + head + " "); kind = 1
            if i < 0: continue
            i = i - len(base) + len(head)   # move the position of the head word back to roughly the start of the phrase, so that it compares with full matches
        hits.append((i, kind, d, b))
    return [b for _, _, _, b in sorted(hits)]


def _clauses(ins):
    """Split a multi-step instruction into clauses, only if every part starts with a verb (so that "between the plate and the ramekin" is not split)."""
    parts = [p.strip(" ,") for p in re.split(r",? and then |, then | then |,? and ", ins)]
    if len(parts) < 2 or any(not p or p.split()[0] not in _VERBS for p in parts): return []
    return parts


_DIRW = {"left": "left", "right": "right", "near": "near", "far": "far", "front": "near", "back": "far"}


# words that may not stand between a direction word and the object name (they mean that another phrase lies in between)
_DIR_STOP = frozenset(("the", "a", "an", "on", "in", "at", "to", "of", "onto", "into", "from", "with", "by", "next", "and", "then", "it", "its", "that", "which",
                       "is", "between", "behind", "under", "over", "near", "beside", "top", "side", "left", "right", "front", "back", "far") + _VERBS)
# words that may directly follow "X on the left" (function words etc., not the start of another noun phrase)
_DIR_TAIL_OK = frozenset(("and", "then", "of", "side", "to", "onto", "into", "on", "in", "at", "from", "with", "by", "next", "it", "that", "which", "is",
                          "while", "before", "after", "but", "so", "hand") + _VERBS)


def direction_picks(ins, base, members, dmap):
    """Objects that share a plain name (base; members = BDDL names): pick those that the direction words of the instruction refer to.
    Returns BDDL names in the order of the direction words (may be empty).
    Patterns: "left / right / near / far / front / back + (up to 3 modifiers) + object name or head word", and "object name or head word + on / at / to / in + the + direction".
    A direction word belongs only to the noun phrase next to it:
      - direction before the object: only modifiers may stand in between, no article / preposition / conjunction / verb (_DIR_STOP);
        in "put the left plate on the bowl", left belongs to plate, not to bowl;
      - "X on the left" followed by another noun phrase ("put X on the left Y"): the direction belongs to Y;
        it belongs to X only before the end, punctuation or a function word (_DIR_TAIL_OK: and, of, side, then, ...).
    Direction words map to display names (left / right, near / far; front -> near, back -> far); with three or more objects left -> "#1 from left", right -> the last one.
    Note: left / right in display names is the robot's view (world y) and was not checked against the main camera; if the instruction means the camera view, the choice may be reversed."""
    head = base.split()[-1]; nm = r"(?:%s|%s)" % (re.escape(base), re.escape(head)); hits = []
    for m in re.finditer(r"\b(left|right|near|far|front|back)\s+((?:\w+\s+){0,3}?)%s\b" % nm, ins):
        if any(w in _DIR_STOP for w in m.group(2).split()): continue   # an article / preposition / verb in between: the direction word belongs to the previous noun phrase
        hits.append((m.start(), m.group(1)))
    for m in re.finditer(r"\b%s\s+(?:on|at|to|in)\s+the\s+(left|right|near|far|front|back)\b" % nm, ins):
        nxt = re.match(r"[\s]*([a-z0-9]+)?", ins[m.end():]).group(1); punct = re.match(r"\s*[,.;]", ins[m.end():])
        if nxt is not None and not punct and nxt not in _DIR_TAIL_OK: continue   # "X on the left Y": the direction word belongs to Y
        hits.append((m.start(), m.group(1)))
    out = []
    for _, w in sorted(hits):
        w2 = _DIRW[w]; pick = [b for b in members if dmap.get(b, "").startswith(w2 + " ")]
        if not pick and w2 in ("left", "right"):
            ranked = sorted((b for b in members if re.search(r"#\d+ from left", dmap.get(b, ""))), key=lambda b: int(re.search(r"#(\d+)", dmap[b]).group(1)))
            if ranked: pick = [ranked[0] if w2 == "left" else ranked[-1]]
        for b in pick:
            if b not in out: out.append(b)
    return out


def rule_pregrasp(instruction, dmap, movable, n=2, objects=None):
    """Rule-based pregrasp objects (instruction text, display names and object positions only, never the BDDL goal).
    Returns [(BDDL name, reason)], at most n, all different, all movable.
    Priority: movable objects mentioned in the instruction, in order; if several share a name (two black bowls), the one named by a direction word (mentioned_direction),
    or all of them if there is no direction word (same_name_no_direction); then the ones the direction word did not pick (same_name_sibling);
    then the other movable objects, nearest to the gripper first (objects = obs["objects"]; by display name if there is no position; other_nearest)."""
    ins = norm_instruction(instruction); mset = set(movable); mov = [b for b in dmap if b in mset]
    groups = {}
    for b in mov: groups.setdefault(nice(b), []).append(b)
    out = []; why = {}

    def add(b, r):
        if b not in why: out.append(b); why[b] = r
    done_groups = []
    for b in mentioned(ins, dmap, only=mset):
        g = nice(b); mem = groups.get(g, [b])
        if len(mem) == 1: add(b, "mentioned"); continue
        if g in done_groups: continue
        done_groups.append(g); picks = direction_picks(ins, g, mem, dmap)
        if picks:
            for p in picks: add(p, "mentioned_direction")
        else:
            for p in sorted(mem, key=lambda x: dmap[x]): add(p, "same_name_no_direction")
    for g in done_groups:
        for p in sorted(groups[g], key=lambda x: dmap[x]): add(p, "same_name_sibling")
    objects = objects or {}
    rest = sorted((b for b in mov if b not in why), key=lambda b: ((objects.get(b) or {}).get("dist", 9.0), dmap[b]))
    for b in rest: add(b, "other_nearest")
    return [(b, why[b]) for b in out[:n]]


def rule_candidates(instruction, dmap, movable, max_rephrase=2, max_subgoal=2, max_pregrasp=2, objects=None):
    """Rule-based candidates: only the (possibly perturbed) instruction and the display names of the scene objects (plus gripper distances to fill up pregrasp), never the BDDL goal.
    dmap = {bddl: display}; movable = BDDL names of movable objects (objects section, not fixtures). pregrasp holds display names (see rule_pregrasp);
    "_why_pregrasp" gives the reason for each of them (not shown in the prompt)."""
    ins = norm_instruction(instruction); mov = set(movable)
    ms = mentioned(ins, dmap, only=mov); mf = mentioned(ins, dmap, only=set(dmap) - mov)
    reph = []
    for a, b in _SYN:
        if ins.startswith(a): reph.append(b + ins[len(a):]); break
    if ms or mf:
        names = [dmap[x] for x in (ms + mf)[:2]]
        reph.append("first find the %s, then %s" % (" and the ".join(names), ins))
    else:
        reph.append("carefully " + ins)
    sub = []
    if ms: sub.append("pick up the %s" % dmap[ms[0]])
    sub += _clauses(ins)
    if re.search(r"\b(open|close|shut|pull|push)\b", ins) and re.search(r"\b(drawer|door|layer|cabinet|microwave)\b", ins):
        m = re.search(r"\b(top|middle|bottom|upper|lower)\s+(drawer|layer)\b", ins)
        sub.append("reach for the handle of the %s" % (m.group(0) if m else ("door" if "door" in ins or "microwave" in ins else "drawer")))
    if ms: sub.append("move the gripper above the %s" % dmap[ms[0]])
    sub = [s for i, s in enumerate(sub) if s not in sub[:i] and s != ins]
    reph = [s for i, s in enumerate(reph) if s not in reph[:i] and s != ins]
    pg = rule_pregrasp(ins, dmap, movable, max_pregrasp, objects)
    return {"rephrase": reph[:max_rephrase], "subgoal": sub[:max_subgoal], "pregrasp": [dmap[b] for b, _ in pg],
            "_why_pregrasp": {dmap[b]: r for b, r in pg}}


# ---------------------------------------------------------------- candidates proposed by the LLM (sampled from the base model): prompt and parser
PROPOSE_SYSTEM = ("You help supervise a vision-language-action robot policy that executes tabletop manipulation tasks from short English instructions. "
                  "The task instruction may be paraphrased or unusual. Using only the instruction, the list of objects in the scene and the current state, "
                  "propose interventions that could help the policy finish the task: "
                  "rephrase = rewritten full-task instructions in simple imperative English (like 'put the black bowl on the plate'); "
                  "subgoal = short instructions for the immediate next step; "
                  "pregrasp = objects (copy the name exactly from the object list) the gripper should move above before handing control back. "
                  "Answer with one line of JSON only: {\"rephrase\": [...], \"subgoal\": [...], \"pregrasp\": [...]}.")


def scene_line(obs):
    sc = obs.get("scene") or {}; names = list((sc.get("names") or {}).values())
    return "Objects in the scene: " + ("; ".join(names) if names else "(unknown)") + "."


def build_propose_messages(instruction, obs, goal_status=False, oracle=None):
    u = ['Task instruction given to the policy: "%s"' % instruction, scene_line(obs), state_text(obs, goal_status=goal_status, oracle=oracle),
         "Proposals (JSON):"]
    return [{"role": "system", "content": PROPOSE_SYSTEM}, {"role": "user", "content": "\n".join(u)}]


def _ok_text(s):
    s = str(s).strip()
    return 2 <= len(s.split()) <= 25 and "_" not in s and all(32 <= ord(c) < 127 for c in s)


def parse_proposals(text, dmap):
    """Take the JSON object from the model output and check it: instructions must be plain ASCII with 2 to 25 words; pregrasp must map to a scene object (its display name is returned). None if parsing fails."""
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
            if isinstance(s, str) and _ok_text(s):
                s = norm_instruction(s)
                if s not in out[k]: out[k].append(s)
    v = a.get("pregrasp") or []; v = [v] if isinstance(v, str) else v
    for s in v if isinstance(v, list) else []:
        b = resolve_object(s, dmap) if isinstance(s, str) else None
        if b is not None and dmap[b] not in out["pregrasp"]: out["pregrasp"].append(dmap[b])
    return out


# ---------------------------------------------------------------- candidates: single entry point
def make_candidates(source, instruction, obs, n_r=2, n_s=2, n_p=2, port=None, goal_status=False, oracle=None, seed=0,
                    n_samples=3, timeout=600.0):
    """Candidate interventions at a checkpoint. Returns (cands, meta, info):
      cands = {"rephrase": [...], "subgoal": [...], "pregrasp": [display names...]} (the menu in the prompt);
      meta  = [{"arm", "ci", "text", "cand_source", "obj" (pregrasp only: BDDL name)}], one entry per candidate;
      info  = {"requested", "llm_error", "llm_latency_s", "llm_raw", "n_fallback", "n_pregrasp", "n_pregrasp_rule", "pregrasp_rule_frac"};
              n_fallback = number of slots filled by rule templates when source=llm; n_pregrasp_rule / pregrasp_rule_frac = number / share of pregrasp candidates from rules.
    n_p=2 by default (two different movable objects; objects proposed by the LLM that cannot be moved are dropped and counted in n_pregrasp_llm_nonmovable_dropped; see rule_pregrasp for the filling).
    source=llm: ask the infer_sup server on 127.0.0.1:port (mode=propose); empty slots are filled by rule templates (cand_source=rule);
    source=rule: templates only. Neither reads oracle (the BDDL goal), unless goal_status=True (ablation): then the LLM prompt contains the goal status and the source is llm_goalstatus.
    source=bddl_oracle: upper-bound ablation, from oracle["goal"] / oracle["goal_sat"]."""
    if source not in CAND_SOURCES: raise ValueError("cand source %r" % source)
    dmap = (obs.get("scene") or {}).get("names") or {}; movable = (obs.get("scene") or {}).get("movable") or []
    lim = {"rephrase": n_r, "subgoal": n_s, "pregrasp": n_p}; parts = []; info = {"requested": source, "n_fallback": 0}
    if source == "bddl_oracle":
        if not oracle or not oracle.get("goal"): raise ValueError("bddl_oracle needs oracle={'goal', 'goal_sat'}")
        c = oracle_candidates(oracle["goal"], oracle.get("goal_sat"), n_r, n_s, n_p)
        c["pregrasp"] = [dmap.get(x, nice(x)) for x in c["pregrasp"]]
        parts.append(("bddl_oracle", c))
    else:
        if source == "llm":
            if port:
                q = {"mode": "propose", "instruction": instruction, "obs": obs, "n_samples": n_samples, "seed": int(seed) % (2 ** 31 - 1),
                     "goal_status": bool(goal_status), "oracle": oracle if goal_status else None}
                try:
                    rep = ask_server(port, q, timeout=timeout); info["llm_latency_s"] = rep.get("latency_s"); info["llm_raw"] = [str(x)[:300] for x in (rep.get("raw") or [])][:n_samples]
                    if rep.get("error"): info["llm_error"] = str(rep["error"])[:300]
                    pr = rep.get("proposals")
                    if pr:   # checked again by the client, in case the server runs another version
                        pr = parse_proposals(json.dumps(pr), dmap) or {}
                        parts.append(("llm_goalstatus" if goal_status else "llm", pr))
                except (OSError, ValueError) as e:
                    info["llm_error"] = repr(e)[:300]
            else:
                info["llm_error"] = "no port"
        parts.append(("rule", rule_candidates(instruction, dmap, movable, n_r, n_s, n_p, objects=obs.get("objects"))))
    cands = {k: [] for k in lim}; meta = []
    for src, c in parts:
        for arm in ("rephrase", "subgoal", "pregrasp"):
            for x in c.get(arm, []):
                if len(cands[arm]) >= lim[arm] or x in cands[arm] or (arm != "pregrasp" and norm_instruction(x) == norm_instruction(instruction)): continue
                if arm == "pregrasp" and src.startswith("llm") and movable and resolve_object(x, dmap) not in movable:   # only movable objects
                    info["n_pregrasp_llm_nonmovable_dropped"] = info.get("n_pregrasp_llm_nonmovable_dropped", 0) + 1; continue
                m = {"arm": arm, "ci": len(cands[arm]), "text": x, "cand_source": src}
                if arm == "pregrasp":
                    m["obj"] = resolve_object(x, dmap)
                    if src == "rule": m["why"] = (c.get("_why_pregrasp") or {}).get(x)
                cands[arm].append(x); meta.append(m)
                if src == "rule" and source == "llm": info["n_fallback"] += 1
    pg = [m for m in meta if m["arm"] == "pregrasp"]
    info["n_pregrasp"] = len(pg); info["n_pregrasp_rule"] = sum(m["cand_source"] == "rule" for m in pg)
    info["pregrasp_rule_frac"] = round(info["n_pregrasp_rule"] / len(pg), 4) if pg else None
    return cands, meta, info


def pregrasp_menu_all(cands, meta, obs):
    """For score mode in the closed loop: list a pregrasp for every movable object (display names, already unique through display_names).
    Existing pregrasp candidates keep their order and source; new ones get cand_source=all_movable. Returns new (cands, meta); the input is not changed."""
    sc = obs.get("scene") or {}; dmap = sc.get("names") or {}
    c2 = {k: list(v) for k, v in cands.items()}; c2.setdefault("pregrasp", []); m2 = [dict(x) for x in meta]
    for b in sc.get("movable") or []:
        d = dmap.get(b)
        if d is None or d in c2["pregrasp"]: continue
        m2.append({"arm": "pregrasp", "ci": len(c2["pregrasp"]), "text": d, "cand_source": "all_movable", "obj": b}); c2["pregrasp"].append(d)
    return c2, m2


# ---------------------------------------------------------------- action text (output of the supervisor)
def action_dict(arm, cand=None):
    if arm in ("cont", "continue"): return {"action": "continue"}
    if arm == "retry": return {"action": "retry"}
    if arm == "rephrase": return {"action": "rephrase", "instruction": cand}
    if arm == "subgoal": return {"action": "subgoal", "instruction": cand}
    if arm == "pregrasp":   # candidates are display names; old v1 data has BDDL names (with _number), which are converted
        return {"action": "pregrasp", "object": nice(cand) if re.search(r"_\d+$", str(cand)) else cand}
    raise ValueError(arm)


def action_text(a):
    """Canonical output: one line of JSON with a fixed key order."""
    keys = ["action"] + [k for k in ("instruction", "object") if k in a]
    return json.dumps({k: a[k] for k in keys}, ensure_ascii=False)


def parse_action(text):
    """Take the first JSON object from the model output and check it; None on failure (the closed loop then continues and records it)."""
    text = re.sub(r"<think>.*?</think>", "", str(text), flags=re.S)
    m = re.search(r"\{.*?\}", text, flags=re.S)
    if not m: return None
    try: a = json.loads(m.group(0))
    except ValueError: return None
    if not isinstance(a, dict) or a.get("action") not in ACTION_TYPES: return None
    if a["action"] in ("rephrase", "subgoal") and not str(a.get("instruction", "")).strip(): return None
    if a["action"] == "pregrasp" and not str(a.get("object", "")).strip(): return None
    return a


# ---------------------------------------------------------------- state as text
def _cm(v): return "(%s)" % ", ".join("%+d" % round(100 * x) for x in v)


def state_text(obs, goal_status=False, oracle=None):
    """Checkpoint observation -> English state description (read by the LLM). obs comes from sim_ops.Scene.observe().
    goal_status=False (default): the prompt does not say whether the goal conditions hold; that comes from the BDDL goal (privileged, and on lan / task cells it leaks the task). Ablation only.
    With goal_status=True the goal and its status come from oracle={"goal","goal_sat"}, or from obs in the old format."""
    L = []
    pr = obs["progress"]; dmap = (obs.get("scene") or {}).get("names") or {}
    dn = lambda n: dmap.get(n) or nice(n)
    L.append("Progress: step %d of %d (%d%% of the time budget used), %d policy chunks executed." % (
        pr["step"], pr["cap"], round(100.0 * pr["step"] / max(1, pr["cap"])), pr["n_vla_calls"]))
    mv = pr.get("eef_move_cm_30"); mv60 = pr.get("eef_move_cm_60")
    if mv is not None:
        L.append("Gripper moved %.1f cm in the last 30 steps and %.1f cm in the last 60 steps%s." % (
            mv, mv60 if mv60 is not None else mv, " (looks stalled)" if mv < 2.0 and pr["step"] >= 30 else ""))
    if obs.get("gripper"):   # the old record format does not have these fields
        L.append("Gripper is %s; open/close switches so far: %d." % ("closed" if obs["gripper"]["closed"] else "open", pr.get("n_gripper_switch", 0)))
        held = obs.get("holding")
        L.append("Holding: %s." % (dn(held) if held else "nothing (by position check)"))
    if obs.get("eef") and not obs.get("objects"):
        L.append("Gripper position (cm): %s." % _cm(obs["eef"]))
    if goal_status:
        g = (oracle or {}).get("goal") or obs.get("goal"); s = (oracle or {}).get("goal_sat") if oracle else obs.get("goal_sat")
        if g: L.append("Goal conditions: " + "; ".join("[%s] %s" % ("x" if x else " ", pred_state(gg)) for gg, x in zip(g, s or [False] * len(g))))
    objs = obs.get("objects") or {}
    if objs:
        L.append("Objects (offset from gripper in cm as dx, dy, dz; lift = height change since episode start):")
        for name in sorted(objs, key=lambda n: objs[n].get("dist", 9)):
            o = objs[name]
            L.append("  - %s: offset %s, distance %d cm, lift %+d cm" % (dn(name), _cm(o["rel"]), round(100 * o["dist"]), round(100 * o.get("lift", 0.0))))
    return "\n".join(L)


SYSTEM = ("You supervise a vision-language-action robot policy that is executing a tabletop manipulation task. "
          "At this checkpoint decide whether to intervene and how. Options: "
          "continue (let the policy keep going); retry (open the gripper, lift, move back to the start pose, then restart the policy with the original instruction); "
          "rephrase (restart the policy with a rewritten full-task instruction); "
          "subgoal (give the policy a short instruction for the next step for a while, then switch back to the original instruction); "
          "pregrasp (move the gripper above one of the listed objects with the gripper open, then hand control back to the policy; copy the object name exactly as listed). "
          "Answer with one line of JSON only, e.g. {\"action\": \"continue\"} or {\"action\": \"subgoal\", \"instruction\": \"pick up the black bowl\"}.")


def menu_lines(cands):
    L = ['{"action": "continue"}', '{"action": "retry"}']
    L += [action_text(action_dict("rephrase", c)) for c in cands.get("rephrase", [])]
    L += [action_text(action_dict("subgoal", c)) for c in cands.get("subgoal", [])]
    L += [action_text(action_dict("pregrasp", c)) for c in cands.get("pregrasp", [])]
    return L


def build_messages(instruction, obs, cands=None, menu=True, goal_status=False, oracle=None):
    """Input of the supervisor (chat messages). menu=True lists the candidate actions; menu=False gives only the state and the model writes the instruction / picks the object itself.
    goal_status is False by default (see state_text)."""
    u = ['Task instruction given to the policy: "%s"' % instruction]
    if (obs.get("scene") or {}).get("names"): u.append(scene_line(obs))
    u.append(state_text(obs, goal_status=goal_status, oracle=oracle))
    if menu and cands is not None:
        u.append("Candidate decisions (you may also write your own instruction):")
        u += ["  " + l for l in menu_lines(cands)]
    u.append("Your decision:")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(u)}]


# ---------------------------------------------------------------- client of the inference server (127.0.0.1 only)
def ask_server(port, payload, timeout=120.0):
    """Send one request to the local infer_sup.py --port server and return its JSON reply.
    payload: {"mode": "score"|"generate", "instruction", "obs", "cands", ...} or {"mode": "propose", ...} or {"mode": "ping"}."""
    with socket.create_connection(("127.0.0.1", int(port)), timeout=timeout) as s:
        s.settimeout(timeout)
        s.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode())
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk: break
            buf += chunk
    return json.loads(buf.decode())


# ---------------------------------------------------------------- which GPUs this process uses (same as own_gpu_use in evaluate_policy.py)
def own_gpu_use():
    """GPUs on which this process and its children appear, {gpu_index: [pid, ...]} (nvidia-smi pmon, rendering processes included), and an error text."""
    me = os.getpid(); kids = {me}
    try:
        out = subprocess.run(["ps", "-eo", "pid=,ppid="], capture_output=True, text=True, timeout=20).stdout
        rel = [tuple(map(int, l.split())) for l in out.splitlines() if l.strip()]
        grew = True
        while grew:
            grew = False
            for pid, ppid in rel:
                if ppid in kids and pid not in kids: kids.add(pid); grew = True
        out = subprocess.run(["nvidia-smi", "pmon", "-c", "1"], capture_output=True, text=True, timeout=30, check=True).stdout
    except Exception as e:  # noqa: BLE001
        return None, repr(e)
    use = {}
    for l in out.splitlines():
        f = l.split()
        if len(f) >= 3 and f[0].isdigit() and f[1].isdigit() and int(f[1]) in kids: use.setdefault(int(f[0]), []).append(int(f[1]))
    return use, None


def gpu_guard(gpu, stage):
    """This process (with its children) may appear only on physical GPU gpu; otherwise exit with WRONG_GPU."""
    use, err = own_gpu_use()
    print("gpu use by this worker (%s):" % stage, use, err, flush=True)
    if not use or set(use) != {int(gpu)}: raise SystemExit("WRONG_GPU: this process appears on GPUs %s (%s), it should use only %d; exit" % (use, stage, int(gpu)))


# ---------------------------------------------------------------- check of the pi0.5 weights (at the start of branch collection and closed loop)
OFFICIAL_SHA_PREFIX = "21b8711787c4a758"   # sha256 prefix of the official pi05_libero weights; only used to notice a wrong record file, the full value is read from the record
ROOT = os.environ.get("INTERJECT_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNS = os.environ.get("INTERJECT_RUNS") or os.path.join(ROOT, "runs")
SHA_CACHE_DIR = os.environ.get("SUP_SHA_CACHE_DIR") or os.path.join(RUNS, "sha256_cache")   # SUP_SHA_CACHE_DIR overrides the folder


def file_sha256(path, cache_dir=SHA_CACHE_DIR, chunk=1 << 24):
    """sha256 of a file (symbolic links followed); returns (sha256, "cache"|"computed").
    Cache: cache_dir/<first 16 characters of the sha1 of the real path>.json = {path, size, mtime_ns, sha256}, used only if size and mtime_ns still match.
    Processes that start together are serialised with flock, so the 14 GB file is hashed once. cache_dir=None: no cache."""
    rp = os.path.realpath(path); st = os.stat(rp); key = {"path": rp, "size": st.st_size, "mtime_ns": st.st_mtime_ns}

    def compute():
        h = hashlib.sha256()
        with open(rp, "rb") as f:
            for b in iter(lambda: f.read(chunk), b""): h.update(b)
        return h.hexdigest()
    if not cache_dir: return compute(), "computed"
    cf = os.path.join(cache_dir, hashlib.sha1(rp.encode()).hexdigest()[:16] + ".json")

    def cached():
        try:
            c = json.load(open(cf))
            return c["sha256"] if all(c.get(k) == v for k, v in key.items()) else None
        except (OSError, ValueError, KeyError): return None
    v = cached()
    if v: return v, "cache"
    os.makedirs(cache_dir, exist_ok=True)
    with open(cf + ".lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            v = cached()
            if v: return v, "cache"
            t0 = time.time(); v = compute(); st2 = os.stat(rp)
            if (st2.st_size, st2.st_mtime_ns) != (key["size"], key["mtime_ns"]): raise SystemExit("WEIGHTS_CHANGED_DURING_HASH %s" % rp)
            tmp = "%s.tmp%d" % (cf, os.getpid())
            json.dump(dict(key, sha256=v, hashed_at=time.strftime("%F %T"), hash_s=round(time.time() - t0, 1)), open(tmp, "w"), indent=1); os.replace(tmp, cf)
            return v, "computed"
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def _repo_label_from_results(sha, ref_glob):
    """Look in the baseline results (ref_glob) for a record with the same weights.sha256 and return its weights.repo as the label. (None, None) if there is none."""
    for f in sorted(glob.glob(ref_glob or ""))[:4]:
        try:
            with open(f) as fh:
                for _, l in zip(range(20), fh):
                    w = (json.loads(l) or {}).get("weights") or {}
                    if isinstance(w, dict) and w.get("sha256") == sha and w.get("repo"): return w["repo"], f
        except (OSError, ValueError): continue
    return None, None


def verify_weights(wdir, official_record, allow_nonofficial=False, label_ref="", cache_dir=SHA_CACHE_DIR):
    """Check that wdir/model.safetensors is the official file: compare its sha256 with official_record (a sha256 file whose first column is the full value).
    Match: weights.repo = the label of the same sha256 in the baseline results (label_ref), or "official (sha256 matches <record file>)" if there is none.
    No match: SystemExit("NONOFFICIAL_WEIGHTS ..."); with allow_nonofficial=True the run goes on and repo becomes "NONOFFICIAL <real path> sha256=<first 16>".
    Returns the weights dict written to the output records (repo / file / bytes / sha256 and details of the check)."""
    wfile = os.path.join(wdir, "model.safetensors")
    try: rec = open(official_record).read().split()[0].strip().lower()
    except (OSError, IndexError): raise SystemExit("OFFICIAL_SHA_RECORD_MISSING %s (cannot read the official sha256 record)" % official_record)
    if not (len(rec) == 64 and rec.startswith(OFFICIAL_SHA_PREFIX)):
        raise SystemExit("OFFICIAL_SHA_RECORD_BAD %s: content %s... does not start with the official prefix %s" % (official_record, rec[:16], OFFICIAL_SHA_PREFIX))
    if not os.path.exists(wfile): raise SystemExit("WEIGHTS_MISSING %s" % wfile)
    t0 = time.time(); sha, how = file_sha256(wfile, cache_dir)
    w = {"repo": None, "file": wfile, "realpath": os.path.realpath(wfile), "bytes": os.path.getsize(wfile), "sha256": sha,
         "sha256_how": how, "sha256_s": round(time.time() - t0, 1), "official_sha256": rec, "official_record": os.path.abspath(official_record),
         "official": sha == rec}
    if w["official"]:
        lab, src = _repo_label_from_results(sha, label_ref)
        w["repo"] = lab or "official (sha256 matches %s)" % os.path.abspath(official_record); w["repo_label_source"] = src or official_record
    else:
        msg = "sha256 %s != official %s (%s)" % (sha[:16], rec[:16], official_record)
        if not allow_nonofficial: raise SystemExit("NONOFFICIAL_WEIGHTS %s: %s; pass --allow-nonofficial to use them anyway" % (wfile, msg))
        w["repo"] = "NONOFFICIAL %s sha256=%s" % (w["realpath"], sha[:16]); w["repo_label_source"] = "actual file (--allow-nonofficial)"; w["nonofficial_note"] = msg
    print("WEIGHTS_CHECK", json.dumps({k: w[k] for k in ("repo", "official", "sha256_how", "sha256_s")}, ensure_ascii=False), flush=True)
    return w
