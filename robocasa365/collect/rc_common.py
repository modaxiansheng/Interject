"""Shared part of the RoboCasa365 supervisor (standard library only): prompts, state text, rule candidates, configuration and data-split constants.
The general functions (action text and parser, make_candidates, client of the local servers, GPU self-check) come from libero_pro/sup/sup_common.py, which is not changed;
what differs on RoboCasa is set by replacing attributes of that module inside this process (patch_sup_common).

What the supervisor may see: at evaluation its input is the policy observation only = RGB images + instruction + proprioception. So obs (used in the prompt) holds only
    progress{step, cap, n_vla_calls, eef_move_cm_48, eef_move_cm_96, base_move_cm_96, n_gripper_switch},
    gripper{closed (from the policy's own last gripper command), width (gripper_qpos)}, eef (end effector relative to the base), base (base position).
  No object coordinates, no list of scene objects, no success signal. Simulator state appears only in the field oracle of a checkpoint (labels: success and the
  near-identical-state check); it is used neither in prompts nor for candidates. The camera images (left / right / wrist, PNG) are stored with the records.
"""
import difflib, hashlib, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
# General modules: libero_pro/sup. gen_branches.py and infer_sup.py are the versions in this folder, so this folder must come first on sys.path.
# SUP_RC_PSUP can name another folder with the general modules.
RC_DIR = os.path.dirname(HERE); ROOT = os.environ.get("INTERJECT_ROOT") or os.path.dirname(RC_DIR)
SUP_DIR = os.environ.get("SUP_RC_PSUP") or os.path.join(ROOT, "libero_pro", "sup")
for _d in (SUP_DIR, HERE):
    if _d in sys.path: sys.path.remove(_d)
    sys.path.insert(0, _d)
import sup_common as SC  # noqa: E402

DEP_FILES = ("sup_common.py", "gen_branches.py", "build_pairs.py", "infer_sup.py", "sup_tok.py")


def _sha(p):
    try: return hashlib.sha256(open(p, "rb").read()).hexdigest()
    except OSError: return None


# every record and the stats of the pairs carry the hashes of the modules that were really imported
_LOC = {"closed_loop_rc.py": "closed_loop", "rc_build_pairs.py": "pairs"}   # the other files are in this folder
DEP_SHA = {"psup_dir": SUP_DIR, **{f: _sha(os.path.join(HERE if f in ("gen_branches.py", "infer_sup.py") else SUP_DIR, f)) for f in DEP_FILES},
           **{"sup_rc/" + f: _sha(os.path.join(RC_DIR, _LOC.get(f, "collect"), f)) for f in ("rc_common.py", "rc_sim.py", "gen_branches_rc.py", "closed_loop_rc.py", "rc_build_pairs.py", "rc_infer.py", "xr_server.py")}}

# digest of the hashes without the folder name: closed_loop_rc.compare requires the same value in both arms
DEP_SHA_DIGEST = hashlib.sha256(json.dumps({k: v for k, v in DEP_SHA.items() if k != "psup_dir"}, sort_keys=True).encode()).hexdigest()[:16]

# free label of the place where a run was made; it is written to the records, and closed_loop_rc.compare requires the same value in both arms
SITE = os.environ.get("SUP_RC_SITE", "local")

PROMPT_VERSION = "rc_prompt_v1"
ARMS_RC = ("cont", "retry", "rephrase", "subgoal")      # no pregrasp from object coordinates on RoboCasa (that would be simulator information); the camera-based one is added by gen_vpg_rc.py
PRIVILEGED_STATE_RC = []                                 # the observation used in the prompt holds no simulator state
LABEL_SIDE_PRIVILEGED = ["success signal env._check_success() (labels only)",
                         "object body positions env.sim.data.body_xpos for env.objects (only for the near-identical-state check of decision-flip pairs; never in prompts)",
                         "simulator state save / restore (branching only)"]

# evaluation setting (must never enter the training data): target50 = atomic_seen 18 + composite_seen 16 + composite_unseen 16, evaluation episodes of split=pretrain
TARGET50_ATOMIC_SEEN = ["CloseBlenderLid", "CloseFridge", "CloseToasterOvenDoor", "CoffeeSetupMug", "NavigateKitchen", "OpenCabinet", "OpenDrawer",
                        "OpenStandMixerHead", "PickPlaceCounterToCabinet", "PickPlaceCounterToStove", "PickPlaceDrawerToCounter", "PickPlaceSinkToCounter",
                        "PickPlaceToasterToCounter", "SlideDishwasherRack", "TurnOffStove", "TurnOnElectricKettle", "TurnOnMicrowave", "TurnOnSinkFaucet"]
TARGET50_COMPOSITE_SEEN = ["DeliverStraw", "GetToastedBread", "KettleBoiling", "LoadDishwasher", "PackIdenticalLunches", "PreSoakPan", "PrepareCoffee",
                           "RinseSinkBasin", "ScrubCuttingBoard", "SearingMeat", "SetUpCuttingStation", "StackBowlsCabinet", "SteamInMicrowave",
                           "StirVegetables", "StoreLeftoversInBowl", "WashLettuce"]
TARGET50_COMPOSITE_UNSEEN = ["ArrangeBreadBasket", "ArrangeTea", "BreadSelection", "CategorizeCondiments", "CuttingToolSelection", "GarnishPancake",
                             "GatherTableware", "HeatKebabSandwich", "MakeIceLemonade", "PanTransfer", "PortionHotDogs", "RecycleBottlesByType",
                             "SeparateFreezerRack", "WaffleReheat", "WashFruitColander", "WeighIngredients"]
TARGET50 = TARGET50_ATOMIC_SEEN + TARGET50_COMPOSITE_SEEN + TARGET50_COMPOSITE_UNSEEN
EVAL_SEED_RANGES = [(7, 7 + 2500), (5007, 5007 + 2500)]   # episode seeds used for the baseline and the evaluation (seed 7 and the two target rounds)
GEN_SEED_BASE = 1000000                                    # episode seeds of the data generation start here and do not overlap with the evaluation seeds


def target_category(task):
    if task in TARGET50_ATOMIC_SEEN: return "atomic_seen"
    if task in TARGET50_COMPOSITE_SEEN: return "composite_seen"
    if task in TARGET50_COMPOSITE_UNSEEN: return "composite_unseen"
    return None


def seed_is_eval(s):
    return any(a <= int(s) < b for a, b in EVAL_SEED_RANGES)


# ---------------------------------------------------------------- state as text (proprioception and progress only)
def _cm(v): return "(%s)" % ", ".join("%+d" % round(100 * x) for x in v)


def state_text(obs, goal_status=False, oracle=None):
    """Checkpoint observation (rc_sim observe) -> English state text. goal_status / oracle exist only to match the signature in sup_common; they are never used here."""
    pr = obs["progress"]; L = []
    L.append("Progress: step %d of %d (%d%% of the time budget used), %d policy chunks executed." % (
        pr["step"], pr["cap"], round(100.0 * pr["step"] / max(1, pr["cap"])), pr["n_vla_calls"]))
    a, b = pr.get("eef_move_cm_48"), pr.get("eef_move_cm_96")
    if a is not None:
        L.append("End effector moved %.1f cm in the last 48 steps and %.1f cm in the last 96 steps%s." % (
            a, b if b is not None else a, " (looks stalled)" if a < 2.0 and pr["step"] >= 48 else ""))
    if pr.get("base_move_cm_96") is not None:
        L.append("Mobile base moved %.1f cm in the last 96 steps." % pr["base_move_cm_96"])
    g = obs.get("gripper") or {}
    if g:
        L.append("Gripper is %s (opening %.1f cm); open/close switches so far: %d." % (
            "closed" if g.get("closed") else "open", 100 * float(g.get("width") or 0.0), pr.get("n_gripper_switch", 0)))
    if obs.get("eef"): L.append("End effector position relative to the robot base (cm): %s." % _cm(obs["eef"]))
    return "\n".join(L)


SYSTEM = ("You supervise a vision-language-action policy that controls a mobile manipulator (one arm, a gripper and a mobile base) in a household kitchen. "
          "At this checkpoint decide whether to intervene and how. Options: "
          "continue (let the policy keep going); "
          "retry (open the gripper, raise the arm and move it back to its start pose relative to the base, then restart the policy with the original instruction); "
          "rephrase (restart the policy with a rewritten full-task instruction); "
          "subgoal (give the policy a short instruction for the next step for a while, then switch back to the original instruction). "
          "Answer with one line of JSON only, e.g. {\"action\": \"continue\"} or {\"action\": \"subgoal\", \"instruction\": \"open the cabinet door\"}.")

PROPOSE_SYSTEM = ("You help supervise a vision-language-action policy that controls a mobile manipulator in a household kitchen from short English instructions. "
                  "Using only the instruction and the robot's own state, propose interventions that could help the policy finish the task: "
                  "rephrase = rewritten full-task instructions in simple imperative English in the style of kitchen task descriptions "
                  "(like 'pick the apple from the counter and place it in the cabinet'); "
                  "subgoal = short instructions for the immediate next step, each a single basic skill such as "
                  "'navigate to the sink', 'open the microwave door', 'pick the mug from the counter', 'place the mug in the sink', "
                  "'turn on the sink faucet', 'close the drawer'. "
                  "Answer with one line of JSON only: {\"rephrase\": [...], \"subgoal\": [...]}.")


def build_messages(instruction, obs, cands=None, menu=True, goal_status=False, oracle=None):
    u = ['Task instruction given to the policy: "%s"' % instruction, state_text(obs)]
    if menu and cands is not None:
        u.append("Candidate decisions (you may also write your own instruction):")
        u += ["  " + l for l in SC.menu_lines({k: v for k, v in cands.items() if k in ("rephrase", "subgoal")})]
    u.append("Your decision:")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(u)}]


def build_propose_messages(instruction, obs, goal_status=False, oracle=None):
    u = ['Task instruction given to the policy: "%s"' % instruction, state_text(obs), "Proposals (JSON):"]
    return [{"role": "system", "content": PROPOSE_SYSTEM}, {"role": "user", "content": "\n".join(u)}]


# ---------------------------------------------------------------- rule candidates (instruction text only)
_FIXTURES = ("sink", "stove", "stovetop", "fridge", "refrigerator", "microwave", "cabinet", "drawer", "counter", "dishwasher", "oven", "toaster oven",
             "toaster", "coffee machine", "blender", "electric kettle", "kettle", "stand mixer", "dining table", "island")
_SPLIT = r",? and then |, then | then |\. |; |,? and (?=(?:pick|place|put|open|close|turn|navigate|go|press|slide|push|pull|wash|rinse|stir)\b)"


def clauses_rc(ins):
    """Split a multi-step instruction into clauses ("A, then B" / "A. B" / "A and B"); every clause has at least 2 words."""
    parts = [p.strip(" ,.") for p in re.split(_SPLIT, ins)]
    parts = [p for p in parts if len(p.split()) >= 2]
    return parts if len(parts) >= 2 else []


def rule_candidates(instruction, dmap=None, movable=None, max_rephrase=2, max_subgoal=2, max_pregrasp=0, objects=None):
    """Template candidates for RoboCasa (same signature as sup_common.rule_candidates, so make_candidates can fall back on it): instruction text only; pregrasp is always empty."""
    ins = SC.norm_instruction(instruction); reph = []
    for a, b in SC._SYN:
        if re.search(r"(^|\W)" + re.escape(a), ins):
            reph.append(re.sub(r"(^|\W)" + re.escape(a), lambda m: m.group(1) + b, ins, count=1)); break
    fx = [f for f in _FIXTURES if re.search(r"\b%s\b" % re.escape(f), ins)]
    if fx: reph.append("go to the %s first, then %s" % (fx[0], ins))
    reph.append("carefully " + ins)
    sub = list(clauses_rc(ins))
    m = re.search(r"\bpick (?:up )?(?:the )?([a-z ]+?)(?: from| and| then|,|$)", ins)
    if m and len(m.group(1).split()) <= 4: sub.append("pick up the %s" % m.group(1).strip())
    m = re.search(r"\b(open|close) (?:the )?([a-z ]+?)(?: door| drawer| lid)?(?: and| then|,|$)", ins)
    if m and len(m.group(2).split()) <= 4: sub.append("%s the %s" % (m.group(1), m.group(2).strip()))
    if fx: sub.append("navigate to the %s" % fx[0])
    sub = [s for i, s in enumerate(sub) if s and s not in sub[:i] and s != ins and not too_similar(s, ins)]
    reph = [s for i, s in enumerate(reph) if s and s not in reph[:i] and s != ins]
    return {"rephrase": reph[:max_rephrase], "subgoal": sub[:max_subgoal], "pregrasp": [], "_why_pregrasp": {}}


_PATCHED = {"done": False}


def patch_sup_common():
    """Replace the prompts and rule candidates of sup_common by the RoboCasa versions in this process (make_candidates, infer_sup and build_pairs look up SC.<name> at call time,
    so replacing the module attributes is enough; the file is not changed). Can be called more than once."""
    if _PATCHED["done"]: return SC
    SC.build_messages = build_messages; SC.build_propose_messages = build_propose_messages; SC.state_text = state_text
    SC.rule_candidates = rule_candidates; SC.SYSTEM = SYSTEM; SC.PROPOSE_SYSTEM = PROPOSE_SYSTEM
    SC.PROMPT_VERSION = PROMPT_VERSION; SC.PRIVILEGED_STATE = PRIVILEGED_STATE_RC
    _PATCHED["done"] = True
    return SC


# ---------------------------------------------------------------- when to ask (the same function for data generation and closed loop)
# The grid depends on the horizon: grid = max(96, floor(horizon / 4) rounded down to a multiple of 16). Horizon 300 -> 96; 600 -> 144; 1500 -> 368; 1809 -> 448; 3000 -> 736.
# So the grid points of a trunk or an evaluation episode lie near 1/4, 1/2 and 3/4 of the horizon, and the supervisor can also act late in long tasks
# (a fixed grid of 96 steps with 3 queries covers only the first part of them). SUP_RC_CK=<integer> gives a fixed grid (ablation only; the records have ck_grid).
CK_MODE = os.environ.get("SUP_RC_CK", "auto")
CK_MIN, CK_ALIGN, CK_DIV = 96, 16, 4


def ck_grid(horizon):
    """Grid of checkpoints / queries in steps; used by data generation and closed loop."""
    if CK_MODE != "auto": return int(CK_MODE)
    return max(CK_MIN, (int(horizon) // CK_DIV) // CK_ALIGN * CK_ALIGN)


SIM_MAX = float(os.environ.get("SUP_RC_SIM_MAX", "0.85"))   # a subgoal whose character similarity to the original instruction is at least this value counts as almost the same instruction and is dropped


def too_similar(x, instruction, thr=None):
    thr = SIM_MAX if thr is None else thr
    a, b = SC.norm_instruction(x), SC.norm_instruction(instruction)
    return a == b or difflib.SequenceMatcher(None, a, b).ratio() >= thr


def make_candidates_rc(source, instruction, obs, n_r=2, n_s=2, port=None, seed=0, n_samples=None, timeout=600.0):
    """RoboCasa candidates: n_r rephrase and n_s subgoal (source llm / rule; no pregrasp, and no bddl_oracle because RoboCasa gives no task specification).
    Asks for 2 more than needed, drops subgoals that are almost the original instruction (too_similar; a rephrase is naturally close to it, so only exact copies are dropped by sup_common),
    renumbers ci in the original order and keeps the first n_r / n_s.
    n_samples: number of LLM proposals (the first one is greedy); default SUP_RC_PROPOSE_N=1, i.e. one greedy decoding in data generation and in the closed loop.
    cand_info.n_samples of the record holds the value used."""
    if source not in ("llm", "rule"): raise ValueError("RoboCasa candidate source must be llm or rule: %r" % source)
    patch_sup_common()
    n_samples = int(os.environ.get("SUP_RC_PROPOSE_N", "1")) if n_samples is None else int(n_samples)
    c, meta, info = SC.make_candidates(source, instruction, obs, n_r + 2, n_s + 2, 0, port=port, seed=seed, n_samples=n_samples, timeout=timeout)
    lim = {"rephrase": n_r, "subgoal": n_s}; keep = []; cnt = {"rephrase": 0, "subgoal": 0}; drop = 0
    for m in meta:
        arm = m.get("arm")
        if arm not in lim: continue
        if arm == "subgoal" and too_similar(m["text"], instruction): drop += 1; continue   # a rephrase is close to the original by nature; only subgoals are filtered
        if cnt[arm] >= lim[arm]: continue
        keep.append(dict(m, ci=cnt[arm])); cnt[arm] += 1
    cands = {"rephrase": [m["text"] for m in keep if m["arm"] == "rephrase"], "subgoal": [m["text"] for m in keep if m["arm"] == "subgoal"], "pregrasp": []}
    info = dict(info, n_dropped_too_similar=drop, n_samples=n_samples)
    if source == "llm": info["n_fallback"] = sum(1 for m in keep if m.get("cand_source") == "rule")
    return cands, keep, info
