"""LIBERO-PRO strict prompt + camera-based pregrasp ("vpregrasp"): the prompt of the image supervisor.
The pair builder (build_pairs_vpg2.py) and the online server must both call messages(), so that the prompt is identical.
Steps: sup_common.build_messages (full prompt, WITHOUT any pregrasp candidate) -> gate/strict_lp.strict_messages (whitelist: drops the scene object
list, Holding, per-object offsets / lift, old pregrasp text) -> add the camera pregrasp option to the system prompt and one menu line
{"action": "pregrasp", "object": "<phrase produced by the model at generation time>"} per executable candidate -> validate()
(every line must fully match a regex whitelist).  What the supervisor sees: instruction, progress / time, end-effector displacement,
gripper open / closed + toggle count, candidate menu.  No object list, no poses, no Holding, no goal / success signal."""
import json, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gate"))
import strict_lp as SL  # noqa: E402

PROMPT_VERSION = "sup_prompt_v2+strict_lp+vpg1"
VPG_OPTION = ("; pregrasp (you name one object from the task instruction; it is located in the camera image and a scripted motion opens the gripper, "
              "moves the open gripper above that object, then hands control back to the policy with the original instruction; "
              "copy the object phrase exactly as listed). Answer")
ACTIONS = {"continue": (), "retry": (), "rephrase": ("instruction",), "subgoal": ("instruction",), "pregrasp": ("object",)}
LINES = [re.compile(x) for x in (
    r'Task instruction given to the policy: ".*"\Z',
    r"Progress: step \d+ of \d+ \(\d+% of the time budget used\), \d+ policy chunks executed\.\Z",
    r"Gripper moved \d+\.\d cm in the last 30 steps and \d+\.\d cm in the last 60 steps( \(looks stalled\))?\.\Z",
    r"Gripper is (closed|open); open/close switches so far: \d+\.\Z",
    r"Candidate decisions \(you may also write your own instruction\):\Z",
    r"Your decision:\Z")]


def vpg_phrase(cand):
    """Generation-time candidate text '{"action": "pregrasp", "object": "<phrase>"}' -> phrase."""
    d = json.loads(cand)
    if set(d) != {"action", "object"} or d["action"] != "pregrasp" or not str(d["object"]).strip(): raise ValueError("bad vpregrasp candidate: %r" % (cand,))
    return str(d["object"])


def menu_line(phrase): return json.dumps({"action": "pregrasp", "object": phrase}, ensure_ascii=False)


def system_prompt(strict_sys):
    if strict_sys.count(". Answer") != 1 or "pregrasp" in strict_sys: raise ValueError("unexpected strict system prompt")
    return strict_sys.replace(". Answer", VPG_OPTION)


def add_vpg(m, phrases):
    """m = strict messages (system, user) without any pregrasp; phrases = executable camera-pregrasp object phrases at this checkpoint."""
    if [x["role"] for x in m] != ["system", "user"]: raise ValueError("roles")
    L = m[1]["content"].split("\n")
    if L[-1] != "Your decision:" or any('"pregrasp"' in l for l in L if l.startswith("  {")): raise ValueError("unexpected strict user prompt")
    if phrases:
        if not any(l.startswith("Candidate decisions") for l in L): raise ValueError("no menu to add the pregrasp line to")
        L[-1:-1] = ["  " + menu_line(p) for p in phrases]
    return [dict(m[0], content=system_prompt(m[0]["content"])), dict(m[1], content="\n".join(L))]


def validate(m, system=None):
    """Raise unless the prompt consists only of whitelisted lines (full-line regexes) and well-formed menu entries."""
    if [x["role"] for x in m] != ["system", "user"]: raise ValueError("roles")
    s = m[0]["content"]
    if system is not None and s != system: raise ValueError("system prompt differs from the expected constant")
    if s.count("pregrasp (") != 1 or VPG_OPTION not in s or "listed objects" in s: raise ValueError("system prompt: pregrasp option")
    menu = False; seen = []
    for l in m[1]["content"].split("\n"):
        if l.startswith("  {"):
            if not menu: raise ValueError("menu line before menu header")
            d = json.loads(l[2:]); a = d.get("action")
            if a not in ACTIONS or tuple(k for k in d if k != "action") != ACTIONS[a] or not all(isinstance(v, str) for v in d.values()): raise ValueError("bad menu line: " + l[:120])
            seen.append(l[2:]); continue
        k = [i for i, r in enumerate(LINES) if r.match(l)]
        if not k: raise ValueError("line not in whitelist: " + l[:120])
        if k[0] == 4: menu = True
    return seen


def messages(instruction, obs, cands, build=None):
    """Supervisor input for one checkpoint.  cands: {"rephrase": [...], "subgoal": [...], "vpregrasp": ['{"action": "pregrasp", "object": ...}', ...]};
    an old privileged "pregrasp" list must be empty.  obs is the checkpoint observation dict; only progress + gripper state survive."""
    if build is None:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sup"))
        import sup_common; build = sup_common.build_messages
    cands = cands or {}
    if cands.get("pregrasp"): raise ValueError("old privileged pregrasp candidates present")
    if set(cands) - {"rephrase", "subgoal", "pregrasp", "vpregrasp"}: raise ValueError("unknown candidate kinds %s" % sorted(cands))
    base = build(instruction, obs, {k: v for k, v in cands.items() if k in ("rephrase", "subgoal")})
    m = add_vpg(SL.strict_messages(base), [vpg_phrase(c) for c in cands.get("vpregrasp", [])])
    validate(m); return m
