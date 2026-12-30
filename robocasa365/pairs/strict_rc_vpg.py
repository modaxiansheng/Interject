"""RoboCasa365 supervisor prompt with the camera pregrasp option. Training-data builder, trainer, offline scorer and online server all call messages() / validate().
What the model reads: instruction, progress, end-effector / base displacement and gripper state (robot proprioception), candidate menu. In image mode also the three policy cameras.
No simulator scene field can pass: obs is reduced to OBS_KEYS and every prompt line must fully match a whitelist regex.
Base text = collect/rc_common.build_messages (rc_prompt_v1, unchanged)."""
import json, os, re, sys
H = os.path.dirname(os.path.abspath(__file__)); RCD = os.path.join(os.path.dirname(H), "collect")
if RCD not in sys.path: sys.path.insert(0, RCD)
import rc_common as RC  # noqa: E402
SC = RC.patch_sup_common()
PROMPT_VERSION = "rc_prompt_v1+vpg1"
VPG_OPTION = ("; pregrasp (one object named in the task instruction is located in the camera images and a scripted motion opens the gripper, moves the open gripper above that object, "
              "then hands control back to the policy with the original instruction; copy the object phrase exactly as listed). Answer")
OBS_KEYS = {"progress": ("step", "cap", "n_vla_calls", "eef_move_cm_48", "eef_move_cm_96", "base_move_cm_96", "n_gripper_switch"), "gripper": ("closed", "width"), "eef": None}
ACTIONS = {"continue": (), "retry": (), "rephrase": ("instruction",), "subgoal": ("instruction",), "pregrasp": ("object",)}
N = r"-?\d+\.\d"
LINES = [re.compile(x) for x in (
    r'Task instruction given to the policy: ".*"\Z',
    r"Progress: step \d+ of \d+ \(\d+% of the time budget used\), \d+ policy chunks executed\.\Z",
    r"End effector moved " + N + r" cm in the last 48 steps and " + N + r" cm in the last 96 steps( \(looks stalled\))?\.\Z",
    r"Mobile base moved " + N + r" cm in the last 96 steps\.\Z",
    r"Gripper is (closed|open) \(opening " + N + r" cm\); open/close switches so far: \d+\.\Z",
    r"End effector position relative to the robot base \(cm\): \([+-]\d+, [+-]\d+, [+-]\d+\)\.\Z",
    r"Candidate decisions \(you may also write your own instruction\):\Z",
    r"Your decision:\Z")]


def clean_obs(o):
    """proprioception + step counters only; base position, scene, oracle, objects ... are dropped (or missing keys raise)."""
    return {"progress": {k: o["progress"][k] for k in OBS_KEYS["progress"]}, "gripper": {k: o["gripper"][k] for k in OBS_KEYS["gripper"]}, "eef": list(o["eef"])}


def check_obs(o):
    if set(o) != set(OBS_KEYS) or any(set(o[k]) != set(v) for k, v in OBS_KEYS.items() if v) or len(o["eef"]) != 3: raise ValueError("obs keys not allowed: %s" % sorted(o))
    return o


def menu_line(phrase):
    if not isinstance(phrase, str) or not phrase.strip() or "\n" in phrase: raise ValueError("bad vpregrasp phrase %r" % (phrase,))
    return json.dumps({"action": "pregrasp", "object": phrase}, ensure_ascii=False)


def system_prompt():
    if RC.SYSTEM.count(". Answer") != 1 or "pregrasp" in RC.SYSTEM: raise ValueError("unexpected RoboCasa system prompt")
    return RC.SYSTEM.replace(". Answer", VPG_OPTION)


def validate(m, system=None):
    """raise unless every line is whitelisted; returns the menu lines in prompt order."""
    if [x["role"] for x in m] != ["system", "user"] or m[0]["content"] != (system or system_prompt()): raise ValueError("system prompt / roles")
    menu = False; seen = []
    for l in m[1]["content"].split("\n"):
        if l.startswith("  {"):
            d = json.loads(l[2:]); a = d.get("action")
            if not menu or a not in ACTIONS or tuple(k for k in d if k != "action") != ACTIONS[a] or not all(isinstance(v, str) for v in d.values()): raise ValueError("bad menu line: " + l[:120])
            seen.append(l[2:]); continue
        k = [i for i, r in enumerate(LINES) if r.match(l)]
        if not k: raise ValueError("line not in whitelist: " + l[:120])
        menu |= k[0] == 6
    if len(set(seen)) != len(seen) or sum(json.loads(x)["action"] == "continue" for x in seen) != 1: raise ValueError("menu must have exactly one continue and no duplicates")
    return seen


def messages(instruction, obs, cands):
    """cands: {"rephrase": [...], "subgoal": [...], "vpregrasp": [phrase] or []}; anything else is refused."""
    cands = cands or {}
    if set(cands) - {"rephrase", "subgoal", "vpregrasp"}: raise ValueError("candidate kinds %s" % sorted(cands))
    if len(cands.get("vpregrasp") or []) > 1: raise ValueError("more than one vpregrasp")
    b = RC.build_messages(" ".join(instruction.split()), clean_obs(obs), {k: list(cands.get(k) or []) for k in ("rephrase", "subgoal")}); L = b[1]["content"].split("\n")
    if L[-1] != "Your decision:": raise ValueError("prompt tail")
    L[-1:-1] = ["  " + menu_line(p) for p in cands.get("vpregrasp") or []]
    m = [{"role": "system", "content": system_prompt()}, {"role": "user", "content": "\n".join(L)}]; validate(m); return m


if __name__ == "__main__":
    o = {"progress": {"step": 96, "cap": 600, "n_vla_calls": 6, "eef_move_cm_48": 1.2, "eef_move_cm_96": 12.3, "base_move_cm_96": .01, "n_gripper_switch": 1}, "gripper": {"closed": False, "width": .0782}, "eef": [.22, -.11, .5], "base": [1, 2, 3], "scene": {"names": 1}}
    m = messages("Pick the dish brush.", o, {"rephrase": ["a b"], "subgoal": [], "vpregrasp": ["dish brush"]}); print(m[0]["content"]); print(m[1]["content"])
    for f in (lambda: messages("x", o, {"pregrasp": ["obj_1"]}), lambda: validate([m[0], dict(m[1], content=m[1]["content"].replace("Your", "Objects: mug\nYour"))]), lambda: check_obs(o)):
        try: f(); raise SystemExit("should refuse")
        except ValueError: pass
    print("STRICT_RC_VPG_OK")
