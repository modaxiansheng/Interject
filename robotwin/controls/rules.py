"""Rule arms for the RoboTwin closed loop. Pure functions, stdlib only: no simulator, no language model.
Spec string -> (tag, params):
  stall_retry            retry at the first query whose trigger is "stall" (rt_common.ck_trigger; a stalled checkpoint on the 100-step grid is labelled "grid" there and does NOT count)
  stall_retry:detector   retry at the first query where the same detector (rt_common.stalled) fires, whatever the label ("grid" checkpoints included). Tag stall_retry_det
  fixed_retry            retry at the first grid checkpoint of the supervisor arm (step CK_MIN = CK_GRID = 100 for every task and horizon; pre-stated, not tuned)
  random_action:<p>:<seed>   at each query, with probability p one line drawn uniformly from the non-continue lines of the menu, else continue
All arms are asked at the supervisor's query times and stay inside its budget (3 queries, 1 intervention per episode; enforced by the runner).
The string "rule_c1225" in unit() is the salt of the draws and must stay as it is."""
import hashlib
LM = ("random_action",)      # arms that need the proposer / localisation servers to build the menu


def parse(spec):
    f = spec.split(":"); k = f[0]
    if k == "stall_retry" and f[1:] in ([], ["detector"]):
        on = "detector" if f[1:] else "trigger"; return ("stall_retry_det" if f[1:] else k), {"rule": k, "stall_on": on}
    if k == "fixed_retry" and len(f) == 1: return k, {"rule": k, "when": "first grid checkpoint"}
    if k == "random_action" and len(f) == 3:
        p = float(f[1]); s = int(f[2])
        if not 0.0 <= p <= 1.0: raise ValueError("p=%r" % p)
        return "random_action_p%s_s%d" % (repr(p).replace(".", "d").replace("-", "m"), s), {"rule": k, "p": p, "seed": s, "draw": "sha256(rule_c1225|seed|task|config|episode seed|query index|what)", "pick": "uniform over non-continue menu lines"}
    raise ValueError("unknown rule spec %r" % spec)


def unit(*key):
    """Uniform in [0, 1), a pure function of the key."""
    return int.from_bytes(hashlib.sha256("|".join(map(str, ("rule_c1225",) + key)).encode()).digest()[:8], "big") / 2.0 ** 64


def decide(par, ck, menu):
    """ck = {task, config, seed, q (0-based query index), step, trigger, stalled}; menu = action dicts, continue first. Returns (action, draw info)."""
    cont = [a for a in menu if a["action"] == "continue"]; act = [a for a in menu if a["action"] != "continue"]; retry = [a for a in act if a["action"] == "retry"]
    if len(cont) != 1 or len(retry) != 1: raise ValueError("menu must hold continue and retry exactly once: %r" % (menu,))
    k = par["rule"]
    if k == "stall_retry":
        fire = ck["trigger"] == "stall" if par["stall_on"] == "trigger" else bool(ck["stalled"])
        return (retry if fire else cont)[0], {}
    if k == "fixed_retry": return (retry if ck["trigger"] == "grid" else cont)[0], {}
    if k == "random_action":
        key = (par["seed"], ck["task"], ck["config"], ck["seed"], ck["q"]); u = unit(*key, "act"); info = {"u": u, "p": par["p"]}
        if not u < par["p"]: return cont[0], info
        v = unit(*key, "pick"); i = min(int(v * len(act)), len(act) - 1); return act[i], dict(info, v=v, pick=i, n=len(act))
    raise ValueError(k)
