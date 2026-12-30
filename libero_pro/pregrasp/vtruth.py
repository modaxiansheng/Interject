"""Logging only: distance between the point predicted by vpregrasp and the true object position. The truth is obs["objects"] of the checkpoint (object
origins in the simulator, privileged) and the BDDL goal. It is called after vexec.decide has returned and the action is fixed; the input is copied, and the
result only goes into the field vpg_truth_log of the output record. It does not change any behaviour.
Do not import this file in the closed-loop evaluation."""
import json
import numpy as np
import sup_common as SC


def truth_log(v, obs, goal):
    v = json.loads(json.dumps(v)); objs = obs.get("objects") or {}; sc = obs.get("scene") or {}; dmap = sc.get("names") or {}; movable = sc.get("movable") or []
    out = {"note": "logging only; object origins from simulator", "pick_target": None, "pick_target_err_xy_cm": None, "phrase_obj": None, "phrase_obj_err_xy_cm": None, "nearest_obj": None, "nearest_err_xy_cm": None}
    flat = [a for g in goal for a in g[1:]]; tgt = next((a for a in flat if a in movable), None); out["pick_target"] = tgt   # pick target: the first movable object in the goal relations
    try: out["phrase_obj"] = SC.resolve_object(v["phrase"], dmap) if v.get("phrase") else None
    except Exception: out["phrase_obj"] = None  # noqa: BLE001
    p = v.get("point")
    if p is None: return out
    d = lambda nm: round(100 * float(np.hypot(objs[nm]["pos"][0] - p[0], objs[nm]["pos"][1] - p[1])), 2) if nm in objs else None
    if tgt: out["pick_target_err_xy_cm"] = d(tgt); out["pick_target_dz_cm"] = round(100 * (p[2] - objs[tgt]["pos"][2]), 2) if tgt in objs else None
    if out["phrase_obj"]: out["phrase_obj_err_xy_cm"] = d(out["phrase_obj"])
    ds = [(d(nm), nm) for nm in objs]; ds = [x for x in ds if x[0] is not None]
    if ds: out["nearest_err_xy_cm"], out["nearest_obj"] = min(ds)
    return out
