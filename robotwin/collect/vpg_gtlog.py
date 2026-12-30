"""LOGGING ONLY: simulator ground truth for analysing the vpregrasp localisation error. Nothing in the action path imports values from here.

Called once per vpregrasp branch by vpg_arm.apply, after the camera-only decision has been frozen (and before the scripted motion can move the objects).
It receives a copy of the decision, reads object poses, and returns a dict that is written to the record under "gt_log".
"""
import numpy as np


def _centre(a):
    """Geometric centre of the render bounding box; falls back to the body origin."""
    try:
        import sapien
        e = getattr(a, "actor", a); ents = [l.entity for l in e.get_links()] if hasattr(e, "get_links") else [e]; lo = []; hi = []
        for x in ents:
            for c in x.get_components():
                if isinstance(c, sapien.render.RenderBodyComponent):
                    try: b = c.compute_global_aabb_tight()
                    except Exception: b = c.get_global_aabb_fast()  # noqa: BLE001
                    lo.append(b[0]); hi.append(b[1])
        if lo: return ((np.min(lo, 0) + np.max(hi, 0)) / 2).astype(float), "aabb_centre"
    except Exception:  # noqa: BLE001
        pass
    return np.asarray(a.get_pose().p, float), "origin"


def log_truth(env, decision):
    try:
        import rt_sim as RS, rt_common as RC
        objs = RS.scene_objects(env); disp = RS.object_names(objs); out = {"objects": {}}
        cen = {}
        for k, a in objs.items():
            c, how = _centre(a); cen[k] = c; out["objects"][k] = {"name": disp[k], "centre": [round(float(x), 4) for x in c], "how": how}
        out["table_z_true"] = round(0.74 + float(getattr(env, "table_z_bias", 0.0)), 4)
        key = RC.resolve_object(decision.get("phrase") or "", disp); out["matched"] = key     # phrase -> simulator object by name (may be None)
        p = decision.get("point")
        if p is not None and cen:
            p = np.asarray(p, float); dist = {k: float(np.linalg.norm(p - c)) for k, c in cen.items()}; near = min(dist, key=dist.get)
            out["nearest"] = near; out["nearest_dist_m"] = round(dist[near], 4); out["nearest_dist_xy_m"] = round(float(np.linalg.norm((p - cen[near])[:2])), 4)
            if key is not None:
                out["matched_dist_m"] = round(dist[key], 4); out["matched_dist_xy_m"] = round(float(np.linalg.norm((p - cen[key])[:2])), 4)
        return out
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:200]}
