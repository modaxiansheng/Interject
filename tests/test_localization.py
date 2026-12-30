"""CPU test of the camera localisation (libero_pro/pregrasp/vloc.py): the point it finds and every reason for giving none.
The depth image is computed here from a table, a box-shaped object and a floor, so no simulator, data or GPU is needed.
Usage: python tests/test_localization.py   (or pytest)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "libero_pro", "pregrasp"))
import vloc as VL

TABLE_Z = 0.90; LO = np.array([0.01, 0.06, TABLE_Z]); HI = np.array([0.09, 0.14, TABLE_Z + 0.10])   # object: 8 x 8 x 10 cm, standing on the table
FAR = 50.0; BASE = [-0.66, 0.0]   # far clipping plane (m), robot base


def camera():
    pos = np.array([1.0, 0.0, 1.6]); fwd = np.array([0.0, 0.0, 0.95]) - pos; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right); up = np.cross(right, fwd)
    return {"size": 768, "fovy": 45.0, "cam_pos": pos.tolist(), "cam_mat": np.stack([right, up, -fwd], 1).ravel().tolist()}   # MuJoCo: x right, y up, looks along -z


def render(r):
    """Depth image (m along the viewing direction): the nearest of object, table top and floor; FAR where nothing is hit."""
    S = r["size"]; yy, xx = np.mgrid[0:S, 0:S]; o = np.array(r["cam_pos"]); d = VL.back(r, xx + .5, yy + .5, np.ones((S, S))) - o
    Z = np.full((S, S), FAR)
    with np.errstate(divide="ignore", invalid="ignore"):
        for z, half in ((0.0, (3.0, 3.0)), (TABLE_Z, (0.6, 0.8))):
            t = (z - o[2]) / d[..., 2]; p = o + d * t[..., None]; Z = np.where((t > 0) & (np.abs(p[..., 0]) < half[0]) & (np.abs(p[..., 1]) < half[1]), np.minimum(Z, t), Z)
        a, b = (LO - o) / d, (HI - o) / d; t0 = np.minimum(a, b).max(-1); t1 = np.maximum(a, b).min(-1)
    return np.where((t0 > 0) & (t0 <= t1), np.minimum(Z, t0), Z)


def object_box(r):
    q = [VL.proj(r, [x, y, z])[:2] for x in (LO[0], HI[0]) for y in (LO[1], HI[1]) for z in (LO[2], HI[2])]; u, v = np.array(q).T
    return [float(x) * 1000 / r["size"] for x in (u.min(), v.min(), u.max(), v.max())]


def test_localisation():
    r = camera(); Z = render(r); good = object_box(r); bad = []
    cases = [("good", good, None), ("none", None, "no_box"), ("three numbers", [1, 2, 3], "no_box"), ("nan", [float("nan")] * 4, "no_box"), ("tiny", [500, 500, 503, 503], "box_too_small"),
             ("whole image", [0, 0, 1000, 1000], "box_too_large"), ("outside image", [900, 900, 1300, 1300], "box_outside_image"), ("top edge (far background)", [450, 0, 550, 30], None)]
    for name, b, want in cases:
        p, why, info = VL.localise(r, Z, b, BASE, FAR)
        ok = (why == want) if name != "top edge (far background)" else (p is None and why in ("outside_reach", "implausible_height", "no_depth"))
        print("%-28s -> point %s why %s %s" % (name, None if p is None else np.round(p, 3).tolist(), why, "OK" if ok else "UNEXPECTED"))
        if not ok: bad.append(name)
    p, why, info = VL.localise(r, Z, good, BASE, FAR); e = float(np.hypot(*(p - (LO + HI) / 2)[:2]))
    print("good box: horizontal error %.2f cm, support_z %.3f" % (100 * e, info["support_z"]))
    if e > 0.03: bad.append("error of the point")
    if abs(info["support_z"] - TABLE_Z) > 0.002: bad.append("support_z")
    if VL.localise(r, Z, good, [5.0, 5.0], FAR)[1] != "outside_reach": bad.append("far base")
    if VL.localise(r, np.full_like(Z, 60.0), good, BASE, FAR)[0] is not None: bad.append("no depth")
    assert not bad, bad


if __name__ == "__main__":
    test_localisation(); print("ALL OK")
