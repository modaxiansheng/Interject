"""vpregrasp (RoboCasa365): fixed camera-only confidence gate + box/depth geometry. numpy only; no simulator import.
gate() sees: the two Qwen boxes (0-1000), the two back-projected points, and robot constants (arm base position). Nothing else.
Thresholds are round numbers fixed a priori (8 cm two-view rule: written down before the localisation test was scored; 80 cm reach: given; box limits: sanity limits), not tuned on data."""
import re
import numpy as np
GAP_XY = 0.08; GAP_Z = 0.08              # left/right points agree within 8 cm (xy and height)
REACH = (0.20, 0.80)                     # horizontal distance to the arm base (m)
MIN_SIDE = 8; MAX_AREA = 0.05            # each box: side >= 8/1000, area <= 5% of the image
VERSION = "vpg_rc_gate_v1"
FIXTURE = ("toaster oven|coffee machine|stand mixer|dishwasher|microwave|blender|toaster|fridge|refrigerator|freezer|stove|stovetop|oven|sink|cabinet|cabinets|drawer|counter|"
           "table|island|shelf|rack|door|knob|faucet|handle|button|lever|burner|spout|lid|wall|floor|gripper|robot|arm").split("|")
STOP = set("the a an of on in at to from with and or that is one near next left right".split())


def phrase_ok(ph, instruction):
    """text only: the phrase must be made of instruction words and must not be a fixture (nothing to pre-grasp)."""
    if not ph: return "no_phrase"
    w = re.findall(r"[a-z]+", ph.lower()); ins = re.findall(r"[a-z]+", instruction.lower())
    st = lambda x: re.sub(r"e?s?$", "", x)
    c = [x for x in w if x not in STOP]
    if not c or any(st(x) not in {st(y) for y in ins} for x in c): return "phrase_not_in_instruction"
    head = re.split(r"\b(?:on|in|at|of|from|with|near|next|that|under)\b", ph.lower())[0].strip() or ph.lower()
    if any(re.search(r"\b%s$" % re.escape(f), head) for f in FIXTURE): return "phrase_is_fixture"
    return None


def ray_point(K, T, u, v, z):   # same as in the localisation test
    u, v, z = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float), np.asarray(z, float))
    return np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1) @ T[:3, :3].T + T[:3, 3]


def box_points(K, T, depth, box1000):
    """median_points estimator of the measurement: 3D points of the middle half of the box. Returns (median xyz, all points)."""
    H, W = depth.shape; b = [min(max(float(x), 0), 1000) * H / 1000 for x in box1000]; x1, y1, x2, y2 = b
    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    a, e = int(np.clip(cx - w / 4, 0, W - 1)), int(np.clip(cx + w / 4, 0, W - 1)) + 1; c, d = int(np.clip(cy - h / 4, 0, H - 1)), int(np.clip(cy + h / 4, 0, H - 1)) + 1
    vv, uu = np.mgrid[c:d, a:e]; P = ray_point(K, T, uu + .5, vv + .5, depth[c:d, a:e]).reshape(-1, 3)
    return np.median(P, 0), P


def box_bad(b):
    if not b or len(b) != 4 or not np.all(np.isfinite(b)): return "no_box"
    s = min(b[2] - b[0], b[3] - b[1])
    if s < MIN_SIDE: return "box_too_small"
    if (b[2] - b[0]) * (b[3] - b[1]) / 1e6 > MAX_AREA: return "box_too_large"
    return None


def gate(bl, br, pl, pr, reach_m):
    """returns the reason for refusal or None (= pass). pl/pr in any frame with z up; reach_m = xy distance of the mean point to the arm base."""
    for b in (bl, br):
        w = box_bad(b)
        if w: return w
    if pl is None or pr is None or not (np.all(np.isfinite(pl)) and np.all(np.isfinite(pr))): return "no_depth"
    d = np.asarray(pl, float) - np.asarray(pr, float)
    if np.hypot(d[0], d[1]) > GAP_XY: return "views_disagree_xy"
    if abs(d[2]) > GAP_Z: return "views_disagree_z"
    if not (REACH[0] <= reach_m <= REACH[1]): return "outside_reach"
    return None
