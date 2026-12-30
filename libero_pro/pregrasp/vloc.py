"""Localisation for vpregrasp, from the camera only: depth to world points, height of the support surface, box to 3D point, plausibility checks.
Inputs: depth image, intrinsics and extrinsics of the camera, and constants of the workspace that do not depend on the episode. This file does not
import the simulator and reads no object information.
Point estimator "box_points_near_midrange" (est_nearmid): take the pixels in the box that are above the support surface and within NEAR_R of the
point at the centre of the box; the estimate is the middle between the 5th and the 95th percentile on each axis.
Units: metres in the world frame, pixels in the 768x768 image, boxes from the model in 0-1000 coordinates.
"""
import numpy as np

ESTIMATOR = "box_points_near_midrange"
WS_XY = 0.6                 # half width of the workspace (metres, world frame)
Z_RANGE = (-0.10, 1.30)     # search range for the height of the support surface (metres)
FG_ABOVE = 0.01             # a point is foreground if it is more than 1 cm above the support surface
NEAR_R = 0.12               # keep only foreground points within 12 cm (horizontally) of the point at the centre of the box
MIN_PTS = 20                # fewer points than this: fall back to the median depth at the centre of the box
# plausibility limits (constants, the same for all episodes; no object information)
MAX_REACH_XY = 0.85         # largest horizontal distance of the target from the robot base (reach of the Panda arm: 0.855 m)
MIN_REACH_XY = 0.20
Z_BELOW = 0.03; Z_ABOVE = 0.45   # the target must be between 3 cm below and 45 cm above the support surface
MIN_BOX_PX = 6              # smallest side of the box (pixels in the 768 image)
MAX_BOX_FRAC = 0.5          # the box may cover at most half of the image


def depth_to_z(dep, near, far):
    """OpenGL depth buffer (0..1) to distance along the viewing direction of the camera (metres)."""
    return near / (1 - np.asarray(dep, dtype=np.float64) * (1 - near / far))


def cam(r):
    """Camera record r = {size, fovy (degrees), cam_pos, cam_mat} to (image size, focal length in pixels, rotation camera to world, position)."""
    S = r["size"]; f = S / 2 / np.tan(np.radians(r["fovy"]) / 2); R = np.array(r["cam_mat"]).reshape(3, 3) @ np.diag([1, -1, -1.]); return S, f, R, np.array(r["cam_pos"])


def back(r, u, v, z):
    """Pixels (u, v) with depth z to world points."""
    S, f, R, c = cam(r); u, v, z = map(np.asarray, (u, v, z)); return c + np.stack([(u - S / 2) / f * z, (v - S / 2) / f * z, z], -1) @ R.T


def proj(r, p):
    """World point to (u, v, depth)."""
    S, f, R, c = cam(r); q = R.T @ (np.asarray(p) - c); return f * q[0] / q[2] + S / 2, f * q[1] / q[2] + S / 2, q[2]


def support_z(r, Z):
    """Height of the support surface from depth alone: the peak of the 2 mm histogram of world heights in the workspace. Returns (height, pixels in the peak)."""
    yy, xx = np.mgrid[0:r["size"]:4, 0:r["size"]:4]; P = back(r, xx.ravel() + .5, yy.ravel() + .5, Z[yy, xx].ravel())
    P = P[(np.abs(P[:, 0]) < WS_XY) & (np.abs(P[:, 1]) < WS_XY) & (P[:, 2] > Z_RANGE[0]) & (P[:, 2] < Z_RANGE[1])]
    if len(P) < 200: return None, int(len(P))
    h, e = np.histogram(P[:, 2], bins=np.arange(Z_RANGE[0], Z_RANGE[1] + .001, .002)); i = int(h.argmax()); return float(e[i] + .001), int(h[i])


def est_nearmid(r, Z, b, table_z):
    """b: pixel box x1,y1,x2,y2. Returns (point xyz, details). With too few points it falls back to the median depth at the centre of the box."""
    S = r["size"]; x1, y1, x2, y2 = b; x1, x2 = sorted((x1, x2)); y1, y2 = sorted((y1, y2)); u = (x1 + x2) / 2; v = (y1 + y2) / 2; c = lambda t: int(np.clip(t, 0, S - 1))
    w, h = (x2 - x1) / 4, (y2 - y1) / 4; Zc = Z[c(v - h):c(v + h) + 1, c(u - w):c(u + w) + 1]; zm = np.median(Zc); cmd = back(r, u, v, zm)
    yy, xx = np.mgrid[c(y1):c(y2) + 1, c(x1):c(x2) + 1]; P = back(r, xx.ravel() + .5, yy.ravel() + .5, Z[yy, xx].ravel()); fg = P[P[:, 2] > table_z + FG_ABOVE]
    mid = lambda X: (np.percentile(X, 5, 0) + np.percentile(X, 95, 0)) / 2
    q = fg[np.hypot(*(fg - cmd)[:, :2].T) < NEAR_R] if len(fg) else fg
    if len(q) >= MIN_PTS:
        return mid(q), {"n_fg": int(len(fg)), "n_near": int(len(q)), "fallback": False, "z_lo": float(np.percentile(q[:, 2], 5)), "z_hi": float(np.percentile(q[:, 2], 95)), "center_z_m": float(zm)}
    return cmd, {"n_fg": int(len(fg)), "n_near": int(len(q)), "fallback": True, "z_lo": float(cmd[2]), "z_hi": float(cmd[2]), "center_z_m": float(zm)}


def box_px(box1000, S):
    """Box in 0-1000 coordinates to a pixel box, or None if it is not four finite numbers."""
    try:
        b = [float(v) * S / 1000 for v in box1000]
        return b if len(b) == 4 and all(np.isfinite(b)) else None
    except (TypeError, ValueError): return None


def localise(r, Z, box1000, base_xy, far):
    """Box and depth to a target point: (point, None, details), or (None, reason, details) if any step is not plausible. base_xy: horizontal position of the robot base; far: far clipping plane of the camera (metres)."""
    S = r["size"]; info = {"estimator": ESTIMATOR}
    b = box_px(box1000, S)
    if b is None: return None, "no_box", info
    x1, y1, x2, y2 = b; x1, x2 = sorted((x1, x2)); y1, y2 = sorted((y1, y2)); info["box_px"] = [round(v, 1) for v in (x1, y1, x2, y2)]
    if x2 - x1 < MIN_BOX_PX or y2 - y1 < MIN_BOX_PX: return None, "box_too_small", info
    if x1 < -S * .05 or y1 < -S * .05 or x2 > S * 1.05 or y2 > S * 1.05: return None, "box_outside_image", info
    if (x2 - x1) * (y2 - y1) > MAX_BOX_FRAC * S * S: return None, "box_too_large", info
    sz, npk = support_z(r, Z); info["support_z"] = sz; info["support_peak_px"] = npk
    if sz is None: return None, "no_support_surface_in_depth", info
    p, ei = est_nearmid(r, Z, (x1, y1, x2, y2), sz); info.update(ei)
    if not np.all(np.isfinite(p)) or not np.isfinite(ei["center_z_m"]) or ei["center_z_m"] <= 0 or ei["center_z_m"] > 0.98 * far: return None, "no_depth", info
    info["point"] = [round(float(v), 4) for v in p]; d = float(np.hypot(p[0] - base_xy[0], p[1] - base_xy[1])); info["base_dist_xy"] = round(d, 4)
    if not (MIN_REACH_XY <= d <= MAX_REACH_XY): return None, "outside_reach", info
    if not (sz - Z_BELOW <= p[2] <= sz + Z_ABOVE): return None, "implausible_height", info
    return np.asarray(p, dtype=np.float64), None, info
