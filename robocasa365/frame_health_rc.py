"""Cheap frame health check on the arrays the policy / the depth code receives. No simulator truth, no GL calls: usable in every arm (baseline and method alike).
    why = frame_health(rgb={"agentview_left": a, "agentview_right": b, "eye_in_hand": c}, depth={"left": d})     # [] = healthy
Rules: depth not finite or outside [0, 1]; neighbour-difference noise above NOISE_THR on cameras whose name contains "agentview" only (wire racks in the wrist camera are
legitimately high); two cameras with the same picture (>= 98 % equal pixels); a picture that is >= 98 % one colour (np.empty on fresh pages is zero).
    out = checked(render, tries=3)   # render() -> (rgb dict, depth dict or None). Renders again while bad; still bad -> RenderFault (SystemExit 7: `except Exception` cannot swallow it).
This check cannot see a stale picture that looks plausible (an old frame of the same camera). The exact check is render_fix_rc.install_check() (known fill in the read buffer)."""
import numpy as np
NOISE_THR = 10.0; UNIFORM_THR = 0.98; SAME_THR = 0.98
_W = np.array([0.299, 0.587, 0.114], np.float32)


class RenderFault(SystemExit):
    def __init__(self, what): print("RENDER_FAULT", what, flush=True); super().__init__(7)


def noise(img):
    g = np.asarray(img, np.float32); g = g @ _W if g.ndim == 3 else g
    return float((np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean()) / 2)


def _uniform(a):
    """share of pixels with the colour of the centre pixel or of the last pixel (an unwritten buffer on fresh pages is zero except a few bytes at its start)"""
    p = a.reshape(-1, a.shape[-1]) if a.ndim == 3 else a.reshape(-1, 1)
    return max(float((p == p[len(p) // 2]).all(-1).mean()), float((p == p[-1]).all(-1).mean()))


def frame_health(rgb=None, depth=None, noise_thr=NOISE_THR, uniform_thr=UNIFORM_THR, same_thr=SAME_THR):
    why = []; rgb = {k: np.asarray(v) for k, v in (rgb or {}).items()}; ks = list(rgb)
    for k in ks:
        a = rgb[k]; u = _uniform(a) if a.size else 0.0
        if u >= uniform_thr: why.append("uniform:%s:%.3f" % (k, u))
        elif "agentview" in k:
            n = noise(a)
            if n > noise_thr: why.append("noise:%s:%.1f" % (k, n))
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            a, b = rgb[ks[i]], rgb[ks[j]]
            if a.shape == b.shape and a.size and float((a == b).all(-1).mean()) >= same_thr: why.append("identical:%s=%s" % (ks[i], ks[j]))
    for k, d in (depth or {}).items():
        d = np.asarray(d)
        if not bool(np.all((d >= 0) & (d <= 1))): why.append("depth_out_of_range:" + k)   # NaN fails the comparison too
    return why


def checked(render, tries=3, log=print):
    why = []
    for n in range(tries):
        rgb, depth = render(); why = frame_health(rgb, depth)
        if not why: return rgb, depth
        log("FRAME_BAD", {"try": n, "why": why})
    raise RenderFault(why)
