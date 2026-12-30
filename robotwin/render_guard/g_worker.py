"""g_worker.py <cl_vpg_rt.py> args... : the closed-loop worker with the guarded ray-tracing shader (rt_guard: path rays with a NaN origin go straight to the miss shader). Nothing else is changed.
Every new row carries render_guard = {name, shader_sha, official_shader_sha, code_sha}; HD_STACK (optional) = file for a Python stack dump on SIGUSR1."""
import faulthandler, hashlib, json, os, signal, sys
H = os.path.dirname(os.path.abspath(__file__)); W = os.path.abspath(sys.argv[1]); sys.argv = sys.argv[1:]; sys.path[0] = os.path.dirname(W); sys.path.append(H)
faulthandler.register(signal.SIGUSR1, all_threads=True)
import rt_guard
_h = rt_guard.install()
G = {"name": "nan_origin_miss", "shader_sha": _h[0], "official_shader_sha": _h[1], "code_sha": {f: hashlib.sha256(open(os.path.join(H, f), "rb").read()).hexdigest()[:16] for f in ("rt_guard.py", "g_worker.py")}}
import cl_vpg_rt as M
if os.path.abspath(M.__file__) != W: raise SystemExit("REFUSE: imported %s, wanted %s" % (M.__file__, W))


class J:
    """json as seen by cl_vpg_rt; adds the render_guard field to result rows (the only rows with both digest and idx)."""
    def __getattr__(self, k): return getattr(json, k)
    def dumps(self, o, **k): return json.dumps(dict(o, render_guard=G) if isinstance(o, dict) and "digest" in o and "idx" in o else o, **k)


M.json = J(); M.main()
