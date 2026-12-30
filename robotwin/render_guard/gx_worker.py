"""gx_worker.py <worker script> args... : runs g_any.py (which installs rt_guard and then runs the worker script unchanged), and records the identity of the guard in every result row
as row["render_guard"]. Rows are recognised by their fields: closed loop (digest + idx + seed), generation (cfg + proposer + code_sha + base_vpg_sha). No other output is touched."""
import hashlib, json, os, runpy, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.append(H)
import rt_guard
G = {}; _inst = rt_guard.install; _dumps = json.dumps


def install():
    h = _inst(); G.update(name="nan_origin_miss", shader_sha=h[0], official_shader_sha=h[1], code_sha={f: hashlib.sha256(open(os.path.join(H, f), "rb").read()).hexdigest()[:16] for f in ("rt_guard.py", "g_any.py", "gx_worker.py")}); return h


def is_row(o): return isinstance(o, dict) and (all(k in o for k in ("digest", "idx", "seed", "ident_sha")) or all(k in o for k in ("id", "cfg", "proposer", "code_sha", "base_vpg_sha")))
def dumps(o, *a, **k): return _dumps(dict(o, render_guard=G) if G and is_row(o) else o, *a, **k)


if __name__ == "__main__":
    rt_guard.install = install; json.dumps = dumps; sys.argv[0] = H + "/g_any.py"; runpy.run_path(sys.argv[0], run_name="__main__")
