"""Launcher of the fixed generator: the UNCHANGED vqueue.py, executed in memory with worker = gen_fix.py (instead of gen_vpg_rc.py). Output folder: $INTERJECT_DATA/robocasa365/<VR_NAME>.
Same environment variables as vqueue.py (VR_NAME VR_JOBS VR_NSHARD [VR_XR_PER_GPU VR_WORKERS_PER_GPU VR_MAX_HOURS]); VR_JOBS must be an absolute path.
A shard that ended RFX_RETRY + 1 times with an unrepaired render fault (marker RENDER_FAULT_PERSISTENT.<shard>) stops the whole queue with exit 9; all other exits as in vqueue.py."""
import os, sys
from pathlib import Path
H = Path(__file__).resolve().parent; RCD = H; SRC = H / "vqueue.py"
assert os.path.isabs(os.environ["VR_JOBS"])
ns = {"__name__": "vqueue_unchanged", "__file__": str(H / "vqueue.py"), "__builtins__": __builtins__}; exec(compile(SRC.read_text(), str(SRC), "exec"), ns); assert ns["H"] == H and ns["RCD"] == RCD and ns["O"] == Path(os.environ["INTERJECT_DATA"]) / "robocasa365" / os.environ["VR_NAME"]
spawn0, pack0, done0, say, O = ns["spawn"], ns["pack"], ns["done"], ns["say"], ns["O"]; PF = []; SEEN = set()


def spawn(cmd, env, log, cwd=RCD):
    c = [str(x) for x in cmd]; c[2] = {str(H / "gen_vpg_rc.py"): str(H / "gen_fix.py")}.get(c[2], c[2]); return spawn0(c, env, log, cwd)


def pack(k, d):
    pack0(k, d)
    if (O / ("RENDER_FAULT_PERSISTENT.%d" % k)).exists() and k not in SEEN: SEEN.add(k); PF.append(k)


def done():
    if PF: k = PF[:]; PF.clear(); say("RENDER_FAULT_PERSISTENT shards", k, "-> stopping the queue, exit 9"); raise SystemExit(9)
    return done0()


ns.update(spawn=spawn, pack=pack, done=done)
if __name__ == "__main__": sys.exit(ns["main"]())
