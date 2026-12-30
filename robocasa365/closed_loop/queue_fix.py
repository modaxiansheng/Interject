"""Launcher of the fixed closed loop, all arms: the UNCHANGED queue_rule.py, executed in memory;
output = $INTERJECT_RUNS/robocasa365/<RCV_RUN>/<RCV_ARM> and every worker = run_fix.py (instead of run_rcv.py / run_rule.py). Servers are the unchanged ones.
Same environment variables as queue_rule.py. RCV_RULE may also be stall_retry_any (see run_fix.py). Exits as queue_rule.py; a persistent render fault = worker LOUD_STOP = exit 6."""
import os, sys
from pathlib import Path
H = Path(__file__).resolve().parent; RCD = H.parent / "collect"; SRC = H / "queue_rule.py"; E = os.environ; TAG = E.get("RCV_RULE", ""); NEW = TAG == "stall_retry_any"
if NEW: E["RCV_RULE"] = "stall_retry"      # only to pass the list of names in the unchanged file; the real tag is set right below
ns = {"__name__": "queue_rule_unchanged", "__file__": str(H / "queue_rule.py"), "__builtins__": __builtins__}; exec(compile(SRC.read_text(), str(SRC), "exec"), ns); assert ns["H"] == H and ns["RCD"] == RCD and ns["O"] == Path(E["INTERJECT_RUNS"]) / "robocasa365" / E["RCV_RUN"] / E["RCV_ARM"]
if NEW: E["RCV_RULE"] = ns["RULE"] = TAG
spawn0 = ns["spawn"]; OLD = (str(H / "run_rule.py"), str(ns["V"] / "run_rcv.py"))


def spawn(c, env, log, cwd):
    c = [str(x) for x in c]; c[2] = str(H / "run_fix.py") if c[2] in OLD else c[2]; return spawn0(c, env, log, cwd)


ns["spawn"] = spawn
if __name__ == "__main__": x = ns["main"](); ns["say"]("EXIT", x); sys.exit(x)
