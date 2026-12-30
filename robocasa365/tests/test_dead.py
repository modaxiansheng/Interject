"""worker-side dead-server test, no GPU: each failure must be SystemExit(3), never an Exception the generator could swallow."""
import types, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "collect")); import vexec_rc as VX
class S: 
    def settimeout(self, t): self.t = t
ec = types.SimpleNamespace(client=types.SimpleNamespace(client_socket=S()))
def dead(*a): raise ConnectionError("Connection closed while receiving response.")
def t(f):
    try:
        try: f()
        except Exception: return "SWALLOWED"
    except SystemExit as e: return "stops, code %s" % e.code
    return "NO ERROR"
print("policy", t(lambda: VX.loud(dead, ec)(None, "x", 0))); print("candidate", t(lambda: VX.check_cand({"llm_error": "ConnectionRefusedError"})))
