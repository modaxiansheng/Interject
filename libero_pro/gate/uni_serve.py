"""Server of the text supervisor with the gate: uni_serve.py lp <folder of infer_sup.py> [arguments of infer_sup.py...]
Environment: UNI_TAU (required; inf = never intervene), UNI_LOG (optional: one JSON line per scored request).
Patches in this process only: the gate (uni_gate) is installed, and the scoring and proposal prompts pass through strict_lp.
The image supervisor with the camera-based pregrasp is served by closed_loop/vcl_serve.py."""
import hashlib, importlib, json, os, sys, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import uni_gate as UG, strict_lp as SL  # noqa: E402
ENTRY = {"lp": "infer_sup"}


def sha(): return {f: hashlib.sha256(open(os.path.join(H, f), "rb").read()).hexdigest()[:16] for f in ("uni_gate.py", "strict_lp.py", "uni_serve.py")}


def patch_lp(SC):
    bm, bp = SC.build_messages, SC.build_propose_messages

    def build_messages(instruction, obs, cands=None, menu=True, goal_status=False, oracle=None):
        if goal_status or oracle is not None: raise ValueError("privileged input refused")
        return SL.strict_messages(bm(instruction, obs, UG.strip_cands(cands), menu))

    def build_propose_messages(instruction, obs, goal_status=False, oracle=None):
        if goal_status or oracle is not None: raise ValueError("privileged input refused")
        m = bp(instruction, obs); return [dict(x, content=SL.strict_user(x["content"])) if x["role"] == "user" else x for x in m]
    SC.build_messages, SC.build_propose_messages = build_messages, build_propose_messages


def gated(base, tau, log):
    class Gated(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k); inner = super().decide
            UG.install(self, tau, inner); d = self.decide

            def decide(q):
                r = d(q)
                if q.get("mode") == "ping": return dict(r, uni_sha=sha())
                if log and q.get("mode", "score") == "score":
                    with open(log, "a") as f: f.write(json.dumps({"t": time.time(), "instruction": q["instruction"], "progress": q["obs"].get("progress"), "scores": r.get("scores"),
                                                                  "margin": r.get("margin"), "tau": tau, "action": r.get("action"), "raw_action": r.get("raw_action")}, ensure_ascii=False) + "\n")
                return r
            self.decide = decide
    return Gated


def main():
    bench, root = sys.argv[1:3]; tau = float(os.environ["UNI_TAU"]); root = os.path.abspath(root)
    if tau != tau: raise SystemExit("UNI_TAU is nan")
    sys.path.insert(1, root); sys.argv = [os.path.join(root, ENTRY[bench] + ".py")] + sys.argv[3:]
    m = importlib.import_module(ENTRY[bench]); IS = m
    if bench == "lp": patch_lp(IS.SC)
    host, name = IS, "Supervisor"
    setattr(host, name, gated(getattr(host, name), tau, os.environ.get("UNI_LOG")))
    print("UNI", UG.VERSION, bench, "tau", tau, json.dumps(sha()), flush=True)
    if os.environ.get("UNI_IMPORT_ONLY"): return m, IS
    (m.main if hasattr(m, "main") else IS.main)()


if __name__ == "__main__": main()
