"""CPU test of the loud stops of run_rcv.py (no simulator, no GPU)."""
import json, os, socketserver, sys, threading
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "closed_loop")); import run_rcv as W
o = {"progress": dict(step=96, cap=600, n_vla_calls=6, eef_move_cm_48=1.2, eef_move_cm_96=12.3, base_move_cm_96=.01, n_gripper_switch=1), "gripper": dict(closed=False, width=.08), "eef": [.2, -.1, .5]}; c = {"rephrase": ["a b"], "subgoal": [], "vpregrasp": ["dish brush"]}
menu = W.SV.validate(W.SV.messages("Pick the dish brush.", o, c)); S = dict(zip(menu, [0., 1., 2., 3.])); si = lambda t: {"server_id": "x", "identity": {"tau": t}}
def t(name, f, want):
    try: r = f()
    except SystemExit as e: r = "exit %s" % e.code
    print("PASS" if r == want else "FAIL", name, "->", r); ok.append(r == want)
ok = []; ck = lambda act, tau, sc=S, m=3.: W.check_decision({"server_id": "x", "action": act, "scores": sc, "margin": m}, "Pick the dish brush.", o, c, si(tau)); A = {"action": "pregrasp", "object": "dish brush"}
t("valid pregrasp", lambda: ck(A, "0.0"), A); t("tau inf continue", lambda: ck({"action": "continue"}, "inf"), {"action": "continue"}); t("unknown action", lambda: ck({"action": "dance"}, "0.0"), "exit 4"); t("no action", lambda: ck(None, "0.0"), "exit 4")
t("unlisted object", lambda: ck({"action": "pregrasp", "object": "mug"}, "0.0"), "exit 4"); t("server ignores tau", lambda: ck(A, "inf"), "exit 4"); t("scores missing", lambda: ck(A, "0.0", {}), "exit 4"); t("dead port", lambda: W.ask("s", 9, {"mode": "ping"}), "exit 3")
def serve(b):
    class Hd(socketserver.StreamRequestHandler):
        def handle(s): s.rfile.readline(); s.wfile.write(b)
    v = socketserver.TCPServer(("127.0.0.1", 0), Hd); threading.Thread(target=v.serve_forever, daemon=True).start(); return v.server_address[1]
t("server error reply", lambda: W.ask("s", serve(b'{"error": "boom", "action": {"action": "continue"}}\n'), {}), "exit 3"); t("empty reply", lambda: W.ask("s", serve(b""), {}), "exit 3")
sys.exit(0 if all(ok) else 1)
