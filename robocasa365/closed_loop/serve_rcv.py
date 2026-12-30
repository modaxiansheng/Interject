"""Supervisor server for the RoboCasa365 closed loop with the camera pregrasp (127.0.0.1, one JSON line in / out).
Model code = vcl_serve.Core (LIBERO closed loop) -> vis_sup_lpv: the same encoder and log-prob code as the trainer / offline scorer. Prompt = strict_rc_vpg.messages (same function as the pair builder). Gate = uni_gate_vpg.choose.
usage: CUDA_VISIBLE_DEVICES=<g> UNI_TAU=<x|inf|-inf> VIS_MODE=image|text python serve_rcv.py --model <Qwen> [--adapter <dir>] --port <p>      RCV_TEST_BONUS='{"pregrasp": 1000}' tests only (reported in the identity)
score request: instruction, obs (strict_rc_vpg.OBS_KEYS), cands (rephrase / subgoal / vpregrasp), imgs (3 policy cameras). Any other key is an error. Proposals come from the separate base-model server rc_infer.py, as in data generation."""
import argparse, hashlib, json, math, os, sys, time
H = os.path.dirname(os.path.abspath(__file__)); RCD = os.path.dirname(H); T = os.path.join(RCD, "pairs"); C = os.path.dirname(RCD); UNI = os.path.join(C, "libero_pro")
sys.path[:0] = [T, os.path.join(UNI, "closed_loop"), os.path.join(UNI, "pairs"), os.path.join(UNI, "gate")]
import strict_rc_vpg as SV  # noqa: E402
sys.modules["strict_lp_vpg"] = SV
import vcl_serve as VCS, uni_gate_vpg as UG  # noqa: E402
VS, VC = VCS.VS, VCS.VC; CAMS = ("agentview_left", "agentview_right", "eye_in_hand")
FILES = [os.path.join(T, "strict_rc_vpg.py"), os.path.abspath(__file__), os.path.join(RCD, "collect/rc_common.py")] + [os.path.join(UNI, f) for f in ("closed_loop/vcl_serve.py", "closed_loop/uni_gate_vpg.py", "pairs/vis_sup_lpv.py")] + [os.path.join(UNI, "sup", f) for f in ("train_sup.py", "sup_tok.py")]
fsha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


class Sup:
    def __init__(s, core, tau):
        s.core, s.tau = core, tau; s.bonus = json.loads(os.environ.get("RCV_TEST_BONUS") or "{}")
        s.identity = {"tau": str(float(tau)), "vis_mode": VS.MODE, "vis_side": VS.SIDE, "score_mode": core.score_mode, "adapter_sha256": core.adapter_sha, "model": core.model_id, "chunk": core.chunk, "test_bonus": s.bonus or None,
                      "gate": UG.VERSION, "max_q": UG.MAX_Q, "max_i": UG.MAX_I, "prompt_version": SV.PROMPT_VERSION, "code": {os.path.relpath(f, C): fsha(f) for f in FILES}}
        s.server_id = VC.canon_sha(s.identity)

    def handle(s, q):
        if q.get("mode") == "ping": return {"ok": True, "server_id": s.server_id, "identity": s.identity}
        if q.get("mode") != "score" or set(q) != {"mode", "instruction", "obs", "cands", "imgs"}: raise ValueError("request keys / mode %s" % sorted(q))
        t = time.time(); SV.check_obs(q["obs"]); im = []
        if VS.MODE == "image":
            if set(q["imgs"]) != set(CAMS) or not all(os.path.isfile(p) for p in q["imgs"].values()): raise ValueError("three camera images needed")
            im = [(k, q["imgs"][k]) for k in sorted(CAMS)]
        m = SV.messages(q["instruction"], q["obs"], q["cands"]); X = SV.validate(m)
        for k in range(3):
            try: sc, info = s.core.score_texts(m, im, X); break
            except Exception as e:  # noqa: BLE001
                if not VCS.is_oom(e) or k == 2: raise
                print("OOM_RETRY", flush=True)
            s.core.after_oom(k); time.sleep(5)
        s.core.trim(); sc = [v + float(s.bonus.get(json.loads(x)["action"], 0)) for v, x in zip(sc, X)]
        if len(sc) != len(X) or not all(math.isfinite(v) for v in sc): raise ValueError("bad scores")
        A = [json.loads(x) for x in X]; j, mg = UG.choose(A, sc, s.tau)
        return {"action": A[j], "scores": dict(zip(X, sc)), "margin": mg, "tau": str(float(s.tau)), "server_id": s.server_id, "n_images": len(im), "n_tokens": info["n_tokens"], "prompt_user": m[1]["content"],
                "prompt_sha": hashlib.sha256((m[0]["content"] + "\n" + m[1]["content"]).encode()).hexdigest()[:16], "latency_s": round(time.time() - t, 3)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--adapter", default=""); ap.add_argument("--port", type=int, required=True); a = ap.parse_args(); tau = float(os.environ["UNI_TAU"])
    if tau != tau: raise SystemExit("UNI_TAU is nan")
    s = Sup(VCS.Core(a.model, a.adapter or None, "auto"), tau); print("IDENTITY", json.dumps(s.identity), flush=True); VCS.serve(s, a.port)
