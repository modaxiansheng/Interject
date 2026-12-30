"""Qwen3.5-4B localisation server for the camera-only "vpregrasp" action (runs with PY_SUP; listens on 127.0.0.1 only).

One JSON line in, one JSON line out, one request per connection (same framing as rt_common.ask_server):
  {"mode": "ping"}                                                  -> {"ok": true, ...}
  {"mode": "phrase", "instruction": str, "rgb": <b64 raw uint8>, "shape": [H, W, 3]}
        -> {"phrase": str | null, "raw": str, "latency_s": float}   which object a gripper should grasp / approach next (free text; no object list is given)
  {"mode": "box", "phrase": str, "rgb": ..., "shape": ...}
        -> {"box": [x1, y1, x2, y2] (0-1000) | null, "raw": str, "latency_s": float}   loc_cam.QwenLoc.box, i.e. the prompt / resize / decoding used in the localisation measurement
The server only ever sees the instruction text and a camera image. It holds no simulator handle.
"""
import argparse, base64, json, os, re, socketserver, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loc_cam as L  # noqa: E402

PHRASE_PROMPT_VERSION = "vpg_phrase_v1"
PHRASE_PROMPT = ('A two-arm robot is doing this tabletop task: "%s". The image is its head camera view right now. '
                 'Which single object should a gripper move to next in order to grasp it (or to press / touch it, if the task is about that)? '
                 'Name it with the words the instruction uses for it. Answer with JSON only: {"object": "<short noun phrase>"}.')
BAD = {"", "none", "null", "n/a", "unknown", "object", "the object", "short noun phrase", "<short noun phrase>"}


def parse_phrase(s):
    m = re.search(r'"object"\s*:\s*"([^"]*)"', s)
    if not m: return None
    p = re.sub(r"\s+", " ", m.group(1)).strip().strip(".")
    return None if (p.lower() in BAD or len(p) > 80) else p


class Srv:
    def __init__(self, model):
        self.q = L.QwenLoc(model); self.n = 0

    def phrase(self, rgb, instr):
        from PIL import Image
        q = self.q; im = Image.fromarray(rgb).resize(q.size, Image.BICUBIC); t = time.time()
        msg = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": PHRASE_PROMPT % instr}]}]
        x = q.pr.apply_chat_template(msg, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False).to(q.dev)
        with q.t.no_grad(): g = q.m.generate(**x, max_new_tokens=40, do_sample=False)
        s = q.pr.batch_decode(g[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return parse_phrase(s), s, round(time.time() - t, 3)

    def handle(self, r):
        mode = r.get("mode"); self.n += 1
        if mode == "ping": return {"ok": True, "n": self.n, "phrase_prompt_version": PHRASE_PROMPT_VERSION, "box_prompt": L.PROMPT, "size": list(self.q.size)}
        rgb = np.frombuffer(base64.b64decode(r["rgb"]), dtype=np.uint8).reshape(r["shape"])
        if mode == "phrase":
            p, raw, dt = self.phrase(rgb, str(r["instruction"])); return {"phrase": p, "raw": raw[:300], "latency_s": dt}
        if mode == "box":
            b, raw, dt = self.q.box(rgb, str(r["phrase"])); return {"box": b, "raw": raw[:300], "latency_s": dt}
        return {"error": "bad mode %r" % (mode,)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--port", type=int, required=True); a = ap.parse_args()
    srv = Srv(a.model)
    z = np.zeros((240, 320, 3), np.uint8); print("warmup", srv.phrase(z, "pick up the cup"), srv.q.box(z, "cup"), flush=True)

    class H(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                line = self.rfile.readline()
                if not line.strip(): return
                t = time.time(); req = json.loads(line.decode())
                try: rep = srv.handle(req)
                except Exception as e:  # noqa: BLE001
                    rep = {"error": repr(e)[:300]}
                self.wfile.write((json.dumps(rep, ensure_ascii=False) + "\n").encode())
                print(time.strftime("%F %T"), req.get("mode"), round(time.time() - t, 2), {k: v for k, v in rep.items() if k != "raw"}, flush=True)
            except Exception as e:  # noqa: BLE001
                print("conn error", repr(e)[:200], flush=True)

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", a.port), H) as s:
        print("SERVING vpg loc on 127.0.0.1:%d pid %d" % (a.port, os.getpid()), flush=True); s.serve_forever()


if __name__ == "__main__":
    main()
