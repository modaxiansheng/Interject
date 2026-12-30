"""Qwen3.5-4B localiser for RoboCasa vpregrasp. Input: instruction text + left/right camera RGB paths. Nothing from the simulator.
Reuses libero_pro/pregrasp/vserve.py unchanged (model loading, box prompt = the measurement prompt, greedy). usage: VPG_MODEL=<dir> python vserve_rc.py <port>"""
import json, os, re, socketserver, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../libero_pro/pregrasp"))
import torch, vserve as V
from PIL import Image
PHRASE = ('A robot arm must do this task: "%s". The two images show the scene now from the left and the right camera. Which single object should the gripper grasp or move to next? '
          'Answer with JSON only: {"object": "<short noun phrase copied from the task>"}')
VERSION = "vpg_rc_prompt_v2"


PRE = '{"object": "'   # the answer is started for the model: without it two-image prompts often got prose instead of JSON (11 of the first 36 checkpoints of a test run)


def ask(ims, text, n, pre=""):
    ms = [{"role": "user", "content": [{"type": "image", "image": i} for i in ims] + [{"type": "text", "text": text}]}]
    if pre:
        t = V.pr.apply_chat_template(ms, add_generation_prompt=True, tokenize=False, enable_thinking=False); x = V.pr(text=[t + pre], images=ims, return_tensors="pt").to("cuda:0")
    else: x = V.pr.apply_chat_template(ms, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False).to("cuda:0")
    with torch.no_grad(): g = V.m.generate(**x, max_new_tokens=n, do_sample=False)
    return pre + V.pr.batch_decode(g[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def locate(q):
    t = time.time(); im = {k: Image.open(q[k]).convert("RGB").resize((768, 768), Image.BICUBIC) for k in ("left", "right")}
    s = ask([im["left"], im["right"]], PHRASE % str(q["instruction"]).replace('"', "'"), 24, PRE); ph = V.parse_phrase(s); o = {"phrase": ph, "phrase_raw": s[:200], "box": {}, "box_raw": {}, "prompt_version": VERSION}
    for k in im if ph else ():
        a = ask([im[k]], V.BOX_PROMPT % ph, 60); r = re.search(r"\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)", a); o["box"][k] = [float(v) for v in r.groups()] if r else None; o["box_raw"][k] = a[:120]
    o["dt"] = round(time.time() - t, 3); return o


class H(socketserver.StreamRequestHandler):
    def handle(self):
        try: q = json.loads(self.rfile.readline().decode()); r = {"ok": True, "prompt_version": VERSION} if q.get("mode") == "ping" else locate(q)
        except Exception as e: r = {"error": repr(e)[:300]}  # noqa: BLE001  (client stops the worker on this)
        self.wfile.write((json.dumps(r, ensure_ascii=False) + "\n").encode())


if __name__ == "__main__":
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", int(sys.argv[1])), H) as s: s.request_queue_size = 64; print("SERVING vpg_rc localiser", sys.argv[1], flush=True); s.serve_forever()
