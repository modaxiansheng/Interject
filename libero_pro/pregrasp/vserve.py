"""Object localiser server for vpregrasp (Qwen3.5-4B, needs transformers; the simulator processes ask it over TCP on this machine, one JSON line each way).
It gets only the task instruction and the path of a camera RGB image, never object information from the simulator. Greedy decoding: the answer
depends only on (instruction, image).
Usage: CUDA_VISIBLE_DEVICES=<gpu> [VPG_MODEL=<Qwen3.5-4B folder, default SUP_MODEL>] python vserve.py [port, default 47851]
Request {"mode":"ping"} -> {"ok":true,...}
Request {"mode":"locate","instruction":str,"image":path of a png} ->
  {"phrase": str|null, "phrase_raw": str, "box1000": [x1,y1,x2,y2]|null, "box_raw": str, "dt_phrase": seconds, "dt_box": seconds}
"""
import json, os, re, socketserver, sys, time
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

HERE = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(os.path.dirname(HERE))
M = os.environ.get("VPG_MODEL", os.environ.get("SUP_MODEL", os.path.join(P, "checkpoints", "Qwen3.5-4B")))
PROMPT_VERSION = "vpg_prompt_v1"
PHRASE_PROMPT = ('A robot arm must do this task: "%s". The image shows the scene now. Which single object should the gripper grasp or move to next? '
                 'Answer with JSON only: {"object": "<short noun phrase copied from the task, keeping words that tell it apart such as colour, left/right or what it is next to>"}')
BOX_PROMPT = 'Locate the "%s" in the image. Answer with JSON only: {"bbox_2d": [x1, y1, x2, y2]} using coordinates normalized to 0-1000. If it is not visible answer {"bbox_2d": null}.'

pr = AutoProcessor.from_pretrained(M)
m = AutoModelForImageTextToText.from_pretrained(M, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()


def gen(im, text, n=60):
    msg = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": text}]}]
    x = pr.apply_chat_template(msg, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False).to("cuda:0"); t = time.time()
    with torch.no_grad(): g = m.generate(**x, max_new_tokens=n, do_sample=False)
    return pr.batch_decode(g[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0], round(time.time() - t, 3)


def parse_phrase(s):
    k = re.search(r'"object"\s*:\s*"([^"]{1,80})"', s)
    if not k: return None
    p = re.sub(r"\s+", " ", k.group(1)).strip(" .").lower()
    p = re.sub(r"^(the|a|an) ", "", p)
    return p if 0 < len(p) <= 60 and not p.startswith("<") else None


def locate(q):
    im = Image.open(q["image"]).convert("RGB"); ins = str(q["instruction"])
    s1, t1 = gen(im, PHRASE_PROMPT % ins.replace('"', "'"), 40); ph = parse_phrase(s1)
    out = {"phrase": ph, "phrase_raw": s1[:200], "box1000": None, "box_raw": "", "dt_phrase": t1, "dt_box": 0.0, "prompt_version": PROMPT_VERSION}
    if ph is None: return out
    s2, t2 = gen(im, BOX_PROMPT % ph, 60); b = re.search(r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)", s2)
    out.update(box1000=[float(v) for v in b.groups()] if b else None, box_raw=s2[:200], dt_box=t2); return out


class H(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            q = json.loads(self.rfile.readline().decode())
            r = {"ok": True, "model": os.path.basename(M), "prompt_version": PROMPT_VERSION, "pid": os.getpid()} if q.get("mode") == "ping" else locate(q)
        except Exception as e:  # noqa: BLE001
            r = {"error": repr(e)[:300]}
        self.wfile.write((json.dumps(r, ensure_ascii=False) + "\n").encode())


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 47851
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port), H) as srv:   # single thread: requests wait in a queue, so only one uses GPU memory at a time
        print("vpg server ready port %d model %s gpu_mem_gib %.2f" % (port, M, torch.cuda.max_memory_allocated() / 2 ** 30), flush=True); srv.serve_forever()
