"""Supervisor server for the RoboTwin camera-only closed loop (2026-12-24). Runs with PY_SUP, listens on 127.0.0.1 only.

  UNI_TAU=<tau> VIS_MODE=image|text [UNI_LOG=<jsonl>] CUDA_VISIBLE_DEVICES=<card> python serve_vpg_cl.py --model <Qwen3.5-4B> [--adapter <LoRA dir>] --port N
  env:  UNI_TAU   required; gate threshold (inf = never intervene, -inf = always take the best non-continue line)
        VIS_MODE  image (default): the checkpoint camera frames are put in front of the user text exactly as vis_sup_rtv.py does in training
                  text: the same code without images (the text control)
        VPGCL_SCORE     auto (default: reward = log pi_LoRA - log pi_base with an adapter, logp without) | reward | logp
        (forward chunk: fwd_chunk.FWD, the same constant as the offline scorer)
        VPGCL_PROPOSE_IMG=1   also show the camera frames to the candidate proposer (default 0: instruction + state text only)
        UNI_LOG   one JSON line per request (score and propose)
Requests (one JSON line in, one out; framing of rt_common.ask_server). Any key outside the lists below is refused (-> error, caller continues):
  ping
  score        instruction, obs (rt_common whitelist: progress counters + proprioception), cands {rephrase, subgoal, pregrasp},
               pregrasp_source ("camera" or absent), imgs [[camera name, jpeg path], ...]
               prompt  = build_pairs_vpg_rt.build_messages_vis(instruction, obs, cands)  -- the SAME function that wrote the training rows --
                         checked on every call by build_pairs_vpg_rt.check_messages; menu lines = rt_common.menu_lines
               images  = encoded by vis_sup_rtv.Enc (the training-time encoder: resize, note line, chat template)
               scoring = the offline scorer of vis_sup_rtv (mk / collate / seq_logps), then gate_vpg.choose(tau)
  propose_cam  instruction, obs (same whitelist), n_samples, seed, kinds (+ imgs, used only with VPGCL_PROPOSE_IMG=1)
               The proposer prompt is: PROPOSE_SYSTEM_STRICT of rt_common + the instruction line + rt_common.state_text(obs) + "Proposals (JSON):".
               No object list, no scene state. Base model (LoRA switched off), first sample greedy, the others temperature 0.8.
This process never talks to a simulator: it sees text, proprioception numbers and JPEG files of the policy cameras.
"""
import argparse, hashlib, json, os, socket, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); SR = os.path.dirname(HERE)
for _d in (os.path.join(SR, "pairs"), os.path.join(SR, "collect"), HERE): sys.path.insert(0, _d)
import gate_vpg as GV  # noqa: E402
import vis_sup_rtv as V  # noqa: E402  (puts libero_pro/sup on sys.path)
import rt_common as RC  # noqa: E402
import build_pairs_vpg_rt as BV  # noqa: E402  (build_messages_vis, check_messages, ALLOWED)

BENCH = "rtv"
KEYS = {"ping": {"mode"}, "score": {"mode", "instruction", "obs", "cands", "pregrasp_source", "imgs"},
        "propose_cam": {"mode", "instruction", "obs", "n_samples", "seed", "kinds", "imgs", "temperature", "top_p", "max_new"}}
PROPOSE_IMG = os.environ.get("VPGCL_PROPOSE_IMG", "0") == "1"
if "VPGCL_FWD_CHUNK" in os.environ: raise SystemExit("VPGCL_FWD_CHUNK is not supported: fwd_chunk.py is the single source")
from fwd_chunk import FWD  # noqa: E402      # menu lines per forward pass (memory only; every line is padded to the same length either way)


def _sha():
    return {f: hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest()[:16] for d, f in (
        (HERE, "serve_vpg_cl.py"), (HERE, "gate_vpg.py"), (HERE, "vis_sup_rtv.py"), (os.path.join(SR, "pairs"), "build_pairs_vpg_rt.py"), (os.path.join(SR, "collect"), "rt_common.py"))}


SHA = _sha()      # read once at start: describes the code this process is running


def propose_messages(instruction, obs):
    """Everything the proposer is given (text part)."""
    obs = RC.supervisor_view(RC.check_supervisor_obs(obs))      # a field outside the whitelist is an error, not silently dropped
    u = ['Task instruction given to the policy: "%s"' % instruction, RC.state_text(obs), "Proposals (JSON):"]
    return [{"role": "system", "content": RC.PROPOSE_SYSTEM_STRICT}, {"role": "user", "content": "\n".join(u)}]


def clean_imgs(imgs):
    out = []
    for it in imgs or []:
        k, p = it
        if not (isinstance(k, str) and isinstance(p, str) and p.lower().endswith((".jpg", ".jpeg", ".png")) and os.path.isfile(p)): raise ValueError("bad image entry %r" % (it,))
        out.append((k, p))
    return sorted(out)


class Sup:
    def __init__(self, model, adapter, dev, tau, log, score="auto"):
        import torch
        import train_sup as TS
        self.torch = torch; self.TS = TS; self.dev = torch.device(dev); self.tau = tau; self.log = log; self.model_dir = model
        V.GEN[BENCH] = []                                    # serving needs no index of the generation images: frames come with the request
        self.enc = V.Enc(model, BENCH); self.enc.imgs = lambda x: [] if V.MODE != "image" else [tuple(i) for i in x["meta"]["imgs"]]
        self.mk = V.patch(TS, self.enc)

        class A: pass
        a = A(); a.model = model; a.attn = "sdpa"
        self.m = TS.load_model(a, torch, self.dev).eval(); self.adapter = None
        if adapter:
            if not os.path.exists(os.path.join(adapter, "lora_config.json")): raise SystemExit("no lora_config.json in %s" % adapter)
            TS.ST.load_lora(self.m, adapter); self.m.to(self.dev).eval(); self.adapter = os.path.abspath(adapter)
        if score not in ("auto", "reward", "logp"): raise SystemExit("VPGCL_SCORE must be auto|reward|logp")
        self.score_mode = ("reward" if self.adapter else "logp") if score == "auto" else score
        if self.score_mode == "reward" and not self.adapter: raise SystemExit("reward scoring needs an adapter")
        self.n = 0

    # ---------------------------------------------------------------- scoring (offline scorer of vis_sup_rtv, one prompt)
    def score(self, msgs, texts, imgs):
        torch = self.torch; TS = self.TS
        e = self.mk({"messages": msgs, "meta": {"id": "serve", "ck": 0, "imgs": [list(i) for i in imgs]}}, texts)
        ids, att, rm, _ = TS.collate([e], self.enc.pad_id, torch); ids, att, rm = ids.to(self.dev), att.to(self.dev), rm.to(self.dev)
        with torch.no_grad():
            la, _ = TS.seq_logps(self.m, ids, att, rm, torch, FWD)
            if self.score_mode == "reward":
                with TS.ST.lora_off(self.m): lb, _ = TS.seq_logps(self.m, ids, att, rm, torch, FWD)
                la = la - lb
        return [float(x) for x in la], int(ids.shape[1])

    # ---------------------------------------------------------------- proposer (base model, text or text + images)
    def _gen(self, msgs, imgs, max_new, temperature, top_p, seed):
        torch = self.torch; pr = self.enc.pr
        m = [{"role": q["role"], "content": [{"type": "text", "text": q["content"]}]} for q in msgs]
        if imgs:      # same resize and note line as vis_sup_rtv.Enc.messages (that method also enforces the supervisor-prompt whitelist, so it is not called here)
            from PIL import Image
            c = []
            for _, p in imgs:
                i = Image.open(p).convert("RGB"); w, h = i.size; sc = V.SIDE / max(w, h)
                c.append({"type": "image", "image": i.resize((max(32, round(w * sc / 32) * 32), max(32, round(h * sc / 32) * 32)), Image.BICUBIC)})
            m[-1]["content"] = c + [{"type": "text", "text": V.NOTE % ", ".join(k for k, _ in imgs) + msgs[-1]["content"]}]
        kw = dict(add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        try: o = pr.apply_chat_template(m, enable_thinking=False, **kw)
        except TypeError: o = pr.apply_chat_template(m, **kw)
        dt = next(self.m.parameters()).dtype; x = {k: (v.to(self.dev).to(dt) if v.is_floating_point() else v.to(self.dev)) for k, v in o.items()}
        g = dict(max_new_tokens=max_new, do_sample=temperature > 0, eos_token_id=self.enc.eos_id, pad_token_id=self.enc.pad_id)
        if temperature > 0: g.update(temperature=temperature, top_p=top_p, top_k=0)
        torch.manual_seed(int(seed))
        with torch.no_grad(): out = self.m.generate(**x, **g)
        return pr.batch_decode(out[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    def propose(self, q):
        t0 = time.time(); msgs = propose_messages(q["instruction"], q["obs"])
        imgs = clean_imgs(q.get("imgs")) if (PROPOSE_IMG and V.MODE == "image") else []
        n = int(q.get("n_samples", 3)); temp = float(q.get("temperature", 0.8)); top_p = float(q.get("top_p", 0.95)); max_new = int(q.get("max_new", 160)); seed = int(q.get("seed", 0))
        kinds = q.get("kinds") or ["rephrase", "subgoal"]; raws = []; merged = {"rephrase": [], "subgoal": []}; nok = 0

        class Null:
            def __enter__(s): return s
            def __exit__(s, *a): return False
        with (self.TS.ST.lora_off(self.m) if self.adapter else Null()):
            for i in range(n):
                txt = self._gen(msgs, imgs, max_new, 0.0 if i == 0 else temp, top_p, seed + 1009 * i); raws.append(txt)
                pr = RC.parse_proposals(txt, {})
                if pr is None: continue
                nok += 1
                for k in merged:
                    if k not in kinds: continue
                    for x in pr[k]:
                        if x not in merged[k]: merged[k].append(x)
        return {"proposals": merged, "raw": raws, "n_parse_ok": nok, "n_samples": n, "model": "base", "proposer_input": "instruction + state text" + (" + %d images" % len(imgs) if imgs else ""),
                "prompt": msgs[1]["content"], "latency_s": round(time.time() - t0, 3)}

    # ---------------------------------------------------------------- entry
    def decide(self, q):
        t0 = time.time(); mode = q.get("mode", "score"); self.n += 1
        if mode not in KEYS: raise ValueError("unknown mode %r" % (mode,))
        extra = set(q) - KEYS[mode]
        if extra: raise ValueError("refused: keys outside the camera-only whitelist: %s" % sorted(extra))
        if mode == "ping":
            return {"ok": True, "gate": GV.VERSION, "tau": self.tau, "max_q": GV.MAX_Q, "max_i": GV.MAX_I, "vis_mode": V.MODE, "vis_side": V.SIDE, "adapter": self.adapter,
                    "score_mode": self.score_mode, "fwd_chunk": FWD, "prompt_tag": BV.PROMPT_TAG, "propose_img": PROPOSE_IMG, "sha": SHA, "n": self.n}
        if mode == "propose_cam":
            r = self.propose(q); self._log(dict(kind="propose", instruction=q["instruction"], progress=q["obs"].get("progress"), **r)); return r
        cands = GV.strip_cands(q.get("cands"), q.get("pregrasp_source")); obs = RC.supervisor_view(RC.check_supervisor_obs(q["obs"]))
        msgs = BV.build_messages_vis(q["instruction"], obs, cands); texts = RC.menu_lines(cands, BV.ALLOWED)
        try: BV.check_messages(msgs, "serve", (cands.get("pregrasp") or [None])[0])
        except SystemExit as e: raise ValueError(str(e))
        imgs = clean_imgs(q.get("imgs")) if V.MODE == "image" else []
        if V.MODE == "image" and not imgs: raise ValueError("image mode needs the checkpoint camera frames")
        s, ntok = self.score(msgs, texts, imgs); acts = [json.loads(t) for t in texts]; j, m = GV.choose(acts, s, self.tau)
        raw = acts[max(range(len(s)), key=lambda i: (s[i], -i))]
        r = {"action": acts[j], "raw_action": raw, "scores": dict(zip(texts, [round(x, 4) for x in s])), "margin": m, "tau": self.tau, "gate": GV.VERSION,
             "score_mode": self.score_mode, "vis_mode": V.MODE, "n_images": len(imgs), "prompt_tokens": ntok, "latency_s": round(time.time() - t0, 3)}
        self._log(dict(kind="score", instruction=q["instruction"], progress=obs.get("progress"), menu=texts, imgs=[p for _, p in imgs], **r)); return r

    def _log(self, rec):
        if not self.log: return
        with open(self.log, "a", encoding="utf-8") as f: f.write(json.dumps(dict(rec, t=time.time()), ensure_ascii=False) + "\n")


def serve(sup, port):
    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.bind(("127.0.0.1", port)); srv.listen(64)
    print("SERVING 127.0.0.1:%d pid %d" % (port, os.getpid()), flush=True)
    while True:
        c, _ = srv.accept()
        with c:
            buf = b""
            try:
                c.settimeout(60)
                while not buf.endswith(b"\n"):
                    d = c.recv(65536)
                    if not d: break
                    buf += d
                if not buf.strip(): continue
                rep = sup.decide(json.loads(buf.decode()))
                sup.torch.cuda.empty_cache()                 # give the activation memory back between requests (the card is shared)
            except Exception as e:  # noqa: BLE001
                rep = {"error": repr(e)[:300], "action": {"action": "continue"}}; print(time.strftime("%F %T"), "ERROR", rep["error"], flush=True)
            try: c.sendall((json.dumps(rep, ensure_ascii=False) + "\n").encode())
            except OSError as e: print("send failed:", repr(e)[:120], flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--adapter", default=""); ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--query", default="", help="answer one request from a JSON file and exit (test)")
    a = ap.parse_args()
    if "UNI_TAU" not in os.environ: raise SystemExit("UNI_TAU is required")
    tau = float(os.environ["UNI_TAU"])
    if tau != tau: raise SystemExit("UNI_TAU is nan")
    cvd = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").strip()
    if cvd not in tuple(str(i) for i in range(int(os.environ.get("C_NGPU", "8")))): raise SystemExit("REFUSE: CUDA_VISIBLE_DEVICES must be one card number below C_NGPU, got %r" % cvd)
    sup = Sup(a.model, a.adapter or None, "cuda:0", tau, os.environ.get("UNI_LOG") or "", os.environ.get("VPGCL_SCORE", "auto"))
    print("VPG_CL_SERVER", json.dumps(sup.decide({"mode": "ping"})), flush=True)
    if a.query: print(json.dumps(sup.decide(json.load(open(a.query))), ensure_ascii=False))
    if a.port: serve(sup, a.port)


if __name__ == "__main__":
    main()
