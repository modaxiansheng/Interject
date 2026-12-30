"""Supervisor server of the LIBERO-PRO closed loop (127.0.0.1 TCP, one JSON line in, one out).
  usage: CUDA_VISIBLE_DEVICES=<one GPU> UNI_TAU=<tau> [VIS_MODE=image|text] python vcl_serve.py --model <Qwen3.5-4B> [--adapter <dir with lora.pt>] --port <port>
         (started by scripts/libero_pro/06_closed_loop.sh).  --fake = CPU test double (no model; scores from VCL_FAKE_SCORES), see tests/test_closed_loop_cpu.py.
  env:   UNI_TAU (required; inf = never intervene)   VIS_MODE image (default) | text   VIS_SIDE (default 384, as in training)
         VCL_SCORE auto (default: adapter -> reward = logp(adapter) - logp(base), no adapter -> logp) | reward | logp
         VCL_PROPOSE_IMAGE 0 (default: proposer gets text only) | 1 (proposer also gets the two policy camera images)
         UNI_LOG  one JSON line per scored query        VCL_TEST_BONUS  tests only, e.g. {"pregrasp": 1000}: added to the scores of that action type;
                                                    reported in ping and in every reply; cl_vpg.py refuses such a server unless --allow-test-bonus.
         VCL_RESERVE_MIB  >0: take this much GPU memory (MiB) at start and never give it back, so workers on the same GPU cannot starve the server
         VCL_OOM_TRIES (default 4)  a request that runs out of memory is repeated inside the server before an error is returned
Requests
  ping     -> identity (adapter, modes, gate version, tau, code sha256)
  score    {"instruction", "obs": {"progress", "gripper"}, "cands": {"rephrase", "subgoal", "vpregrasp"}, "imgs": {"main": png, "wrist": png}}
           prompt = strict_lp_vpg.messages()  (THE function the training-data builder uses) ; menu = the lines validate() returns ;
           images + tokenisation + log-prob code = vis_sup_lpv.Enc / patch()  (THE code the trainer and the offline scorer use) ;
           decision = uni_gate_vpg (tau from UNI_TAU).
  propose  {"instruction", "obs", "imgs", "n_samples", "seed"} -> rephrase / subgoal proposals from the BASE model (LoRA switched off).
WHAT THE MODEL RECEIVES.  Supervisor: instruction, progress line, gripper displacement line, gripper open/closed line, candidate menu, and in image mode the two
policy camera images.  Proposer: instruction, the same three state lines, optionally the two images.  Nothing else: any other key in obs / cands / request is refused
(vcl_common.check_obs, uni_gate_vpg.strip_cands), and every prompt line must match the strict_lp_vpg whitelist."""
import argparse, gc, hashlib, json, os, socket, sys, time
H = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(H)      # P = libero_pro/
for d in (os.path.join(P, "sup"), os.path.join(P, "gate"), os.path.join(P, "pairs"), H): sys.path.insert(0, d)
os.environ.setdefault("VIS_MODE", "image")
import sup_common as SC, sup_tok as ST, strict_lp as SL, strict_lp_vpg as SV, uni_gate_vpg as UG, vcl_common as VC  # noqa: E402
import vis_sup_lpv as VS  # noqa: E402   (reads VIS_MODE / VIS_SIDE at import)

CAMS = ("main", "wrist")
PROPOSE_SYSTEM = ("You help supervise a vision-language-action robot policy that executes tabletop manipulation tasks from short English instructions. "
                  "The task instruction may be paraphrased or unusual. Using only the instruction, the progress summary%s, "
                  "propose interventions that could help the policy finish the task: "
                  "rephrase = rewritten full-task instructions in simple imperative English (like 'put the black bowl on the plate'); "
                  "subgoal = short instructions for the immediate next step. "
                  "Answer with one line of JSON only: {\"rephrase\": [...], \"subgoal\": [...]}.")
PROPOSE_LINES = SV.LINES[:4] + [__import__("re").compile(r"Proposals \(JSON\):\Z")]


def sha(): return VC.code_sha(VC.SERVE_FILES)


def model_id(d):
    """Base model identity without hashing all the weights: config + weight index contents, weight file names and sizes."""
    if not d: return "fake"
    fs = sorted(os.listdir(d)); h = {f: VC.fsha(os.path.join(d, f)) for f in fs if f.endswith(".json") and os.path.getsize(os.path.join(d, f)) < 5e7}
    return VC.canon_sha({"json": h, "weights": {f: os.path.getsize(os.path.join(d, f)) for f in fs if f.endswith(".safetensors")}})


def is_oom(e): return type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()


def img_list(q):
    """Request images -> [(camera name, path)] sorted by camera name (same order as vis_sup_lpv.img_index)."""
    im = q.get("imgs") or {}
    if set(im) - set(CAMS): raise ValueError("image keys %s not allowed" % sorted(im))
    out = [(k, str(im[k])) for k in sorted(im)]
    for _, p in out:
        if not os.path.isfile(p): raise ValueError("image file missing: %s" % p)
    return out


def propose_messages(instruction, obs, with_image):
    u = SL.strict_user(SC.build_propose_messages(instruction, obs)[1]["content"])          # would drop object-state lines (none can exist: obs is whitelisted)
    for l in u.split("\n"):
        if not any(r.match(l) for r in PROPOSE_LINES): raise ValueError("propose line not in whitelist: " + l[:100])
    return [{"role": "system", "content": PROPOSE_SYSTEM % (" and the camera images" if with_image else "")}, {"role": "user", "content": u}]


def check_request(q):
    extra = set(q) - {"mode", "instruction", "obs", "cands", "imgs", "n_samples", "seed", "temperature", "top_p", "max_new"}
    if extra: raise ValueError("request keys %s not allowed" % sorted(extra))
    VC.check_obs(q["obs"])
    if not isinstance(q["instruction"], str) or not q["instruction"].strip(): raise ValueError("instruction")


class Core:
    """Model side.  score_texts(messages, imgs, texts) -> log-prob based scores ; generate(messages, imgs, ...) -> text (base model)."""

    def __init__(self, model, adapter, score):
        import torch, train_sup as TS
        self.torch, self.TS = torch, TS; VS.img_index = lambda bench: {}           # online: images come with the request, not from the training index
        self.enc = VS.Enc(model, "lpv"); self.enc.imgs = lambda x: [tuple(t) for t in (x.get("meta") or {}).get("_imgs") or []] if VS.MODE == "image" else []
        self.mk = VS.patch(TS, self.enc)
        c = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").strip()
        if not c.isdigit(): raise SystemExit("REFUSE CUDA_VISIBLE_DEVICES=%r (set it to one GPU index)" % c)
        self.dev = torch.device("cuda:0")

        class A: pass
        a = A(); a.model = model; a.attn = "sdpa"; self.model = TS.load_model(a, torch, self.dev).eval(); self.adapter = None; self.kind = "base"
        if adapter:
            ST.load_lora(self.model, adapter); self.model.to(self.dev).eval(); self.adapter = adapter; self.kind = "lora"
        self.score_mode = ("reward" if adapter else "logp") if score == "auto" else score
        if self.score_mode == "reward" and not adapter: raise SystemExit("VCL_SCORE=reward needs an adapter")
        self.chunk = int(os.environ.get("VCL_CHUNK", "4")); self.model_id = model_id(model); self.adapter_sha = VC.fsha(os.path.join(adapter, "lora.pt")) if adapter else "base"
        self.reserve_mib = int(os.environ.get("VCL_RESERVE_MIB", "0")); self.reserve()

    def _x(self, messages, imgs): return {"messages": messages, "meta": {"id": "online", "ck": 0, "_imgs": [list(t) for t in imgs]}}

    def score_texts(self, messages, imgs, texts):
        torch, TS = self.torch, self.TS
        e = self.mk(self._x(messages, imgs), texts); ids, att, rm, _ = TS.collate([e], self.enc.pad_id, torch); ids, att, rm = ids.to(self.dev), att.to(self.dev), rm.to(self.dev)
        with torch.no_grad():
            la, _ = TS.seq_logps(self.model, ids, att, rm, torch, self.chunk); lb = None
            if self.score_mode == "reward":
                with ST.lora_off(self.model): lb, _ = TS.seq_logps(self.model, ids, att, rm, torch, self.chunk)
        la = [float(v) for v in la]; lb = [float(v) for v in lb] if lb is not None else None
        return ([x - y for x, y in zip(la, lb)] if lb else la), {"la": la, "lb": lb, "n_tokens": int(ids.shape[1])}

    def generate(self, messages, imgs, max_new, temperature, top_p, seed):
        torch = self.torch; self.enc.bench = "propose"                           # Enc.messages validates the SUPERVISOR prompt only for bench lpv; this is the proposer prompt
        try: p, extra = self.enc.prompt(self._x(messages, imgs))
        finally: self.enc.bench = "lpv"
        ids = torch.tensor([p], device=self.dev); dt = next(self.model.parameters()).dtype
        kw = {k: (v.to(self.dev).to(dt) if v.is_floating_point() else v.to(self.dev)) for k, v in extra.items()}
        g = dict(max_new_tokens=max_new, do_sample=temperature > 0, eos_token_id=self.enc.eos_id, pad_token_id=self.enc.pad_id)
        if temperature > 0: g.update(temperature=temperature, top_p=top_p, top_k=0)
        torch.manual_seed(seed)
        with torch.no_grad(), ST.lora_off(self.model): out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kw, **g)
        new = out[0, ids.shape[1]:].tolist()
        if self.enc.eos_id in new: new = new[:new.index(self.enc.eos_id)]
        return self.enc.tok.decode(new, skip_special_tokens=True)

    def mem(self): return round(self.torch.cuda.max_memory_allocated() / 2 ** 30, 2)

    def reserve(self):
        """Fill the allocator cache up to VCL_RESERVE_MIB; the block stays with this process (trim() does nothing then)."""
        need = self.reserve_mib * 2 ** 20 - self.torch.cuda.memory_reserved()
        if self.reserve_mib and need > 0: t = self.torch.empty(need, dtype=self.torch.uint8, device=self.dev); del t
        if self.reserve_mib: print("RESERVED %d MiB (allocated %d)" % (self.torch.cuda.memory_reserved() // 2 ** 20, self.torch.cuda.memory_allocated() // 2 ** 20), flush=True)

    def after_oom(self, k):
        gc.collect()
        if k or not self.reserve_mib: self.torch.cuda.empty_cache(); self.reserve()

    def trim(self):                                                                # give cached blocks back after each request (the GPU is shared)
        if not self.reserve_mib and os.environ.get("VCL_EMPTY_CACHE", "1") == "1": self.torch.cuda.empty_cache()


class FakeCore:
    """CPU test double: no model.  Scores from env VCL_FAKE_SCORES (JSON {action type: score}); proposals fixed."""
    adapter = None; kind = "fake"; score_mode = "logp"; adapter_sha = "base"; model_id = "fake"; chunk = 0; oom_left = 0

    def __init__(self): self.seen = []

    def after_oom(self, k): pass

    def score_texts(self, messages, imgs, texts):
        if self.oom_left > 0: self.oom_left -= 1; raise RuntimeError("CUDA out of memory (test)")
        t = json.loads(os.environ.get("VCL_FAKE_SCORES", "{}")); self.seen.append(("score", messages, imgs, texts))
        s = [float(t.get(json.loads(x)["action"], 0.0)) for x in texts]; return s, {"la": s, "lb": None, "n_tokens": 0}

    def generate(self, messages, imgs, max_new, temperature, top_p, seed):
        self.seen.append(("propose", messages, imgs)); return '{"rephrase": ["place the bowl onto the plate"], "subgoal": ["pick up the bowl"], "pregrasp": ["bowl_1"]}'

    def mem(self): return 0.0

    def trim(self): pass


class Supervisor:
    def __init__(self, core, tau, log=None):
        self.core = core; self.tau = tau; self.log = log; self.pimg = os.environ.get("VCL_PROPOSE_IMAGE", "0") == "1"
        self.bonus = json.loads(os.environ.get("VCL_TEST_BONUS") or "{}"); self.sha = sha()
        self.identity = {"tau": str(float(tau)), "vis_mode": VS.MODE, "vis_side": VS.SIDE, "propose_image": self.pimg, "score_mode": core.score_mode, "adapter_sha256": core.adapter_sha,
                         "test_bonus": self.bonus or None, "gate": UG.VERSION, "prompt_version": SV.PROMPT_VERSION, "score_chunk": core.chunk, "model": core.model_id, "code": self.sha}
        self.server_id = VC.canon_sha(self.identity); self.oom_tries = int(os.environ.get("VCL_OOM_TRIES", "4")); self.oom_wait = float(os.environ.get("VCL_OOM_WAIT_S", "5"))
        UG.install(self, tau, self._decide)                                       # self.decide = gated

    def _decide(self, q):
        t0 = time.time(); mode = q.get("mode", "score")
        if mode == "ping":
            return {"ok": True, "vcl": True, "adapter": self.core.adapter, "weights_kind": self.core.kind, "score_mode": self.core.score_mode, "vis_mode": VS.MODE, "vis_side": VS.SIDE,
                    "prompt_version": SV.PROMPT_VERSION, "propose_image": self.pimg, "test_bonus": self.bonus or None, "sha": self.sha, "identity": self.identity, "adapter_sha256": self.core.adapter_sha, "pid": os.getpid()}
        check_request(q)
        if mode == "propose": return self.propose(q)
        if mode != "score": raise ValueError("mode %r" % mode)
        cands = q.get("cands") or {}; imgs = img_list(q) if VS.MODE == "image" else []
        if VS.MODE == "image" and [k for k, _ in imgs] != sorted(CAMS): raise ValueError("image mode needs imgs main + wrist")
        msgs = SV.messages(q["instruction"], q["obs"], cands); texts = SV.validate(msgs)       # training-time prompt function; menu lines in prompt order
        if len(set(texts)) != len(texts): raise ValueError("duplicate menu lines")
        s, info = self.core.score_texts(msgs, imgs, texts)
        if self.bonus: s = [v + float(self.bonus.get(json.loads(t)["action"], 0.0)) for v, t in zip(s, texts)]
        j = max(range(len(s)), key=lambda i: s[i]); u = msgs[1]["content"]
        return {"action": json.loads(texts[j]), "scores": dict(zip(texts, s)), "score_mode": self.core.score_mode, "vis_mode": VS.MODE, "n_images": len(imgs),
                "n_prompt_tokens": info["n_tokens"], "logp_adapter": info["la"], "logp_base": info["lb"], "prompt_sha": hashlib.sha256((msgs[0]["content"] + "\n" + u).encode()).hexdigest()[:16],
                "prompt_user": u, "test_bonus": self.bonus or None, "gpu_mem_gib": self.core.mem(), "latency_s": round(time.time() - t0, 3)}

    def propose(self, q):
        t0 = time.time(); imgs = img_list(q) if (self.pimg and VS.MODE == "image") else []
        msgs = propose_messages(q["instruction"], q["obs"], bool(imgs))
        n = int(q.get("n_samples", 3)); temp = float(q.get("temperature", 0.8)); top_p = float(q.get("top_p", 0.95)); seed = int(q.get("seed", 0)); max_new = int(q.get("max_new", 160))
        raws = []; merged = {"rephrase": [], "subgoal": []}; nok = 0
        for i in range(n):                                                         # sample 0 greedy, the rest sampled; seed = request seed + 1009 * i
            txt = self.core.generate(msgs, imgs, max_new, 0.0 if i == 0 else temp, top_p, seed + 1009 * i); raws.append(txt)
            pr = SC.parse_proposals(txt, {})                                       # empty object table: only rephrase / subgoal can come out
            if pr is None: continue
            nok += 1
            for k in merged:
                for x in pr[k]:
                    if x not in merged[k]: merged[k].append(x)
        return {"proposals": merged, "raw": raws, "n_parse_ok": nok, "n_samples": n, "model": "base", "inputs": ["instruction", "progress text"] + (["policy camera images"] if imgs else []),
                "prompt_sha": hashlib.sha256((msgs[0]["content"] + "\n" + msgs[1]["content"]).encode()).hexdigest()[:16], "prompt_user": msgs[1]["content"], "latency_s": round(time.time() - t0, 3)}

    def handle(self, q):
        for k in range(self.oom_tries):                                            # same request, same seeds, same chunking: a repeat gives the same answer
            try: r = self.decide(q); break
            except Exception as e:  # noqa: BLE001
                if not is_oom(e) or k == self.oom_tries - 1: raise
                print("SERVER_OOM_RETRY %d %s" % (k + 1, str(e)[:160]), flush=True)
            finally: self.core.trim()
            self.core.after_oom(k); time.sleep(self.oom_wait)
        r = dict(r, server_id=self.server_id)
        if "tau" in r and abs(r["tau"]) == float("inf"): r = dict(r, tau=str(r["tau"]))        # strict JSON on the wire and in the logs
        if self.log and q.get("mode", "score") == "score":
            with open(self.log, "a") as f:
                f.write(json.dumps({"t": time.time(), "instruction": q["instruction"], "progress": q["obs"]["progress"], "imgs": q.get("imgs"), "scores": r.get("scores"), "margin": r.get("margin"),
                                    "tau": r.get("tau"), "action": r.get("action"), "raw_action": r.get("raw_action"), "latency_s": r.get("latency_s"), "prompt_sha": r.get("prompt_sha")}, ensure_ascii=False) + "\n")
        return r


def serve(sup, port):
    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.bind(("127.0.0.1", port)); srv.listen(64)
    print("SERVING 127.0.0.1:%d" % port, flush=True)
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
                rep = sup.handle(json.loads(buf.decode()))
            except Exception as e:  # noqa: BLE001   the client retries, then records the episode as program_error (never a silent continue)
                rep = {"error": repr(e)[:300]}; print("REQUEST_ERROR", repr(e)[:300], flush=True)
            try: c.sendall((json.dumps(rep, ensure_ascii=False, allow_nan=False) + "\n").encode())
            except OSError as e: print("send failed:", repr(e)[:120], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=""); ap.add_argument("--adapter", default=""); ap.add_argument("--port", type=int, required=True); ap.add_argument("--fake", action="store_true")
    a = ap.parse_args(); tau = float(os.environ["UNI_TAU"])
    if tau != tau: raise SystemExit("UNI_TAU is nan")
    core = FakeCore() if a.fake else Core(a.model, a.adapter or None, os.environ.get("VCL_SCORE", "auto"))
    sup = Supervisor(core, tau, os.environ.get("UNI_LOG"))
    print("VCL", UG.VERSION, "tau", tau, "vis_mode", VS.MODE, "score_mode", core.score_mode, "adapter", core.adapter, "propose_image", sup.pimg, "test_bonus", sup.bonus, json.dumps(sup.sha), flush=True)
    serve(sup, a.port)


if __name__ == "__main__": main()
