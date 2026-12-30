"""Inference for the text supervisor; in the RoboCasa365 pipeline it is the candidate server of the branch collection (started through rc_infer.py). Requests (mode):
  score     score every candidate action (continue / retry / menu candidates) and return the best. Score (--score):
              reward = logp(action text | prompt) - logp_ref (the model with LoRA off), the implicit reward of DPO;
              logp   = logp only.
            --score auto (default) reads train_meta.json of the adapter (adapter folder or its parent): sft -> logp, dpo / dpo_sft / rank -> reward;
            reward if there is no such file (same as logp without an adapter).
  generate  greedy generation of one JSON line (may contain an instruction / subgoal / object that is not in the menu); if it cannot be parsed the action is continue and parse_ok=false.
  propose   candidate proposals: input = instruction + state text (rc_common.build_propose_messages); the base model (LoRA off) is sampled n_samples times;
            the answers are parsed, checked and merged into {"rephrase", "subgoal", "pregrasp"}.
  ping      health check.
Usage: python infer_sup.py --model <Qwen3.5-4B folder> [--adapter <folder with lora.pt>] (--query q.json | --port N | --eval-groups groups.jsonl)
  server: listens on 127.0.0.1 only; one JSON request per line, one JSON line back; simulator processes call it with sup_common.ask_server(port, payload).
This is an earlier version of libero_pro/sup/infer_sup.py; it scores all candidates in one forward pass and has no warm-up (see README.md, "Two versions of infer_sup.py").
--adapter may also be epoch_N_full/ of train_sup.py --full (or its model_state.pt): the full weights go into the supervisor and an untrained copy of --model is the reference (twice the memory).
GPU: set CUDA_VISIBLE_DEVICES to one card (cuda:0 is used; --gpu may be left out or must be the same number); if it is not set, --gpu gives the physical number, or cpu.
      After loading, nvidia-smi pmon is used to check that this process is only on that card (otherwise exit with WRONG_GPU). Memory: about 9 to 10 GB for 4B in bf16.
"""
import argparse, json, os, socket, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sup_common as SC  # noqa: E402
import sup_tok as ST  # noqa: E402

REWARD_LOSSES = ("dpo", "dpo_sft", "rank")


def adapter_train_meta(adapter):
    """train_meta.json in the adapter folder or its parent (train_sup.py writes it to the output root; adapters are in final/ or epoch_N/)."""
    for d in (adapter, os.path.dirname(os.path.abspath(adapter.rstrip("/")))):
        p = os.path.join(d, "train_meta.json")
        if os.path.exists(p):
            try: return json.load(open(p)), p
            except ValueError: return None, p
    return None, None


def full_state_path(adapter):
    """Path of model_state.pt if --adapter points to the full weights of a --full run (folder or file), else None."""
    if not adapter: return None
    if os.path.isfile(adapter) and adapter.endswith(".pt"): return adapter
    p = os.path.join(adapter, "model_state.pt")
    return p if os.path.isfile(p) else None


def load_full_state(model, path, torch):
    """Load the state dict (bf16) saved by train_sup --full into model (same structure); keys must match (a tied lm_head may be missing)."""
    sd = torch.load(path, map_location="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    tied = bool(getattr(getattr(model, "config", None), "tie_word_embeddings", False))
    missing = [k for k in missing if not (tied and k.endswith("lm_head.weight"))]
    if missing or unexpected: raise RuntimeError("full weights do not match the model: missing %s unexpected %s" % (missing[:5], list(unexpected)[:5]))
    return len(sd)


def resolve_score_mode(score, adapter):
    """Returns (score mode, explanation)."""
    if score != "auto": return score, "explicit --score %s" % score
    if not adapter: return "logp", "auto: no adapter (base model) -> logp"
    meta, p = adapter_train_meta(os.path.dirname(adapter) if os.path.isfile(adapter) else adapter)
    loss = ((meta or {}).get("args") or {}).get("loss")
    if loss == "sft": return "logp", "auto: %s loss=sft -> logp" % p
    if loss in REWARD_LOSSES: return "reward", "auto: %s loss=%s -> reward" % (p, loss)
    return "reward", "auto: train_meta.json not found or no loss (%s) -> reward" % p


class Supervisor:
    def __init__(self, model_dir, adapter=None, device="cpu", score="auto", tiny_model=None, tokenizer=None):
        import torch
        self.torch = torch; self.dev = torch.device(device)
        self.tok = ST.Tok(tokenizer or model_dir)
        if tiny_model is not None: self.model = tiny_model
        else:
            self.model = self._load_base(model_dir)
        self.adapter = None; self.kind = "base"; self.ref = None
        fsp = full_state_path(adapter)
        if fsp:   # full weights of --full: keep an untrained base as the reference (for reward and propose), then load the full weights into the supervisor
            import copy
            if tiny_model is not None: self.ref = copy.deepcopy(self.model)
            else: self.ref = self._load_base(model_dir)
            self.ref.eval()
            for p_ in self.ref.parameters(): p_.requires_grad_(False)
            n = load_full_state(self.model, fsp, torch); self.adapter = adapter; self.kind = "full"
            print("loaded full weights %s (%d tensors); reference = untrained base %s" % (fsp, n, "tiny" if tiny_model is not None else model_dir), flush=True)
        elif adapter:
            if os.path.exists(os.path.join(adapter, "lora_config.json")): ST.load_lora(self.model, adapter); self.adapter = adapter; self.kind = "lora"
            else: raise SystemExit("the adapter folder has neither lora_config.json nor model_state.pt: %s" % adapter)
        self.use_hf_generate = True; self.decoder = None; self.decoder_err = None
        self.score_mode, self.score_why = resolve_score_mode(score, self.adapter)
        print("score mode:", self.score_mode, "|", self.score_why, flush=True)
        self.model.eval()

    def _load_base(self, model_dir):
        import transformers
        torch = self.torch; kw = dict(torch_dtype=torch.bfloat16, attn_implementation="sdpa")
        try: m = transformers.AutoModelForCausalLM.from_pretrained(model_dir, **kw)
        except (ValueError, KeyError): m = transformers.AutoModelForImageTextToText.from_pretrained(model_dir, **kw)
        return m.to(self.dev)

    def _logps(self, prompt, resps, model=None):
        torch = self.torch; model = model if model is not None else self.model
        seqs = [prompt + r for r in resps]; T = max(map(len, seqs))
        ids = torch.full((len(seqs), T), self.tok.pad_id, dtype=torch.long); att = torch.zeros_like(ids); rm = torch.zeros(ids.shape)
        for i, s in enumerate(seqs): ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1; rm[i, len(prompt):len(s)] = 1
        ids, att, rm = ids.to(self.dev), att.to(self.dev), rm.to(self.dev)
        with torch.no_grad():
            lg = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
            lp = torch.log_softmax(lg, -1).gather(-1, ids[:, 1:, None]).squeeze(-1)
        return (lp * rm[:, 1:]).sum(-1)

    def score(self, messages, texts, max_len=1536):
        p, rs, _ = ST.encode_example(self.tok, messages, texts, max_len)
        lp = self._logps(p, rs)
        if self.score_mode == "reward" and self.kind == "full":
            lp = lp - self._logps(p, rs, self.ref)   # reference = untrained base
        elif self.score_mode == "reward" and self.kind == "lora":
            with ST.lora_off(self.model): lp = lp - self._logps(p, rs)
        return [float(x) for x in lp]

    def _decode(self, messages, max_new, temperature=0.0, top_p=1.0, seed=0, model=None):
        """Decode one answer. First with generate() of transformers (KV cache, fast); if that fails, token by token without cache (slow, but independent of implementation details).
        temperature=0 is greedy; >0 samples with top_p and a fixed seed (reproducible)."""
        torch = self.torch; model = model if model is not None else self.model
        ids = torch.tensor([self.tok.encode(self.tok.render(messages))], device=self.dev)
        if self.use_hf_generate:
            try:
                torch.manual_seed(seed)
                kw = dict(max_new_tokens=max_new, do_sample=temperature > 0, eos_token_id=self.tok.eos_id, pad_token_id=self.tok.pad_id)
                if temperature > 0: kw.update(temperature=temperature, top_p=top_p, top_k=0)
                with torch.no_grad(): out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kw)
                new = out[0, ids.shape[1]:].tolist()
                if self.tok.eos_id in new: new = new[:new.index(self.tok.eos_id)]
                self.decoder = "hf_generate"; return self.tok.decode(new)
            except Exception as e:  # noqa: BLE001
                self.use_hf_generate = False; self.decoder_err = repr(e)[:200]
                print("generate() is not available, using the token-by-token loop:", self.decoder_err, flush=True)
        self.decoder = "loop"; out = []; gen = torch.Generator().manual_seed(int(seed))
        with torch.no_grad():
            for _ in range(max_new):
                lg = model(input_ids=ids).logits[0, -1].float()
                if temperature <= 0: nxt = int(lg.argmax())
                else:
                    pr = torch.softmax(lg / temperature, -1).cpu(); sp, si = torch.sort(pr, descending=True)
                    keep = (torch.cumsum(sp, 0) - sp) < top_p; sp = sp * keep; sp = sp / sp.sum()
                    nxt = int(si[int(torch.multinomial(sp, 1, generator=gen))])
                if nxt == self.tok.eos_id: break
                out.append(nxt); ids = torch.cat([ids, torch.tensor([[nxt]], device=self.dev)], 1)
        return self.tok.decode(out)

    def generate(self, messages, max_new=64):
        return self._decode(messages, max_new)

    def propose(self, q):
        """Candidate proposals from the base model (LoRA adapter off; with full weights the separately loaded untrained base). Returns {"proposals", "raw", "n_parse_ok"}."""
        t0 = time.time()
        obs = q["obs"]; dmap = (obs.get("scene") or {}).get("names") or {}
        msgs = SC.build_propose_messages(q["instruction"], obs, goal_status=bool(q.get("goal_status")), oracle=q.get("oracle") if q.get("goal_status") else None)
        n = int(q.get("n_samples", 3)); temp = float(q.get("temperature", 0.8)); top_p = float(q.get("top_p", 0.95)); max_new = int(q.get("max_new", 160))
        seed = int(q.get("seed", 0))
        raws = []; merged = {"rephrase": [], "subgoal": [], "pregrasp": []}; nok = 0
        use_ad = bool(self.adapter and q.get("use_adapter"))
        ctx = ST.lora_off(self.model) if (self.kind == "lora" and not use_ad) else _Null()
        pm = self.ref if (self.kind == "full" and not use_ad) else self.model
        with ctx:
            for i in range(n):
                # the first sample is greedy (the most reliable one), the others are sampled with temperature (variety); seed = request seed + number
                txt = self._decode(msgs, max_new, temperature=0.0 if i == 0 else temp, top_p=top_p, seed=seed + 1009 * i, model=pm); raws.append(txt)
                pr = SC.parse_proposals(txt, dmap)
                if pr is None: continue
                nok += 1
                for k in merged:
                    for x in pr[k]:
                        if x not in merged[k]: merged[k].append(x)
        return {"proposals": merged, "raw": raws, "n_parse_ok": nok, "n_samples": n, "decoder": self.decoder, "model": "base" if not use_ad else self.adapter,
                "prompt_version": SC.PROMPT_VERSION, "latency_s": round(time.time() - t0, 3)}

    def decide(self, q):
        t0 = time.time(); mode = q.get("mode", "score")
        if mode == "ping": return {"ok": True, "adapter": self.adapter, "weights_kind": self.kind, "score_mode": self.score_mode, "prompt_version": SC.PROMPT_VERSION}
        if mode == "propose": return self.propose(q)
        cands = q.get("cands") or {}; gs = bool(q.get("goal_status", False))
        msgs = SC.build_messages(q["instruction"], q["obs"], cands, menu=q.get("menu", True), goal_status=gs, oracle=q.get("oracle") if gs else None)
        if mode == "generate":
            txt = self.generate(msgs); a = SC.parse_action(txt)
            return {"action": a or {"action": "continue"}, "parse_ok": a is not None, "raw": txt, "latency_s": round(time.time() - t0, 3)}
        texts = SC.menu_lines(cands); s = self.score(msgs, texts); j = max(range(len(s)), key=lambda i: s[i])
        return {"action": json.loads(texts[j]), "scores": dict(zip(texts, [round(x, 4) for x in s])), "score_mode": self.score_mode,
                "latency_s": round(time.time() - t0, 3)}


class _Null:
    def __enter__(self): return self
    def __exit__(self, *a): return False


def eval_groups(sup, path, n_max):
    """top1: is the best-scored action one of those with the highest measured success rate; top1_untied: only states with a single best action; regret: best success rate - success rate of the chosen action."""
    hit = 0; reg = 0.0; n = 0; hu = 0; nu = 0
    for l in open(path):
        x = json.loads(l); acts = x["actions"]; s = sup.score(x["messages"], [y["text"] for y in acts]); j = max(range(len(s)), key=lambda i: s[i])
        p = [y["p"] for y in acts]; h = int(p[j] == max(p)); hit += h; reg += max(p) - p[j]; n += 1
        if p.count(max(p)) == 1: nu += 1; hu += h
        if n >= n_max: break
    return {"n": n, "top1": hit / max(1, n), "regret": reg / max(1, n), "n_untied": nu, "top1_untied": hu / max(1, nu) if nu else None,
            "score_mode": sup.score_mode}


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
                rep = sup.decide(json.loads(buf.decode()))
            except Exception as e:  # noqa: BLE001
                rep = {"error": repr(e)[:300], "action": {"action": "continue"}}
            try: c.sendall((json.dumps(rep, ensure_ascii=False) + "\n").encode())
            except OSError as e: print("send failed:", repr(e)[:120], flush=True)


def pick_device(gpu):
    """Returns (torch device string, physical GPU number or None)."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if gpu == "cpu" or (cvd is not None and cvd.strip() == "" and gpu in ("", "auto")): return "cpu", None
    if cvd is not None and cvd.strip() != "":
        if not cvd.strip().isdigit(): raise SystemExit("REFUSE: CUDA_VISIBLE_DEVICES=%s, exactly one GPU number is needed" % cvd)
        if gpu not in ("", "auto", cvd.strip()): raise SystemExit("REFUSE: --gpu %s and CUDA_VISIBLE_DEVICES=%s differ" % (gpu, cvd))
        return "cuda:0", int(cvd)
    if gpu in ("", "auto"): return "cpu", None
    if not gpu.isdigit(): raise SystemExit("REFUSE: --gpu must be a GPU number or cpu")
    return "cuda:%s" % gpu, int(gpu)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--adapter", default=""); ap.add_argument("--gpu", default="auto")
    ap.add_argument("--score", choices=["auto", "reward", "logp"], default="auto"); ap.add_argument("--query", default=""); ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--eval-groups", default=""); ap.add_argument("--eval-max", type=int, default=1000)
    a = ap.parse_args()
    dev, phys = pick_device(a.gpu)
    sup = Supervisor(a.model, a.adapter or None, dev, a.score)
    if phys is not None:
        _ = sup.decide({"mode": "ping"}); sup.torch.cuda.synchronize()
        SC.gpu_guard(phys, "model loaded")
    if a.query: print(json.dumps(sup.decide(json.load(open(a.query))), ensure_ascii=False))
    if a.eval_groups: print(json.dumps(eval_groups(sup, a.eval_groups, a.eval_max)))
    if a.port: serve(sup, a.port)


if __name__ == "__main__":
    main()
