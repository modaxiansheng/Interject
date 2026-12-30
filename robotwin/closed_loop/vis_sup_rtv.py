"""Image supervisor, RoboTwin version: training and offline scoring. The camera images of the checkpoint are put in front of the user message; text prompt, loss and checkpoint rule are those of
libero_pro/sup/train_sup.py. Differs from libero_pro/pairs/vis_sup_lpv.py in the prompt check (build_pairs_vpg_rt.check_messages) and in the shared forward chunk size (fwd_chunk.py).
  train: vis_sup_rtv.py train rtv <arguments of train_sup.py...>
  score: vis_sup_rtv.py score rtv <model> <adapter> <out.jsonl> <groups files...>      (one JSON line per group: key, meta, actions, la = logp with the adapter, lb = logp of the base)
  check: vis_sup_rtv.py check rtv <model> <groups file>                                (CPU: how many rows have images; the end of the prompt equals the text version)
Environment: VIS_MODE=image (default) | text (same code without images, as a control); VIS_SIDE longest image side in pixels (default 384);
             VIS_RTV_GEN glob of the branch records whose images are indexed; VIS_P folder with sup/ and gate/ (default: libero_pro of this repository).
The images are the stored camera images of the branch records (the cameras the policy itself uses); no simulator state is used."""
import glob, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); SR = os.path.dirname(HERE)
P = os.path.abspath(os.environ.get("VIS_P") or os.path.join(SR, "..", "libero_pro"))
for _d in (os.path.join(SR, "pairs"), os.path.join(SR, "collect"), os.path.join(P, "sup"), os.path.join(P, "gate"), HERE): sys.path.insert(0, _d)
DATA = os.environ.get("INTERJECT_DATA") or os.path.join(os.environ.get("INTERJECT_ROOT") or os.path.dirname(SR), "data")
GEN = {"lp": [DATA + "/gen_a/*.jsonl"], "rtv": [os.environ.get("VIS_RTV_GEN") or os.path.join(os.environ.get("RT_DATA") or DATA + "/robotwin", "gen_vpg", "out_*.jsonl")]}
MODE = os.environ.get("VIS_MODE", "image"); SIDE = int(os.environ.get("VIS_SIDE", "384"))
from fwd_chunk import FWD  # shared with serve_vpg_cl.py
NOTE = "Camera images at this checkpoint (%s) are shown above.\n"


def img_index(bench):
    """(trunk id, checkpoint step) -> [(camera name, path)...], sorted by camera name."""
    ix = {}
    for g in GEN[bench]:
        for f in glob.glob(g):
            d = os.path.join(os.path.dirname(f), "img")
            for l in open(f):
                if not l.endswith("\n"): continue
                r = json.loads(l)
                for c in r.get("checkpoints") or []:
                    im = []
                    for k, v in sorted((c.get("imgs") or {}).items()):
                        q = [x for x in (v, os.path.join(d, v), os.path.join(d, str(v).split("/img/")[-1])) if v and os.path.isfile(x)]
                        if q: im.append((k, q[0]))
                    if im: ix[(r["id"], int(c["step"]))] = im
    return ix


def row_key(x):
    m = x.get("meta") or x; return (m["id"], int(m["ck"]))


class Enc:
    def __init__(self, model, bench):
        import transformers
        self.pr = transformers.AutoProcessor.from_pretrained(model); self.bench = bench; self.ix = img_index(bench) if MODE == "image" else {}
        self.tok = self.pr.tokenizer; self.eos_id = self.tok.convert_tokens_to_ids("<|im_end|>"); e = self.tok.convert_tokens_to_ids("<|endoftext|>")
        self.pad_id = e if e is not None and e != self.tok.unk_token_id else self.eos_id; self.source = "AutoProcessor(%s)" % MODE

    def imgs(self, x):
        if MODE != "image": return []
        k = row_key(x)
        if k not in self.ix: raise KeyError("no camera image for %s" % (k,))
        return self.ix[k]

    def messages(self, x, strict=None):
        from PIL import Image
        m = x["messages"]
        if self.bench == "lp":
            import strict_lp; m = strict_lp.strict_messages(m) if "Objects in the scene:" in m[-1]["content"] or "pregrasp" in m[0]["content"] else m
        if self.bench == "rtv":      # camera-only data: the whole prompt must be on the whitelist
            import build_pairs_vpg_rt as BV
            try: BV.check_messages(m, "vis_sup_rtv", next((json.loads(t)["object"] for t in m[-1]["content"].split("\n") if t.startswith('{"action": "pregrasp"')), None))
            except SystemExit as e: raise ValueError(str(e))
        im = self.imgs(x); out = []
        for q in m[:-1]: out.append({"role": q["role"], "content": [{"type": "text", "text": q["content"]}]})
        c = []
        for _, p in im:
            i = Image.open(p).convert("RGB"); w, h = i.size; s = SIDE / max(w, h); c.append({"type": "image", "image": i.resize((max(32, round(w * s / 32) * 32), max(32, round(h * s / 32) * 32)), Image.BICUBIC)})
        c.append({"type": "text", "text": (NOTE % ", ".join(k for k, _ in im) if im else "") + m[-1]["content"]})
        return out + [{"role": m[-1]["role"], "content": c}]

    def prompt(self, x):
        """Returns (prompt token list, dict of extra tensors)."""
        kw = dict(add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        try: o = self.pr.apply_chat_template(self.messages(x), enable_thinking=False, **kw)
        except TypeError: o = self.pr.apply_chat_template(self.messages(x), **kw)
        return o["input_ids"][0].tolist(), {k: v for k, v in o.items() if k in ("pixel_values", "image_grid_thw", "mm_token_type_ids")}

    def resp(self, t): return self.tok(t, add_special_tokens=False)["input_ids"] + [self.eos_id]


_PIX = []   # image tensors of every sequence of the last collate (seq_logps uses them in the same order)


def patch(TS, enc, *, stable_scoring=True):
    def mk(x, resps, **kw):
        p, _ = enc.prompt(x); return dict({"x": {k: x[k] for k in ("messages", "meta", "id", "ck") if k in x}, "prompt": p, "resps": [enc.resp(r) for r in resps]}, **kw)

    def build_examples(tok, a, split):
        if a.loss not in ("dpo", "dpo_sft"): raise SystemExit("vis_sup: only dpo / dpo_sft")
        ex = []; skip = [0]
        for x in TS.read_jsonl(os.path.join(a.data, "pairs_%s.jsonl" % split)):
            if enc.bench != "rtv" and "pregrasp" in (json.loads(x["chosen"])["action"], json.loads(x["rejected"])["action"]): continue     # the privileged action is not used for training
            if MODE == "image" and row_key(x) not in enc.ix: skip[0] += 1; continue
            ex.append(mk(x, [x["chosen"], x["rejected"]], w=float(x.get("weight", 1.0)) * (a.flip_weight if x.get("flip") else 1.0)))
        big = [e for e in ex if len(e["prompt"]) + max(map(len, e["resps"])) > a.max_len]
        if big: raise SystemExit("vis_sup: %d examples longer than --max-len (no truncation with images)" % len(big))
        print("vis_sup: %s pairs kept %d, skipped without image %d" % (split, len(ex), skip[0]), flush=True); return ex, 0

    def build_eval(tok, a, split):
        ex = []
        for x in TS.read_jsonl(os.path.join(a.data, "groups_%s.jsonl" % split))[:a.eval_max]:
            acts = [y for y in x["actions"] if enc.bench == "rtv" or json.loads(y["text"])["action"] != "pregrasp"][:a.max_group]
            if len(acts) >= 2 and (MODE != "image" or row_key(x) in enc.ix): ex.append(mk(x, [y["text"] for y in acts], target_p=[y["p"] for y in acts], w=1.0))
        return ex

    def collate(batch, pad_id, torch):
        seqs, rmask, owner = [], [], []; _PIX.clear()
        for bi, e in enumerate(batch):
            p, extra = enc.prompt(e["x"])
            if p != e["prompt"]: raise RuntimeError("prompt changed between build and collate")
            for r in e["resps"]: seqs.append(p + r); rmask.append([0] * len(p) + [1] * len(r)); owner.append(bi); _PIX.append(extra)
        T = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), T), pad_id, dtype=torch.long); att = torch.zeros((len(seqs), T), dtype=torch.long); rm = torch.zeros((len(seqs), T), dtype=torch.float32)
        for i, (s, m) in enumerate(zip(seqs, rmask)):
            ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1; rm[i, :len(m)] = torch.tensor(m, dtype=torch.float32)
        return ids, att, rm, owner

    def seq_logps(model, ids, att, rm, torch, chunk):
        if len(_PIX) != ids.shape[0]: raise RuntimeError("image stash does not match batch")
        outs, ns = [], []; dt = next(model.parameters()).dtype
        for s in range(0, ids.shape[0], chunk):
            i, at, m = ids[s:s + chunk], att[s:s + chunk], rm[s:s + chunk]; kw = {}
            for k in (_PIX[s] or {}):
                if k == "mm_token_type_ids":      # per-token flags: copied for the prompt, 0 (text) for answer and padding
                    v = torch.zeros_like(i)
                    for j, q in enumerate(_PIX[s:s + chunk]): v[j, :q[k].shape[1]] = q[k][0].to(i.device)
                    kw[k] = v; continue
                v = torch.cat([q[k] for q in _PIX[s:s + chunk]], 0).to(ids.device); kw[k] = v.to(dt) if v.is_floating_point() else v
            logits = model(input_ids=i, attention_mask=at, **kw).logits[:, :-1]; mm = m[:, 1:]
            sel = mm > 0; rows = sel.nonzero()[:, 0]
            lp = torch.log_softmax(logits[sel].float(), -1).gather(-1, i[:, 1:][sel][:, None]).squeeze(-1)
            if stable_scoring:
                # Scoring and serving use the same ordered FP32 reduction. A GPU atomic
                # sum can change close rankings. Training keeps its differentiable sum.
                if torch.is_grad_enabled():
                    raise RuntimeError("Stable reduction is for inference only")
                stable = torch.zeros(i.shape[0], dtype=lp.dtype, device="cpu").index_add(0, rows.cpu(), lp.cpu())
                outs.append(stable.to(lp.device))
            else:
                outs.append(torch.zeros(i.shape[0], dtype=lp.dtype, device=lp.device).index_add(0, rows, lp))
            ns.append(mm.sum(-1))
        return torch.cat(outs), torch.cat(ns)

    def load_model(a, torch, dev, dtype=None):
        import transformers
        return transformers.AutoModelForImageTextToText.from_pretrained(a.model, torch_dtype=dtype or torch.bfloat16, attn_implementation=a.attn).to(dev)

    TS.build_examples, TS.build_eval, TS.collate, TS.seq_logps, TS.load_model = build_examples, build_eval, collate, seq_logps, load_model
    TS.ST.Tok = lambda path: enc
    return mk


def main():
    cmd, bench = sys.argv[1:3]
    import train_sup as TS
    if cmd == "train":
        argv = sys.argv[3:]; model = argv[argv.index("--model") + 1]; enc = Enc(model, bench); patch(TS, enc, stable_scoring=False)
        print("vis_sup train", bench, "mode", MODE, "side", SIDE, "images indexed", len(enc.ix), flush=True)
        sys.argv = [TS.__file__] + argv; TS.main(); return
    if cmd == "check":
        model, f = sys.argv[3:5]; enc = Enc(model, bench); R = TS.read_jsonl(f); miss = 0
        for x in R:
            try: enc.imgs(x)
            except KeyError: miss += 1
        R0 = [x for x in R if MODE != "image" or row_key(x) in enc.ix]; R[0] = R0[0]; p, extra = enc.prompt(R[0])
        import sup_tok; tk = sup_tok.Tok(model); m = enc.messages(R[0]); ref = tk.encode(tk.render([{"role": q["role"], "content": q["content"][-1]["text"]} for q in m]))
        k = 0
        while k < min(len(p), len(ref)) and p[-1 - k] == ref[-1 - k]: k += 1
        print("rows", len(R), "missing images", miss, "prompt tokens", len(p), "text-only tokens", len(ref), "common tail tokens", k, "extras", {a: tuple(b.shape) for a, b in extra.items()}, "cams", [c for c, _ in enc.imgs(R[0])] if MODE == "image" else [])
        print("TAIL:", repr(enc.tok.decode(p[-12:]))); print("CHECK_OK" if miss <= 0.1 * len(R) and k >= 100 else "CHECK_FAIL"); return
    if cmd == "score":
        import torch
        model, adapter, out = sys.argv[3:6]; files = sys.argv[6:]; enc = Enc(model, bench); mk = patch(TS, enc)
        class A: pass
        a = A(); a.model = model; a.attn = "sdpa"; dev = torch.device("cuda:0"); m = TS.load_model(a, torch, dev).eval(); TS.ST.load_lora(m, adapter); m.to(dev).eval()
        done = {json.loads(l)["key"] for l in open(out) if l.endswith("\n")} if os.path.exists(out) else set(); print("loaded", flush=True)
        with open(out, "a") as f, torch.no_grad():
            for fn in files:
                for i, l in enumerate(open(fn)):
                    x = json.loads(l); key = "%s|%d" % (os.path.basename(fn), i)
                    if key in done: continue
                    acts = [y for y in x["actions"] if enc.bench == "rtv" or json.loads(y["text"])["action"] != "pregrasp"]
                    if len(acts) < 2: continue
                    if MODE == "image" and row_key(x) not in enc.ix: print(key, "SKIP no image", flush=True); continue
                    t = time.time(); e = mk(x, [y["text"] for y in acts]); ids, att, rm, _ = TS.collate([e], enc.pad_id, torch); ids, att, rm = ids.to(dev), att.to(dev), rm.to(dev)
                    la, _ = TS.seq_logps(m, ids, att, rm, torch, FWD)
                    with TS.ST.lora_off(m): lb, _ = TS.seq_logps(m, ids, att, rm, torch, FWD)
                    meta = {k: v for k, v in (x.get("meta") or {q: x.get(q) for q in ("id", "ck", "task", "config")}).items() if k != "imgs"}; meta["ck"] = int(meta["ck"])
                    f.write(json.dumps(dict(key=key, fwd_chunk=FWD, meta=meta, actions=acts, la=la.tolist(), lb=lb.tolist()), ensure_ascii=False) + "\n"); f.flush()
                    print(key, len(acts), ids.shape[1], round(time.time() - t, 1), flush=True)
        print("DONE", flush=True)


if __name__ == "__main__": main()
