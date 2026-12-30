"""Train the supervisor (Qwen3.5-4B) on same-state outcome differences. Input: the output folder of the pair builder.
Losses (--loss):
  dpo      pairs from the same state (chosen / rejected by the difference of measured success rates), DPO: -log sigma(beta[(logp_c - logp_ref_c) - (logp_r - logp_ref_r)]),
           times the pair weight; pairs that belong to a decision flip are also multiplied by --flip-weight. Reference = the same model with LoRA switched off (no second copy).
  dpo_sft  DPO + --sft-alpha x mean token NLL of the chosen answer (keeps the probability of the chosen answers from sinking).
  rank     listwise ranking of all interventions of a state (ListNet): softmax(beta(logp - logp_ref)) against softmax(p / --rank-tau).
  sft      plain SFT control: only the best intervention of each state (sft_<split>.jsonl).
Parameters: LoRA (default; own minimal LoRA, manual all-reduce on several GPUs, lr 1e-4) or --full (all weights, FSDP; lr 2e-5;
            master weights and AdamW state in fp32, forward / backward in bf16, reduction in fp32, FSDP global gradient norm;
            DPO / rank load a second frozen bf16 reference model; the saved full weights are bf16).
Several GPUs: torchrun --nproc_per_node N libero_pro/sup/train_sup.py ... The process-group timeout is 2 hours, so that ranks waiting for rank 0 (saving etc.) do not time out.
CPU checks: --dry-run only tokenises and builds batches (no model); --tiny-cpu runs forward, backward, LoRA and the losses on a tiny random Qwen2
            (several --tiny-cpu processes under torchrun use gloo, which tests gradient averaging and split evaluation on the CPU).
After each epoch the model is evaluated on val / test_unseen (samples split over all ranks, summed with all_reduce; LoRA and --full):
  top1 (share of states where the intervention with the highest logp - logp_ref, or logp for sft, is one with the best measured success rate), top1_untied (only states with
  a unique best), regret, pairwise accuracy; written to metrics.jsonl.
The final checkpoint is chosen on val only: after each epoch the val metric (--select-metric, default top1, higher is better) is compared; ties go to the lower regret, then to the earlier epoch.
  test_unseen is recorded but never used for the choice (it is not even an input of best_val_key).
  LoRA: the adapter of the best epoch is also stored in <out>/best_val/ (same content as epoch_N); --full: <out>/best_val_full is a relative symbolic link to the best epoch_N_full.
  <out>/best_val.json holds {epoch, step, path, metric, val metrics, rule, history}. Use best_val for evaluation, not final.
  final/ (LoRA) is the adapter after the last step, kept for compatibility. Without val samples best_val.json says selected_by=last_epoch_no_val and best_val is the last epoch.
"""
import argparse, json, math, os, random, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sup_tok as ST  # noqa: E402


def read_jsonl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def build_examples(tok, a, split):
    """One example: {"prompt": ids, "resps": [ids...], ...}. dpo: resps=[chosen, rejected]; rank: all interventions; sft: [target]."""
    D = a.data; ex = []; ntr = 0
    if a.loss in ("dpo", "dpo_sft"):
        for x in read_jsonl(os.path.join(D, "pairs_%s.jsonl" % split)):
            p, rs, t = ST.encode_example(tok, x["messages"], [x["chosen"], x["rejected"]], a.max_len); ntr += t
            w = float(x.get("weight", 1.0)) * (a.flip_weight if x.get("flip") else 1.0)
            ex.append({"prompt": p, "resps": rs, "w": w})
    elif a.loss == "rank":
        for x in read_jsonl(os.path.join(D, "groups_%s.jsonl" % split)):
            acts = x["actions"][:a.max_group]
            p, rs, t = ST.encode_example(tok, x["messages"], [y["text"] for y in acts], a.max_len); ntr += t
            ex.append({"prompt": p, "resps": rs, "target_p": [y["p"] for y in acts], "w": 1.0})
    else:
        for x in read_jsonl(os.path.join(D, "sft_%s.jsonl" % split)):
            p, rs, t = ST.encode_example(tok, x["messages"], [x["target"]], a.max_len); ntr += t
            ex.append({"prompt": p, "resps": rs, "w": 1.0})
    return ex, ntr


def build_eval(tok, a, split):
    """For evaluation: groups (all interventions of a state with their measured success rates)."""
    ex = []
    for x in read_jsonl(os.path.join(a.data, "groups_%s.jsonl" % split))[:a.eval_max]:
        acts = x["actions"][:a.max_group]
        p, rs, _ = ST.encode_example(tok, x["messages"], [y["text"] for y in acts], a.max_len)
        ex.append({"prompt": p, "resps": rs, "target_p": [y["p"] for y in acts], "w": 1.0})
    return ex


def collate(batch, pad_id, torch):
    """Pad all (prompt + answer) sequences of a batch on the right into one tensor; resp_mask marks the answer tokens (with the final <|im_end|>)."""
    seqs, rmask, owner = [], [], []
    for bi, e in enumerate(batch):
        for r in e["resps"]:
            seqs.append(e["prompt"] + r); rmask.append([0] * len(e["prompt"]) + [1] * len(r)); owner.append(bi)
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long); att = torch.zeros((len(seqs), T), dtype=torch.long); rm = torch.zeros((len(seqs), T), dtype=torch.float32)
    for i, (s, m) in enumerate(zip(seqs, rmask)):
        ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1; rm[i, :len(m)] = torch.tensor(m, dtype=torch.float32)
    return ids, att, rm, owner


LOGP_IMPL = os.environ.get("SUP_LOGP_IMPL", "resp")   # resp (default): log-softmax only at the answer tokens; full: over the whole sequence


def seq_logps(model, ids, att, rm, torch, chunk):
    """Sum of the log-probabilities of the answer tokens and their number, per sequence (chunk sequences per forward pass, to save memory).
    The log-softmax is computed only at the answer tokens. Over the whole sequence (prompt of about 700 tokens, vocabulary 248320) the fp32 logits and their
    log-softmax would take about 6 GB each for 8 sequences, plus gradients, although an answer has only a dozen or so tokens.
    SUP_LOGP_IMPL=full computes it over the whole sequence, for comparison; the values are the same."""
    outs, ns = [], []
    for s in range(0, ids.shape[0], chunk):
        i, at, m = ids[s:s + chunk], att[s:s + chunk], rm[s:s + chunk]
        logits = model(input_ids=i, attention_mask=at).logits[:, :-1]; mm = m[:, 1:]
        if LOGP_IMPL == "full":
            lp = torch.log_softmax(logits.float(), -1).gather(-1, i[:, 1:, None]).squeeze(-1)
            outs.append((lp * mm).sum(-1)); ns.append(mm.sum(-1)); continue
        sel = mm > 0; rows = sel.nonzero()[:, 0]                       # positions of the answer tokens (and the sequence they belong to)
        lp = torch.log_softmax(logits[sel].float(), -1).gather(-1, i[:, 1:][sel][:, None]).squeeze(-1)
        outs.append(torch.zeros(i.shape[0], dtype=lp.dtype, device=lp.device).index_add(0, rows, lp)); ns.append(mm.sum(-1))
    return torch.cat(outs), torch.cat(ns)


def compute_loss(a, model, ref, batch, dev, torch, F):
    ids, att, rm, owner = collate(batch, a.pad_id, torch); ids, att, rm = ids.to(dev), att.to(dev), rm.to(dev)
    lp, n = seq_logps(model, ids, att, rm, torch, a.fwd_chunk)
    stats = {}
    if a.loss == "sft":
        loss = -(lp / n).mean(); stats["nll"] = float(loss); return loss, stats
    with torch.no_grad():
        if ref == "lora_off":
            with ST.lora_off(model): rlp, _ = seq_logps(model, ids, att, rm, torch, a.fwd_chunk)
        else: rlp, _ = seq_logps(ref, ids, att, rm, torch, a.fwd_chunk)
    rew = a.beta * (lp - rlp)
    w = torch.tensor([e["w"] for e in batch], device=dev, dtype=torch.float32)
    if a.loss in ("dpo", "dpo_sft"):
        rc, rr = rew[0::2], rew[1::2]
        l = -F.logsigmoid(rc - rr); loss = (l * w).sum() / w.sum()
        stats.update(dpo=float(loss), acc=float((rc > rr).float().mean()), margin=float((rc - rr).mean()))
        if a.loss == "dpo_sft":
            nll = -(lp[0::2] / n[0::2]).mean(); loss = loss + a.sft_alpha * nll; stats["nll_chosen"] = float(nll)
        return loss, stats
    # rank
    tot = 0.0; k = 0; hit = 0
    for bi, e in enumerate(batch):
        idx = [i for i, o in enumerate(owner) if o == bi]; s = rew[idx]
        tgt = torch.softmax(torch.tensor(e["target_p"], device=dev, dtype=torch.float32) / a.rank_tau, -1)
        tot = tot - (tgt * torch.log_softmax(s, -1)).sum(); k += 1
        hit += int(e["target_p"][int(s.argmax())] == max(e["target_p"]))
    loss = tot / k; stats.update(rank=float(loss), top1=hit / k); return loss, stats


def evaluate(a, model, ref, ex, dev, torch, rank=0, world=1, ddp=False):
    """top1: take the intervention with the highest logp - logp_ref (logp without a reference) and check that its measured success rate is among the best;
    top1_untied: only states with a unique best; pairwise accuracy: all pairs with different p.
    Several GPUs: every rank evaluates ex[rank::world]; the number of forward passes is padded to be equal (an FSDP forward is a collective operation; padded samples are not counted),
    then all_reduce sums up, so all ranks get the same result."""
    model.eval(); keys = ("n", "hit", "regret", "pairs", "good", "n_untied", "hit_untied"); acc = dict.fromkeys(keys, 0.0)
    mine = ex[rank::world]; per = -(-len(ex) // world) if ex else 0
    todo = [(e, True) for e in mine] + [(ex[0], False)] * (per - len(mine))
    with torch.no_grad():
        for e, real in todo:
            ids, att, rm, _ = collate([e], a.pad_id, torch); ids, att, rm = ids.to(dev), att.to(dev), rm.to(dev)
            lp, _ = seq_logps(model, ids, att, rm, torch, a.fwd_chunk)
            if ref == "lora_off":
                with ST.lora_off(model): rlp, _ = seq_logps(model, ids, att, rm, torch, a.fwd_chunk)
            elif ref is not None: rlp, _ = seq_logps(ref, ids, att, rm, torch, a.fwd_chunk)
            else: rlp = torch.zeros_like(lp)
            if not real: continue
            s = (lp - rlp).tolist(); p = e["target_p"]; j = max(range(len(s)), key=lambda i: s[i])
            h = int(p[j] == max(p)); acc["n"] += 1; acc["hit"] += h; acc["regret"] += max(p) - p[j]
            if p.count(max(p)) == 1: acc["n_untied"] += 1; acc["hit_untied"] += h
            for i1 in range(len(p)):
                for i2 in range(len(p)):
                    if p[i1] > p[i2]: acc["pairs"] += 1; acc["good"] += int(s[i1] > s[i2])
    if ddp:
        t = torch.tensor([acc[k] for k in keys], dtype=torch.float64, device=dev if dev.type == "cuda" else "cpu")
        torch.distributed.all_reduce(t); acc = dict(zip(keys, t.tolist()))
    model.train()
    n = max(1.0, acc["n"])
    return {"n": int(acc["n"]), "top1": acc["hit"] / n, "regret": acc["regret"] / n, "pair_acc": acc["good"] / max(1.0, acc["pairs"]), "pairs": int(acc["pairs"]),
            "n_untied": int(acc["n_untied"]), "top1_untied": acc["hit_untied"] / acc["n_untied"] if acc["n_untied"] else None}


def load_model(a, torch, dev, dtype=None):
    """dtype is bf16 by default; the trainable model of --full uses fp32 (master weights and optimiser state), its reference model stays bf16."""
    import transformers
    if a.tiny_cpu:
        from transformers import Qwen2Config, Qwen2ForCausalLM
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=a.vocab_size, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
        return Qwen2ForCausalLM(cfg).to(dev)
    kw = dict(torch_dtype=dtype or torch.bfloat16, attn_implementation=a.attn)
    try: m = transformers.AutoModelForCausalLM.from_pretrained(a.model, **kw)
    except (ValueError, KeyError) as e:   # multimodal class (only its language part is used for text input)
        print("AutoModelForCausalLM failed (%s); trying AutoModelForImageTextToText" % repr(e)[:120], flush=True)
        m = transformers.AutoModelForImageTextToText.from_pretrained(a.model, **kw)
    return m.to(dev)


SELECT_METRICS = {"top1": 1, "top1_untied": 1, "pair_acc": 1, "regret": -1}   # +1: higher is better, -1: lower is better


def best_val_key(val_res, metric="top1"):
    """Sort key (larger is better) from the val results only: main metric, then lower regret. None if there is no val result (or the metric is None).
    The function gets val results only: test_unseen takes no part in the choice of the checkpoint."""
    if not val_res or val_res.get(metric) is None: return None
    return (SELECT_METRICS[metric] * float(val_res[metric]), -float(val_res.get("regret") or 0.0))


def update_best(best, ep, step, res, metric="top1"):
    """Update the best record from val (pure function). res = {"val": {...}, "test_unseen": {...}} (only res["val"] is read). Returns (best, updated?).
    Only a strictly better result replaces the record (ties keep the earlier epoch); without val every epoch replaces it (= last epoch), noted in selected_by."""
    key = best_val_key(res.get("val"), metric)
    if key is None:
        if best is not None and best.get("selected_by") == "val": return best, False
        return {"epoch": ep, "step": step, "key": None, "selected_by": "last_epoch_no_val", "val": res.get("val")}, True
    if best is None or best.get("key") is None or key > tuple(best["key"]):
        return {"epoch": ep, "step": step, "key": list(key), "selected_by": "val", "val": res.get("val")}, True
    return best, False


def write_best(out, best, metric, full, history):
    """Write best_val.json; with --full also link best_val_full to the folder of the best epoch (relative symbolic link, replaced atomically)."""
    path = ("epoch_%d_full" % best["epoch"]) if full else "best_val"
    if full:
        tmp = os.path.join(out, ".best_val_full.tmp%d" % os.getpid())
        if os.path.lexists(tmp): os.remove(tmp)
        os.symlink(path, tmp); os.replace(tmp, os.path.join(out, "best_val_full"))
    rec = {"epoch": best["epoch"], "step": best["step"], "path": path, "link": "best_val_full" if full else None, "same_as": "epoch_%d%s" % (best["epoch"], "_full" if full else ""),
           "selected_by": best["selected_by"], "metric": metric, "val": best.get("val"),
           "rule": "checkpoint selection uses the val split only (metric %s, ties -> lower regret, then earlier epoch); test_unseen is never used for selection" % metric,
           "history": history}
    tmp = os.path.join(out, "best_val.json.tmp%d" % os.getpid()); json.dump(rec, open(tmp, "w"), indent=1); os.replace(tmp, os.path.join(out, "best_val.json"))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select-metric", choices=sorted(SELECT_METRICS), default="top1", help="val metric used to choose the final checkpoint (ties: lower regret); test_unseen is not used")
    ap.add_argument("--model", default=os.environ.get("SUP_MODEL", "")); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--loss", choices=["dpo", "dpo_sft", "rank", "sft"], default="dpo_sft")
    ap.add_argument("--full", action="store_true", help="train all weights (FSDP); default: LoRA")
    ap.add_argument("--lora-r", type=int, default=32); ap.add_argument("--lora-alpha", type=int, default=64); ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lora-targets", default=ST.DEFAULT_TARGETS); ap.add_argument("--lora-exclude", default=ST.DEFAULT_EXCLUDE)
    ap.add_argument("--epochs", type=float, default=3); ap.add_argument("--lr", type=float, default=None, help="default: 1e-4 with LoRA, 2e-5 with --full"); ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--bsz", type=int, default=4, help="examples per GPU and step (one dpo example = 2 sequences)"); ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1536); ap.add_argument("--max-group", type=int, default=10); ap.add_argument("--fwd-chunk", type=int, default=8)
    ap.add_argument("--beta", type=float, default=0.1); ap.add_argument("--sft-alpha", type=float, default=0.2); ap.add_argument("--rank-tau", type=float, default=0.25)
    ap.add_argument("--flip-weight", type=float, default=2.0); ap.add_argument("--eval-max", type=int, default=300); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--attn", default="sdpa"); ap.add_argument("--grad-ckpt", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--tiny-cpu", action="store_true"); ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--tokenizer", default="", help="default: same as --model")
    a = ap.parse_args()
    if a.lr is None: a.lr = 2e-5 if a.full else 1e-4
    random.seed(a.seed)
    tok = ST.Tok(a.tokenizer or a.model); a.pad_id = tok.pad_id
    print("tokenizer:", tok.source, "eos", tok.eos_id, "pad", tok.pad_id, flush=True)
    tr, ntr = build_examples(tok, a, "train"); ev = {s: build_eval(tok, a, s) for s in ("val", "test_unseen")}
    L = [len(e["prompt"]) + max(len(r) for r in e["resps"]) for e in tr]
    info = {"train_examples": len(tr), "truncated": ntr, "max_seq": max(L) if L else 0, "mean_seq": sum(L) / max(1, len(L)),
            "seqs_per_example": sum(len(e["resps"]) for e in tr) / max(1, len(tr)), "eval": {k: len(v) for k, v in ev.items()}}
    print("data:", json.dumps(info), flush=True)
    if a.dry_run:
        import torch
        if tr:
            ids, att, rm, owner = collate(tr[:min(4, len(tr))], a.pad_id, torch)
            print("batch ids", tuple(ids.shape), "resp tokens", int(rm.sum()), "owners", owner, flush=True)
            e = tr[0]; print("---- example prompt (decoded) ----\n" + tok.decode(e["prompt"]) + "\n---- answers ----\n" + "\n".join(tok.decode(r) for r in e["resps"]), flush=True)
        print("DRY_RUN_OK", flush=True); return
    if not tr: raise SystemExit("no training examples")

    import torch, torch.nn.functional as F
    from datetime import timedelta
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0")); world = int(os.environ.get("WORLD_SIZE", "1"))
    if ddp: torch.distributed.init_process_group("gloo" if a.tiny_cpu else "nccl", timeout=timedelta(hours=2))
    if a.tiny_cpu:
        dev = torch.device("cpu"); a.grad_ckpt = 0
        a.vocab_size = max(max(e["prompt"] + sum(e["resps"], [])) for e in tr + sum(ev.values(), [])) + 8
        if a.full and ddp: raise SystemExit("--tiny-cpu does not support --full with several processes (FSDP needs GPUs); on the CPU only single-process --full can be tested")
    else:
        lr_ = int(os.environ.get("LOCAL_RANK", "0")); torch.cuda.set_device(lr_); dev = torch.device("cuda", lr_)
    torch.manual_seed(a.seed)
    model = load_model(a, torch, dev, dtype=torch.float32 if a.full else None); model.config.use_cache = False
    if a.tiny_cpu:   # save the structure and weights of the tiny random model, so that a test can rebuild it and load the LoRA
        os.makedirs(a.out, exist_ok=True); torch.save(model.state_dict(), os.path.join(a.out, "tiny_base.pt")); model.config.to_json_file(os.path.join(a.out, "tiny_config.json"))
    ref = None; lcfg = None
    if not a.full:
        names = ST.apply_lora(model, a.lora_r, a.lora_alpha, a.lora_dropout, a.lora_targets, a.lora_exclude)
        if not names: raise SystemExit("LoRA matches no Linear module, check --lora-targets")
        lcfg = {"r": a.lora_r, "alpha": a.lora_alpha, "targets": a.lora_targets, "exclude": a.lora_exclude, "n_modules": len(names), "base_model": a.model}
        if a.loss != "sft": ref = "lora_off"
        if rank == 0: print("LoRA modules:", len(names), names[:4], flush=True)
    elif a.loss != "sft":
        ref = load_model(a, torch, dev, dtype=None).eval()
        for p in ref.parameters(): p.requires_grad_(False)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if not a.full: model.enable_input_require_grads()
    fsdp = a.full and ddp
    if fsdp:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
        from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
        import functools
        model = FSDP(model, auto_wrap_policy=functools.partial(size_based_auto_wrap_policy, min_num_params=int(5e7)), use_orig_params=True,
                     mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32), device_id=dev)
    # LoRA on several GPUs does not use DDP: one micro-batch needs several forward passes (chunks + reference), which does not fit DDP's gradient hooks; there are few LoRA parameters, so gradients are averaged by hand after backward.
    if a.full: a.fwd_chunk = 10 ** 9   # FSDP: one forward pass per micro-batch
    # single-process --full (no sharding): fp32 master weights, forward / backward under bf16 autocast
    amp = (lambda: torch.autocast(device_type=dev.type, dtype=torch.bfloat16)) if (a.full and not fsdp) else (lambda: _Null())
    params = [p for p in model.parameters() if p.requires_grad]
    if rank == 0: print("trainable params %.2fM, dtype %s, lr %g" % (sum(p.numel() for p in params) / 1e6, params[0].dtype if params else None, a.lr), flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    n_per = math.ceil(len(tr) / world); my = (tr[rank::world] + tr[:n_per])[:n_per]   # same number of examples on every GPU -> same number of steps (the manual all-reduce cannot hang)
    per_epoch = math.ceil(len(my) / a.bsz / a.accum); total = max(1, int(per_epoch * a.epochs))
    if a.max_steps: total = min(total, a.max_steps)
    warm = max(1, int(a.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    os.makedirs(a.out, exist_ok=True)
    if rank == 0: json.dump({"args": {k: v for k, v in vars(a).items()}, "data": info, "tokenizer": tok.source, "lora": lcfg}, open(os.path.join(a.out, "train_meta.json"), "w"), indent=1)
    mf = open(os.path.join(a.out, "metrics.jsonl"), "a") if rank == 0 else None
    step = 0; t0 = time.time(); ep = 0; model.train(); best = None; hist_sel = []
    while step < total:
        rnd = random.Random(a.seed + ep); order = list(range(len(my))); rnd.shuffle(order)
        batches = [[my[i] for i in order[s:s + a.bsz]] for s in range(0, len(order), a.bsz)]
        for bi in range(0, len(batches), a.accum):
            group = batches[bi:bi + a.accum]; agg = {}
            for b in group:
                with amp(): loss, st = compute_loss(a, model, ref, b, dev, torch, F)
                (loss / len(group)).backward()
                for k2, v in st.items(): agg[k2] = agg.get(k2, 0.0) + v / len(group)
            if ddp and not a.full:
                for p in params:
                    if p.grad is None: p.grad = torch.zeros_like(p)
                    torch.distributed.all_reduce(p.grad); p.grad /= world
            if fsdp: model.clip_grad_norm_(1.0)   # FSDP: parameters are sharded, so the global norm is needed
            else: torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if rank == 0 and (step % 10 == 0 or step == 1 or a.tiny_cpu):
                rec = dict(step=step, total=total, epoch=ep, lr=sched.get_last_lr()[0], s=round(time.time() - t0, 1), **{k2: round(v, 4) for k2, v in agg.items()})
                print(json.dumps(rec), flush=True); mf.write(json.dumps(rec) + "\n"); mf.flush()
            if step >= total: break
        ep += 1
        # evaluation on all ranks (split samples + all_reduce), for LoRA and FSDP; rank 0 writes the results and saves the adapter
        with amp(): res = {s: evaluate(a, model, ref, ev[s], dev, torch, rank, world, ddp) for s in ev if ev[s]}
        if rank == 0:
            print(json.dumps({"eval_epoch": ep, **res}), flush=True); mf.write(json.dumps({"eval_epoch": ep, "step": step, **res}) + "\n"); mf.flush()
            if not a.full: ST.save_lora(model, os.path.join(a.out, "epoch_%d" % ep), lcfg)
            best, improved = update_best(best, ep, step, res, a.select_metric)   # reads only res["val"]
            hist_sel.append({"epoch": ep, "step": step, "val_" + a.select_metric: (res.get("val") or {}).get(a.select_metric),
                             "val_regret": (res.get("val") or {}).get("regret"), "val_n": (res.get("val") or {}).get("n"), "new_best": improved})
            if improved and not a.full: ST.save_lora(model, os.path.join(a.out, "best_val"), lcfg)
        if a.full:   # all weights: every process takes part in gathering the state dict, rank 0 saves it
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, StateDictType, FullStateDictConfig
            if ddp:
                with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, FullStateDictConfig(offload_to_cpu=True, rank0_only=True)): sd = model.state_dict()
            else: sd = model.state_dict()
            if rank == 0:   # fp32 master weights -> bf16 (used for inference, half the size)
                sd = {k: (v.to(torch.bfloat16) if torch.is_floating_point(v) else v) for k, v in sd.items()}
                d = os.path.join(a.out, "epoch_%d_full" % ep); os.makedirs(d, exist_ok=True); torch.save(sd, os.path.join(d, "model_state.pt"))
        if rank == 0:   # written after the weights of this epoch are saved (the link of --full must point to an existing folder)
            bv = write_best(a.out, best, a.select_metric, a.full, hist_sel)
            print(json.dumps({"best_val": {k: bv[k] for k in ("epoch", "step", "path", "selected_by", "metric")}}), flush=True)
        if ddp: torch.distributed.barrier()
    if rank == 0:
        if not a.full: ST.save_lora(model, os.path.join(a.out, "final"), lcfg)
        print("TRAIN_END steps", step, "wall_s", round(time.time() - t0, 1), flush=True)
    if ddp: torch.distributed.destroy_process_group()


class _Null:
    def __enter__(self): return self
    def __exit__(self, *a): return False


if __name__ == "__main__":
    main()
