"""Training-signal experiment, trainer (one GPU).
  exp2.py train --group AR|BR|BRo|C|D --fold F --seed S --out DIR [--stop-after N]
  exp2.py check --fold F [--group BRo --seed S] --out DIR        (loss-direction check on the real model)
Fold data: $INTERJECT_RUNS/training_signal/data/f<F> (mk_folds.py).  C and D run on fold 1 only.  DIR must be inside $INTERJECT_RUNS/training_signal.
Model, prompt, images, collate, log-prob code, LoRA and the dpo_sft loss are those of the normal supervisor training (libero_pro/pairs/vis_sup_lpv.py, libero_pro/sup/train_sup.py), imported.
Hyper-parameters are read from the train_meta.json of the normal image supervisor, $INTERJECT_RUNS/lpv2_image.  Steps = 558 for every group, validation at steps 30 / 60 / 120 / 186 / 372 / 558.
AR, BRo, C: outcome loss (bce below) on s = logp(adapter) - logp(base), label = mean of repeats 0,1 (C: all repeats).  BR, D: train_sup.compute_loss (dpo_sft) unchanged.
BRo = the data of BR (both sequences of every sampled state, tied states included, data/f<F>/BRo_s<S>.jsonl) with the loss of AR.
Each micro-batch has 4 sequences and a step 8 micro-batches in all groups (D: its last step of an epoch is shorter, as in the normal training).
Output in DIR: train_meta.json, metrics.jsonl, val_e<k>.jsonl (validation scores), best/ (LoRA adapter), best.json."""
import argparse, json, math, os, random, shutil, sys, time
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get("INTERJECT_ROOT") or os.path.dirname(os.path.dirname(H)); DATA_ROOT = os.environ.get("INTERJECT_DATA") or os.path.join(ROOT, "data")
RUNS = os.environ.get("INTERJECT_RUNS") or os.path.join(ROOT, "runs"); WORK = os.path.join(RUNS, "training_signal"); sys.path.insert(0, H)
os.environ.setdefault("VIS_LPV_GEN", DATA_ROOT + "/gen_vis[2r]/out_*.jsonl"); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0"); sys.path.insert(0, os.path.join(ROOT, "libero_pro", "sup")); sys.path.insert(0, os.path.join(ROOT, "libero_pro", "pairs"))
import torch, torch.nn.functional as F  # noqa: E402
import vis_sup_lpv as V, train_sup as TS, analyze as AN  # noqa: E402
ST = TS.ST; STEPS = 558; EVALS = (30, 60, 120, 186, 372, 558); PAIRS = ("BR", "D"); SINGLE = ("AR", "BRo"); GROUPS = ("AR", "BR", "BRo", "C", "D"); RECIPE = RUNS + "/lpv2_image/train_meta.json"; LR_CAL = 1e-2


def class_weights(ys):
    """Balanced for soft labels: both classes carry the same total weight, mean weight 1.  All-0 or all-1 labels: no re-weighting."""
    m = sum(ys) / len(ys); return (0.5 / m, 0.5 / (1 - m)) if 0 < m < 1 else (1.0, 1.0)


def bce(s, y, loga, b, w1, w0):
    z = torch.exp(loga) * s + b; return -(w1 * y * F.logsigmoid(z) + w0 * (1 - y) * F.logsigmoid(-z)).mean()


def args_from_recipe(seed):
    a = argparse.Namespace(**json.load(open(RECIPE))["args"]); want = dict(loss="dpo_sft", lora_r=32, lora_alpha=64, lr=1e-4, bsz=2, accum=8, fwd_chunk=2, beta=0.1, sft_alpha=0.2, flip_weight=2.0, warmup=0.05, max_len=2048, seed=0, full=False)
    bad = {k: getattr(a, k) for k, v in want.items() if getattr(a, k) != v}
    if bad: raise SystemExit("recipe differs from the one this experiment was designed on: %s" % bad)
    a.seed = seed; return a


def setup(a):
    enc = V.Enc(a.model, "lpv"); mk = V.patch(TS, enc); a.pad_id = enc.pad_id; return enc, mk


def make_model(a, dev):      # same order of random-number use as train_sup.main
    random.seed(a.seed); torch.cuda.set_device(0); torch.manual_seed(a.seed); model = TS.load_model(a, torch, dev); model.config.use_cache = False
    names = ST.apply_lora(model, a.lora_r, a.lora_alpha, a.lora_dropout, a.lora_targets, a.lora_exclude)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    return model, dict(r=a.lora_r, alpha=a.lora_alpha, targets=a.lora_targets, exclude=a.lora_exclude, n_modules=len(names), base_model=a.model)


def scores(a, model, batch, dev, grad):
    ids, att, rm, _ = TS.collate(batch, a.pad_id, torch); ids, att, rm = ids.to(dev), att.to(dev), rm.to(dev)
    with torch.set_grad_enabled(grad): lp, _ = TS.seq_logps(model, ids, att, rm, torch, a.fwd_chunk)
    with torch.no_grad(), ST.lora_off(model): rlp, _ = TS.seq_logps(model, ids, att, rm, torch, a.fwd_chunk)
    return lp - rlp


def data_dir(fold):
    d = WORK + "/data/f%d" % fold
    if fold not in (1, 2, 3, 4, 5) or not os.path.isdir(d): raise SystemExit("bad fold %r" % fold)
    return d


def examples(a, group, fold, seed, mk):
    """-> list of training examples.  AR / BRo / C: one sequence + soft label y (BRo: two sequences per state).  BR / D: train_sup pair examples."""
    DD = data_dir(fold)
    if group in ("C", "D") and fold != 1: raise SystemExit("C and D are run on fold 1 only")
    if group == "D": return TS.build_examples(None, a, "train")[0]
    if group in PAIRS: a.data = DD + "/%s_s%d" % (group, seed); return TS.build_examples(None, a, "train")[0]
    S = TS.read_jsonl(DD + "/states_train.jsonl"); ex = []; pick = None
    if group in SINGLE:
        pick = {}; rows = TS.read_jsonl(DD + "/%s_s%d.jsonl" % (group, seed))
        for x in rows: pick.setdefault((x["id"], x["ck"]), []).append(x)
        if len({(x["id"], x["ck"], x["text"]) for x in rows}) != len(rows) or {len(v) for v in pick.values()} != {2 if group == "BRo" else 1}: raise SystemExit("unexpected sample file")
    for s in S:
        if pick is None: T = [(y["text"], y["p_all"]) for y in s["actions"]]
        else:
            q = pick.get((s["meta"]["id"], s["meta"]["ck"]))
            if q is None: continue
            T = [(x["text"], x["y"]) for x in q]
            if not all(sum(y["text"] == t for y in s["actions"]) == 1 for t, _ in T): raise SystemExit("a sampled action is not an action of its state")
        e = mk(s, [t for t, _ in T])
        for r, (_, y) in zip(e["resps"], T): ex.append(dict(e, resps=[r], y=float(y)))
    if pick is not None and len(ex) != sum(map(len, pick.values())): raise SystemExit("sample does not match the states file")
    if max(len(e["prompt"]) + len(e["resps"][0]) for e in ex) > a.max_len: raise SystemExit("example longer than max_len")
    return ex


def stream(ex, group, seed, bsz, accum):
    """Yields the micro-batches of each step."""
    ep = 0; buf = []
    while True:
        order = list(range(len(ex))); random.Random(seed * 1000 + ep).shuffle(order); ep += 1
        if group == "D":      # exactly train_sup.main (seed 0 = the order of the recipe run)
            b = [[ex[i] for i in order[s:s + bsz]] for s in range(0, len(order), bsz)]
            for s in range(0, len(b), accum): yield b[s:s + accum]
        else:
            buf += order
            while len(buf) >= bsz * accum: q, buf = buf[:bsz * accum], buf[bsz * accum:]; yield [[ex[i] for i in q[s:s + bsz]] for s in range(0, len(q), bsz)]


def eval_val(a, model, rows, enc, mk, dev, out, base):
    """Scores every action of every validation state; file format = vis_sup score."""
    model.eval(); fw = a.fwd_chunk; a.fwd_chunk = 4
    with torch.no_grad(), open(out, "w") as f:
        for i, x in enumerate(rows):
            e = mk(x, [y["text"] for y in x["actions"]]); ids, att, rm, _ = TS.collate([e], a.pad_id, torch); ids, att, rm = ids.to(dev), att.to(dev), rm.to(dev)
            la, _ = TS.seq_logps(model, ids, att, rm, torch, 4)
            if i not in base:
                with ST.lora_off(model): base[i] = TS.seq_logps(model, ids, att, rm, torch, 4)[0].tolist()
            f.write(json.dumps(dict(key="states_val.jsonl|%d" % i, meta={k: v for k, v in x["meta"].items() if k != "imgs"}, actions=x["actions"], la=la.tolist(), lb=base[i]), ensure_ascii=False) + "\n")
    a.fwd_chunk = fw; model.train()


def train(o):
    a = args_from_recipe(o.seed); out = o.out; os.makedirs(out, exist_ok=True); enc, mk = setup(a); t0 = time.time(); ex = examples(a, o.group, o.fold, o.seed, mk); pairs = o.group in PAIRS
    if not ex: raise SystemExit("no training example")
    bsz = 2 if pairs else 4; val = TS.read_jsonl(data_dir(o.fold) + "/states_val.jsonl"); stop, evals = (o.stop_after or STEPS), set(EVALS)
    if o.stop_after: evals = {max(1, stop // 2), stop}; val = val[:3]
    dev = torch.device("cuda:0"); model, lcfg = make_model(a, dev); params = [p for p in model.parameters() if p.requires_grad]; groups = [dict(params=params)]; loga = b = None; w1 = w0 = 1.0
    if not pairs:
        loga = torch.nn.Parameter(torch.tensor(math.log(a.beta), device=dev)); b = torch.nn.Parameter(torch.zeros((), device=dev)); w1, w0 = class_weights([e["y"] for e in ex]); groups.append(dict(params=[loga, b], lr=LR_CAL))
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95)); warm = max(1, int(a.warmup * STEPS))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / STEPS))))
    json.dump(dict(group=o.group, fold=o.fold, seed=o.seed, validation_states=len(val), train_examples=len(ex), sequences_per_step=bsz * 8 * (2 if pairs else 1), steps=STEPS, evals=sorted(evals), class_weights=[w1, w0], lr_scale_bias=LR_CAL, recipe=vars(a), lora=lcfg, data_s=round(time.time() - t0, 1)), open(out + "/train_meta.json", "w"), indent=1)
    print("TRAIN", o.group, "fold", o.fold, "seed", o.seed, "examples", len(ex), "class weights", w1, w0, "params %.2fM" % (sum(p.numel() for p in params) / 1e6), flush=True)
    mf = open(out + "/metrics.jsonl", "w"); base = {}; best = None; hist = []; model.train(); t0 = time.time(); tev = 0.0; it = stream(ex, o.group, o.seed, bsz, a.accum)
    for step in range(1, stop + 1):
        g = next(it); agg = {}
        for mb in g:
            if pairs: loss, st = TS.compute_loss(a, model, "lora_off", mb, dev, torch, F)
            else:
                s = scores(a, model, mb, dev, True); y = torch.tensor([e["y"] for e in mb], device=dev); loss = bce(s, y, loga, b, w1, w0)
                st = dict(bce=float(loss), s_mean=float(s.mean())); [st.__setitem__(n, float(s[k].mean())) for n, k in (("s_pos", y > .5), ("s_neg", y < .5)) if k.any()]
            if not torch.isfinite(loss): raise SystemExit("non-finite loss at step %d" % step)
            (loss / len(g)).backward()
            for k, v in st.items(): agg.setdefault(k, []).append(v)
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if step % 10 == 0 or step == 1 or stop <= 10:
            rec = dict(step=step, lr=sched.get_last_lr()[0], s=round(time.time() - t0 - tev, 1), mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1), **{k: round(sum(v) / len(v), 4) for k, v in agg.items()})
            if not pairs: rec.update(scale=round(float(loga.exp()), 4), bias=round(float(b), 4))
            print(json.dumps(rec), flush=True); mf.write(json.dumps(rec) + "\n"); mf.flush()
        if step in evals:
            te = time.time(); k = len(hist) + 1; f = out + "/val_e%d.jsonl" % k; eval_val(a, model, val, enc, mk, dev, f + ".tmp", base); os.replace(f + ".tmp", f)
            m = AN.val_metrics(f); m.update(eval=k, step=step, eval_s=round(time.time() - te, 1)); tev += time.time() - te
            if best is None or m["gain_tau0"] > best["gain_tau0"]:      # strictly better only: ties keep the earlier point
                best = m; ST.save_lora(model, out + "/best_new", lcfg); shutil.rmtree(out + "/best", ignore_errors=True); os.replace(out + "/best_new", out + "/best")
            hist.append(m); print(json.dumps(dict(eval=m)), flush=True); mf.write(json.dumps(dict(eval=m)) + "\n"); mf.flush()
            json.dump(dict(best=best, history=hist, rule="highest validation gain at tau=0 (always the top-scored action; one intervention per episode; calibrate.py weights); ties -> earlier; this fold's validation states only, its test tasks not used"), open(out + "/best.json", "w"), indent=1)
    print("TRAIN_END steps", stop, "train_s %.1f eval_s %.1f" % (time.time() - t0 - tev, tev), flush=True)


def check(o):
    """Outcome-loss direction on the real model, and all-equal labels.  --group BRo: the 4 sequences are two real BRo states of this fold and seed (one where continue
    was better 2/2 against 0/2, one where the intervention was), built by examples() as in training; the extra case "bro_real" uses their real labels and the class
    weights of the whole BRo sample, and asks that inside each state the better action's score rises against the worse one."""
    a = args_from_recipe(0); enc, mk = setup(a); real = None; ex = []
    if o.group == "BRo":
        E = examples(a, "BRo", o.fold, o.seed, mk); st = {}; cw = class_weights([e["y"] for e in E])
        for e in E: st.setdefault((e["x"]["meta"]["id"], e["x"]["meta"]["ck"]), []).append(e)
        if {len(v) for v in st.values()} != {2} or len(E) != 2 * len(st): raise SystemExit("BRo examples are not two per state")
        up = next(v for v in st.values() if (v[0]["y"], v[1]["y"]) == (1., 0.)); dn = next(v for v in st.values() if (v[0]["y"], v[1]["y"]) == (0., 1.)); ex = up + dn; real = ([e["y"] for e in ex], cw)
        print("BRo check: sequences", len(E), "states", len(st), "class weights", cw, "states used", [e["x"]["meta"]["id"] for e in ex[::2]], flush=True)
    else:
        S = TS.read_jsonl(data_dir(o.fold) + "/states_train.jsonl"); S = random.Random(5).sample(S, 4)
        for s in S: y = random.Random(s["meta"]["id"]).choice(s["actions"]); ex.append(mk(s, [y["text"]]))
    dev = torch.device("cuda:0"); model, _ = make_model(a, dev); model.train(); params = [p for p in model.parameters() if p.requires_grad]; res = {}
    def reset():
        with torch.no_grad(): [p.zero_() for n, p in model.named_parameters() if n.endswith("lora_B")]
    def sc():
        model.eval(); r = scores(a, model, ex, dev, False).tolist(); model.train(); return [round(x, 4) for x in r]
    ok = True
    for name, ys in ([("bro_real", real[0])] if real else []) + [("mixed", [1., 1., 0., 0.]), ("all_one", [1.] * 4), ("all_zero", [0.] * 4), ("all_half", [.5] * 4)]:
        reset(); loga = torch.nn.Parameter(torch.tensor(math.log(a.beta), device=dev)); b = torch.nn.Parameter(torch.zeros((), device=dev)); w1, w0 = real[1] if name == "bro_real" else class_weights(ys)
        opt = torch.optim.AdamW([dict(params=params), dict(params=[loga, b], lr=LR_CAL)], lr=1e-4, weight_decay=0., betas=(.9, .95)); y = torch.tensor(ys, device=dev); s0 = sc(); g0 = None; L = []
        for _ in range(6):
            s = scores(a, model, ex, dev, True); s.retain_grad(); loss = bce(s, y, loga, b, w1, w0); loss.backward(); g0 = g0 or [round(v, 5) for v in s.grad.tolist()]; L.append(round(float(loss), 4)); torch.nn.utils.clip_grad_norm_(params, 1.); opt.step(); opt.zero_grad(set_to_none=True)
        s1 = sc(); d = [q - p for p, q in zip(s0, s1)]; fin = all(math.isfinite(v) for v in s1 + L)
        good = fin and {"bro_real": all((g < 0) == (q > .5) for g, q in zip(g0, ys)) and d[0] > d[1] and d[3] > d[2], "mixed": all(g < 0 for g in g0[:2]) and all(g > 0 for g in g0[2:]) and min(d[:2]) > max(d[2:]), "all_one": min(d) > 0, "all_zero": max(d) < 0, "all_half": max(map(abs, g0)) < 1e-6 and max(map(abs, d)) < 1.0}[name]
        ok &= good; res[name] = dict(labels=ys, dloss_dscore=g0, score_before=s0, score_after=s1, loss=L, scale=float(loga.exp()), bias=float(b), ok=good); print(name, json.dumps(res[name]), flush=True)
    os.makedirs(o.out, exist_ok=True); json.dump(res, open(o.out + "/check.json", "w"), indent=1); print("CHECK_OK" if ok else "CHECK_FAIL", flush=True); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["train", "check"]); ap.add_argument("--group", choices=list(GROUPS)); ap.add_argument("--fold", type=int, required=True, choices=[1, 2, 3, 4, 5]); ap.add_argument("--seed", type=int, default=0, choices=[0, 1, 2]); ap.add_argument("--out", required=True)
    ap.add_argument("--stop-after", type=int, default=0, help="quick test only: stop after this many steps, validate half-way and at the end on 3 states; the 558-step schedule is kept"); o = ap.parse_args()
    if not os.path.abspath(o.out).startswith(os.path.abspath(WORK) + "/"): raise SystemExit("--out must be inside %s" % WORK)
    if o.cmd == "train" and not o.group: raise SystemExit("--group is required")
    (train if o.cmd == "train" else check)(o)
