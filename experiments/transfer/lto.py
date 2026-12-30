"""Trainer of the leave-tasks-out test: the normal supervisor trainer (vis_sup_lpv.py train -> sup/train_sup.py main), imported and called with the command line of the pilot supervisor
(scripts/libero_pro/04_train_supervisor.sh, run folder $INTERJECT_RUNS/lpv2_image).
lto.py --fold F --seed S --out DIR [--smoke STEPS]          DIR must be inside $INTERJECT_RUNS/transfer/runs (or /smoke)
Differences from the pilot command: --data (24 tasks), --out, --seed.  One in-process patch: epoch_1..3 and final are not written (disk space); best_val, chosen by the original rule
(top1 on groups_val, ties -> lower regret, then earlier epoch), is.  Saving uses no random numbers, so training is unaffected.  Steps are computed by train_sup (3 epochs)."""
import argparse, json, os, shutil, sys
import lto_common as C
ap = argparse.ArgumentParser(); ap.add_argument("--fold", type=int, required=True, choices=C.FOLDS); ap.add_argument("--seed", type=int, required=True, choices=C.SEEDS); ap.add_argument("--out", required=True); ap.add_argument("--smoke", type=int, default=0); o = ap.parse_args()
out = os.path.abspath(o.out)
if not out.startswith((C.H + "/runs/", C.H + "/smoke/")): raise SystemExit("--out must be inside this directory")
os.environ["VIS_LPV_GEN"] = C.GEN; os.environ["VIS_MODE"] = "image"; os.environ.pop("VIS_SIDE", None); os.environ.pop("SUP_LOGP_IMPL", None)
print("GUARD_OK fold", o.fold, json.dumps(C.check_fold(o.fold)), flush=True)
for x in ("best_val", "metrics.jsonl", "best_val.json", "train_meta.json"):      # leftovers of a killed attempt: training always starts at step 0
    p = os.path.join(out, x); shutil.rmtree(p) if os.path.isdir(p) else os.path.exists(p) and os.remove(p)
sys.path.insert(0, C.P + "/libero_pro/pairs"); import vis_sup_lpv as V, train_sup as TS  # noqa: E402
save = TS.ST.save_lora
TS.ST.save_lora = lambda model, d, cfg: save(model, d, cfg) if os.path.basename(d) == "best_val" else print("not kept:", os.path.basename(d), flush=True)
sys.argv = ["vis_sup_lpv.py", "train", "lpv", "--model", os.environ["SUP_MODEL"], "--data", C.H + "/data/f%d" % o.fold, "--out", out, "--loss", "dpo_sft", "--bsz", "2", "--accum", "8", "--fwd-chunk", "2", "--epochs", "3", "--select-metric", "top1", "--max-len", "2048", "--seed", str(o.seed)]
if o.smoke: sys.argv += ["--max-steps", str(o.smoke), "--eval-max", "3"]
V.main()
a, b = (json.load(open(d + "/train_meta.json"))["args"] for d in (out, C.PILOT)); diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k)); print("ARGS_DIFFERENT_FROM_PILOT", diff, flush=True)
if set(diff) - {"data", "out", "seed"} - ({"max_steps", "eval_max"} if o.smoke else set()): raise SystemExit("recipe differs from the pilot")
print("LTO_TRAIN_OK", flush=True)
