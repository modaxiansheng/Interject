#!/bin/bash
# Train the supervisor: Qwen3.5-4B LoRA, loss = DPO + 0.2 x SFT, checkpoint chosen by top1 on the validation groups. One GPU.
# Usage: bash scripts/libero_pro/04_train_supervisor.sh [image|text]      image (default): the two camera images are part of the input; text: same code without images (control)
# Environment: PAIRS        folder from 03_build_pairs.sh (default $INTERJECT_DATA/pairs_vis2)
#              VIS_LPV_GEN  glob of the branch records whose images are used (default: gen_vis2 and gen_visr in $INTERJECT_DATA)
#              SMOKE=1      only 4 training steps, output in <run>_smoke; missing images are allowed
#              CUDA_VISIBLE_DEVICES (default 0)
# Output: $INTERJECT_RUNS/lpv2_<mode>/ with best_val/ (the adapter to use), epoch_N/, metrics.jsonl, train_meta.json, train.log
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
m="${1:-image}"; case "$m" in image|text) ;; *) echo "usage: $0 [image|text]"; exit 2;; esac
D="${PAIRS:-$INTERJECT_DATA/pairs_vis2}"; export VIS_LPV_GEN="${VIS_LPV_GEN:-$INTERJECT_DATA/gen_vis[2r]/out_*.jsonl}"; V="$INTERJECT_ROOT/libero_pro/pairs/vis_sup_lpv.py"
SM="${SMOKE:-0}"; X=""; [ "$SM" = 1 ] && X="_smoke"; O="$INTERJECT_RUNS/lpv2_$m$X"; mkdir -p "$O"
[ -s "$D/pairs_train.jsonl" ] || { say "MISSING $D/pairs_train.jsonl (run 03_build_pairs.sh)"; exit 1; }
command -v "$PY_SUP" > /dev/null || { say "MISSING python $PY_SUP (set PY_SUP)"; exit 1; }
[ -f "$SUP_MODEL/config.json" ] || { say "MISSING model folder $SUP_MODEL"; exit 1; }
[ -f "$O/TRAINED" ] && { say "already trained: $O"; exit 0; }
unset RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT
export VIS_MODE="$m" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# Image mode: every training pair and every held-out group must have its images (CPU check).
if [ "$m" = image ]; then
  "$PY_SUP" - "$D" "$(dirname "$V")" <<'PYEOF' || { [ "$SM" = 1 ] || { say "REFUSE: images are missing (copy the img/ folders of the branch records)"; exit 2; }; }
import json, os, sys
sys.path.insert(0, sys.argv[2]); import vis_sup_lpv as V
ix = V.img_index("lpv"); bad = 0; tot = 0
for f in ("pairs_train", "pairs_val", "groups_val", "groups_test_unseen"):
    R = [json.loads(l) for l in open(os.path.join(sys.argv[1], f + ".jsonl"))]; miss = sum(V.row_key(x) not in ix for x in R); bad += miss; tot += len(R); print("IMG_COVER", f, "rows", len(R), "missing", miss)
print("IMG_INDEX checkpoints", len(ix), "cams", sorted({k for v in ix.values() for k, _ in v}), "rows", tot, "missing", bad); sys.exit(1 if bad else 0)
PYEOF
fi
EXTRA=(); [ "$SM" = 1 ] && EXTRA=(--max-steps 4)
[ -s "$O/train.log" ] && mv "$O/train.log" "$O/train.log.try_$(date +%Y%m%d_%H%M%S)"
say "TRAIN mode=$m data=$D out=$O"
"$PY_SUP" -u "$V" train lpv --model "$SUP_MODEL" --data "$D" --out "$O" --loss dpo_sft --bsz 2 --accum 8 --fwd-chunk 2 --epochs 3 --select-metric top1 --max-len 2048 ${EXTRA[@]+"${EXTRA[@]}"} > "$O/train.log" 2>&1 < /dev/null
rc=$?; tail -4 "$O/train.log" | cut -c1-400
[ "$rc" = 0 ] && { [ -s "$O/best_val/lora.pt" ] || [ -s "$O/final/lora.pt" ]; } || { say "TRAIN_FAIL rc=$rc, see $O/train.log"; exit 1; }
touch "$O/TRAINED"; say "TRAIN_OK $O"
