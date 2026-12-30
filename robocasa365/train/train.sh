#!/bin/bash
# Train the supervisor of one fold (Qwen3.5-4B LoRA, loss = DPO + SFT) and score every state of its validation tasks. One GPU.
# Usage: bash robocasa365/train/train.sh <image|text> <fold 0..3>          All eight runs: for m in image text; do for f in 0 1 2 3; do ...; done; done
# Environment: CUDA_VISIBLE_DEVICES (default 0)
# Input:  $INTERJECT_DATA/robocasa365/pairs/pairs_f<fold>/ (build_folds.sh) and the branch data with their images
# Output: $INTERJECT_RUNS/robocasa365/train/<mode>_pairs_f<fold>/ with final/ (adapter of the last epoch, the one to use), scores.jsonl, train_meta.json, metrics.jsonl, logs, DONE
# A finished run is skipped. A run that was stopped starts again at step 0.
# The adapter is always the one of the last epoch (3): the validation tasks must not choose the model that they calibrate (PROTOCOL.md, decision 4). There is no tau per fold; see calibrate.sh.
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh" || exit 1
m="${1:-}"; f="${2:-}"; case "$m:$f" in image:[0-3]|text:[0-3]) ;; *) echo "usage: $0 <image|text> <fold 0..3>"; exit 2;; esac
N="pairs_f$f"; DATA="$INTERJECT_DATA/robocasa365/pairs/$N"; O="$INTERJECT_RUNS/robocasa365/train/${m}_$N"; L="$RC_TMP/train_${m}_$N"; mkdir -p "$O"
exec > >(tee -a "$O/job.log") 2>&1
[ -f "$O/DONE" ] && { say "already DONE: $O"; exit 0; }
exec 8> "$O/.lock"; flock -n 8 || { say "REFUSE: another run is using $O"; exit 4; }
[ -s "$DATA/stats.json" ] || { say "MISSING $DATA (run pairs/build_folds.sh)"; exit 1; }
[ -s "$SUP_MODEL/config.json" ] || { say "MISSING model folder $SUP_MODEL"; exit 1; }
say "TRAIN_BEGIN mode=$m data=$DATA"
# data finished by build.py, one render_fix identity, branch data unchanged since the gate; prints the folder of the branch data
GEN="$("$PY_SUP" - "$DATA" "$RCD" <<'PYEOF'
import glob, json, os, sys
sys.path.insert(0, sys.argv[2]); import rules as U
d = sys.argv[1]; s = json.load(open(d + "/stats.json")); t = s["train_c1225"]; assert s["vpg_rc"]["all_prompts_pass_whitelist"] is True and t["test_only"] is False
g = U.GEN; M = json.load(open(U.DATA + "/robocasa365/gate_%s.json" % os.path.basename(g))); assert M["gen"] == g and M["identity"] == t["gate"]["identity"] and len(M["files"]) > 0
assert {os.path.relpath(f, g) for f in glob.glob(g + "/out_*.jsonl") + glob.glob(g + "/img/*.tar")} == set(M["files"]) and all(U.sha(os.path.join(g, k)) == v for k, v in M["files"].items()), "branch data changed"
print(g)
PYEOF
)" && [ -d "$GEN" ] || { say "REFUSE: data check"; exit 2; }
V="$RCD/train/vis_sup_rcv.py"; say "DATA_CHECK_OK gen=$GEN"
sha256sum "$RCD/rules.py" "$RCD/cal_task.py" "$V" "$RCD/pairs/strict_rc_vpg.py" "$INTERJECT_ROOT"/libero_pro/pairs/vis_sup_lpv.py "$INTERJECT_ROOT"/libero_pro/sup/{train_sup,sup_tok}.py "$INTERJECT_ROOT"/libero_pro/gate/{calibrate,uni_gate}.py "$DATA"/*.jsonl
unset RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT VIS_SIDE SUP_LOGP_IMPL
export VIS_MODE="$m" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True RCV_GEN="$GEN/out_*.jsonl" RCV_IMG="$RC_TMP/train_img_${m}_$N"
if [ "$m" = image ]; then
  mkdir -p "$RCV_IMG"; while IFS= read -r t; do tar xf "$t" -C "$RCV_IMG" || { say "REFUSE: bad archive $t"; exit 2; }; done < <(ls -tr "$GEN"/img/*.tar)     # oldest first
  "$PY_SUP" "$V" cover "$DATA" || { say "REFUSE: images are missing"; exit 2; }
fi
T0=$(date +%s); rm -rf -- "$L"; mkdir -p "$L"
"$PY_SUP" -u "$V" train --model "$SUP_MODEL" --data "$DATA" --out "$L" --loss dpo_sft --bsz 2 --accum 8 --fwd-chunk 2 --epochs 3 --select-metric top1 --max-len 2048 > "$O/train.log" 2>&1 < /dev/null
rc=$?; say "train rc=$rc wall_s=$(( $(date +%s) - T0 ))"; tail -4 "$O/train.log" | cut -c1-500; AD="$L/final"
[ "$rc" = 0 ] && grep -q TRAIN_END "$O/train.log" && [ -s "$AD/lora.pt" ] || { say TRAIN_FAIL; exit 1; }
cp "$L"/train_meta.json "$L"/metrics.jsonl "$L"/best_val.json "$O/"
mkdir -p "$O/final" && cp "$AD"/* "$O/final/" && cp "$L/train_meta.json" "$O/final/" && cmp "$AD/lora.pt" "$O/final/lora.pt" || { say COPY_FAIL; exit 1; }
ST="$DATA/states_val.jsonl"; SC="$O/scores.jsonl"; rm -f "$SC"; T1=$(date +%s)
"$PY_SUP" -u "$V" score "$SUP_MODEL" "$AD" "$SC" "$ST" > "$O/score.log" 2>&1 < /dev/null || { say SCORE_FAIL; tail -5 "$O/score.log"; exit 1; }
[ "$(wc -l < "$SC")" = "$(wc -l < "$ST")" ] || { say "SCORE_FAIL rows $(wc -l < "$SC") of $(wc -l < "$ST")"; exit 1; }
say "score wall_s=$(( $(date +%s) - T1 )) rows $(wc -l < "$SC")"
sha256sum "$O/final/lora.pt" "$SC" "$DATA"/*.jsonl > "$O/RESULT_SHA.txt"
rm -rf -- "$L" "$RCV_IMG"; touch "$O/DONE"; say "TRAIN_OK $O total_s=$(( $(date +%s) - T0 ))"
