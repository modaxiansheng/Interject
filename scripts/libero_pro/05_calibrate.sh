#!/bin/bash
# Score the held-out groups with the trained supervisor (one GPU), then choose the threshold tau (CPU).
# Usage: bash scripts/libero_pro/05_calibrate.sh [image|text]
# Environment: PAIRS, VIS_LPV_GEN, SMOKE, CUDA_VISIBLE_DEVICES as in 04_train_supervisor.sh
#              BASE_SUCCESS  success rate of the plain policy, used to weight successful and failed episodes (default 0.52)
# Output: $INTERJECT_RUNS/lpv2_<mode>/scores.jsonl (log-probabilities of every action with and without the adapter) and tau.txt.
# tau.txt holds the results of libero_pro/gate/calibrate.py; the lines "reward" use score = logp(adapter) - logp(base), the score of the server.
#   first block:  tau* from the validation groups (seen tasks), checked on the groups of the unseen tasks; pregrasp allowed (CAL_PG=1), then without it (CAL_PG=0);
#   second block: tau* from all held-out groups.
#   tau* = inf means: do not intervene. The stricter rule for the final supervisor is docs/threshold_rule.md (libero_pro/gate/final_tau.py).
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
m="${1:-image}"; case "$m" in image|text) ;; *) echo "usage: $0 [image|text]"; exit 2;; esac
D="${PAIRS:-$INTERJECT_DATA/pairs_vis2}"; export VIS_LPV_GEN="${VIS_LPV_GEN:-$INTERJECT_DATA/gen_vis[2r]/out_*.jsonl}"; V="$INTERJECT_ROOT/libero_pro/pairs/vis_sup_lpv.py"; BS="${BASE_SUCCESS:-0.52}"
SM="${SMOKE:-0}"; X=""; [ "$SM" = 1 ] && X="_smoke"; O="$INTERJECT_RUNS/lpv2_$m$X"; SC="$O/scores.jsonl"
AD="$O/best_val"; [ -s "$AD/lora.pt" ] || AD="$O/final"; [ -s "$AD/lora.pt" ] || { say "MISSING adapter in $O (run 04_train_supervisor.sh)"; exit 1; }
unset RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT
export VIS_MODE="$m" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
GV="$D/groups_val.jsonl"; GT="$D/groups_test_unseen.jsonl"
if [ "$SM" = 1 ]; then mkdir -p "$O/g"; head -3 "$GV" > "$O/g/groups_val.jsonl"; head -3 "$GT" > "$O/g/groups_test_unseen.jsonl"; GV="$O/g/groups_val.jsonl"; GT="$O/g/groups_test_unseen.jsonl"; rm -f "$SC"; fi
# Finished rows are kept, so an interrupted run can be started again. Delete scores.jsonl after a new training run.
"$PY_SUP" -u "$V" score lpv "$SUP_MODEL" "$AD" "$SC" "$GV" "$GT" > "$O/score.log" 2>&1 || { say "SCORE_FAIL, see $O/score.log"; tail -5 "$O/score.log"; exit 1; }
say "scored rows $(wc -l < "$SC"), skipped without image $(grep -c 'SKIP no image' "$O/score.log")"
C="$INTERJECT_ROOT/libero_pro/gate/cal2.py"
for pg in 1 0; do
  echo "== $m, allow_pregrasp=$pg, rows $(wc -l < "$SC"): tau from groups_val, checked on groups_test_unseen"; CAL_PG=$pg "$PY_SUP" "$C" "$SC" "$BS" groups_val groups_test 2>&1 | grep -A2 "^reward"
  echo "-- tau from all held-out groups"; CAL_PG=$pg "$PY_SUP" "$C" "$SC" "$BS" groups_ 2>&1 | grep "^reward"
done | tee "$O/tau.txt"
