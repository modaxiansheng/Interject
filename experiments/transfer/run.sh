#!/bin/bash
# Transfer experiment: does the recipe know when to interrupt on tasks it was not trained on?  Rules: PROTOCOL.md.  Everything is written to $INTERJECT_RUNS/transfer (called W below).
# Usage: bash experiments/transfer/run.sh <step>
#   data       build the data of folds 2-5 and the success rate of the plain policy (CPU) -> W/data
#   freeze     write W/FROZEN.txt (sha256 of code and data); every run and the analysis refuse if a listed file changes afterwards
#   train F S  one run on one GPU: train on 24 tasks, score the 8 left-out tasks and the validation episodes of the 24.  F = fold 2-5, S = seed 0|1|2
#   all        the 12 runs one after the other, seed 0 first (or start several "train" commands yourself with different CUDA_VISIBLE_DEVICES)
#   analyze    once, after all 12 runs are finished -> W/result.json
#   test       CPU test of the analysis
# Needs: $INTERJECT_DATA/{gen_vis2,gen_visr,pairs_vis2,pairs_v1,split_v1.json}, $INTERJECT_RUNS/full_official (step 1 of scripts/libero_pro), $INTERJECT_RUNS/lpv2_image/train_meta.json (step 4)
#        and the frozen data of the training-signal experiment (experiments/training_signal/run.sh data, then freeze).
# A finished run (DONE) is skipped; one interrupted in training starts again at step 0; one interrupted in scoring continues.
set -uo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; . "$H/../../scripts/env.sh"; . "$H/../score.sh"
W="$INTERJECT_RUNS/transfer"; LP="$INTERJECT_ROOT/libero_pro"; mkdir -p "$W/runs" "$W/logs" "$W/tmp"; step="${1:-}"

one() {
  local f="$1" s="$2" O; case "$f$s" in [2-5][012]) ;; *) say "bad run $f $s"; return 2;; esac
  O="$W/runs/f${f}_s$s"; mkdir -p "$O"; hold "$O"; [ -f "$O/DONE" ] && { say "already done: $O"; return 0; }
  ( cd "$W" && sha256sum --quiet -c FROZEN.txt ) || { say "REFUSE: not frozen, or files differ from FROZEN.txt"; return 3; }
  one_gpu; export VIS_LPV_GEN="$INTERJECT_DATA/gen_vis[2r]/out_*.jsonl"
  if [ ! -f "$O/TRAINED" ]; then
    say "TRAIN fold $f seed $s"; "$PY_SUP" -u "$H/lto.py" --fold "$f" --seed "$s" --out "$O" > "$O/train.log" 2>&1 < /dev/null && [ -s "$O/best_val/lora.pt" ] && grep -q LTO_TRAIN_OK "$O/train.log" || { say "TRAIN_FAIL, see $O/train.log"; return 1; }
    rm -f "$O/out.jsonl" "$O/val.jsonl"; touch "$O/TRAINED"
  fi
  [ -s "$O/best_val/lora.pt" ] || { say "adapter missing in $O"; return 5; }
  score "$W/data/f$f/states_out.jsonl" "$O/out.jsonl" "$O/best_val" "$LP/pairs/vis_sup_lpv.py" && score "$W/data/f$f/states_val.jsonl" "$O/val.jsonl" "$O/best_val" "$LP/pairs/vis_sup_lpv.py" || return 1
  touch "$O/DONE"; say "DONE $O"
}

case "$step" in
  data) "$PY_SUP" -u "$H/mk_data.py" all;;
  freeze) cd "$W" && [ ! -e FROZEN.txt ] && [ -s data/base_rate.json ] || { say "FROZEN.txt exists or no data"; exit 1; }
        rel() { local x; for x; do realpath --relative-to="$W" "$x"; done; }
        sha256sum $(rel "$H"/{lto_common,lto,mk_data,analyze}.py "$H/folds.json" "$LP"/gate/{calibrate,uni_gate,strict_lp}.py "$LP"/pairs/{vis_sup_lpv,strict_lp_vpg,build_pairs_vpg2}.py "$LP"/sup/{train_sup,sup_tok,sup_common,build_pairs}.py "$INTERJECT_DATA"/pairs_vis2/{pairs_train,groups_val}.jsonl "$INTERJECT_RUNS/lpv2_image/train_meta.json") \
          data/f?/{groups_val,pairs_train,states_out,states_val}.jsonl data/base_rate.json data/folds_info.json > FROZEN.txt.tmp && mv FROZEN.txt.tmp FROZEN.txt && wc -l FROZEN.txt;;
  train) one "${2:-}" "${3:-}";;
  all) for s in 0 1 2; do for f in 2 3 4 5; do ( one $f $s ) || exit; done; done;;
  analyze) "$PY_SUP" "$H/analyze.py" run;;
  test) "$PY_SUP" "$H/analyze.py" selftest;;
  *) sed -n '2,14p' "${BASH_SOURCE[0]}"; exit 2;;
esac
