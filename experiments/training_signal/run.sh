#!/bin/bash
# Training-signal experiment.  Rules: PROTOCOL.md.  Everything is written to $INTERJECT_RUNS/training_signal (called W below).
# Usage: bash experiments/training_signal/run.sh <step>
#   heldout    collect the branches of the 185 evaluation-only trunks (GPU, simulator) -> $INTERJECT_DATA/gen_ho
#   data       build the first design's data and the five folds, then the test sets (CPU) -> W/first_design, W/data, W/HELDOUT.txt
#   freeze     write W/FROZEN.txt (sha256 of code, data and test sets); every run and the analysis refuse if a listed file changes afterwards
#   train G F S   one run on one GPU: train, choose the validation point, score the test states.  G = AR|BR|BRo|C|D, F = fold 1-5, S = seed 0|1|2; C and D: fold 1 only
#   all        the 51 runs one after the other (or start several "train" commands yourself with different CUDA_VISIBLE_DEVICES)
#   analyze    once, after all 51 runs are finished -> W/result.json
#   power [N P]   simulated power of the reading rule, N experiments per seed (170), P processes (default: all cores)
#   test       CPU tests of the analysis and of the outcome loss
# Needs: $INTERJECT_DATA/{gen_vis2,gen_visr,pairs_vis2,pairs_v1,split_v1.json} and the normal image supervisor $INTERJECT_RUNS/lpv2_image (its train_meta.json is the recipe).
# A finished run (DONE) is skipped; one interrupted in training starts again at step 0; one interrupted in scoring continues.
set -uo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; . "$H/../../scripts/env.sh"; . "$H/../score.sh"
W="$INTERJECT_RUNS/training_signal"; LP="$INTERJECT_ROOT/libero_pro"; G0="$INTERJECT_DATA/gen_vis[2r]/out_*.jsonl"; mkdir -p "$W/runs"; step="${1:-}"

one() {
  local g="$1" f="$2" s="$3" O; case "$g$f$s" in AR[1-5][012]|BR[1-5][012]|BRo[1-5][012]|C1[012]|D1[012]) ;; *) say "bad run $g $f $s"; return 2;; esac
  O="$W/runs/${g}_f${f}_s$s"; mkdir -p "$O"; hold "$O"; [ -f "$O/DONE" ] && { say "already done: $O"; return 0; }
  ( cd "$W" && sha256sum --quiet -c FROZEN.txt && sha256sum --quiet -c HELDOUT.txt ) || { say "REFUSE: not frozen, or files differ from FROZEN.txt / HELDOUT.txt"; return 3; }
  one_gpu; export VIS_LPV_GEN="$G0"
  if [ ! -f "$O/TRAINED" ]; then
    say "TRAIN $g fold $f seed $s"; "$PY_SUP" -u "$H/exp2.py" train --group "$g" --fold "$f" --seed "$s" --out "$O" > "$O/train.log" 2>&1 < /dev/null && [ -s "$O/best/lora.pt" ] || { say "TRAIN_FAIL, see $O/train.log"; return 1; }
    rm -f "$O/test.jsonl" "$O/heldout_new.jsonl"; touch "$O/TRAINED"
  fi
  [ -s "$O/best/lora.pt" ] || { say "adapter missing in $O"; return 5; }
  score "$W/data/f$f/states_test.jsonl" "$O/test.jsonl" "$O/best" "$LP/pairs/vis_sup_lpv.py" || return 1
  if [ "$f" = 1 ]; then VIS_LPV_GEN="$INTERJECT_DATA/gen_ho/out_*.jsonl" score "$W/data/f1/states_ho_new.jsonl" "$O/heldout_new.jsonl" "$O/best" "$LP/pairs/vis_sup_lpv.py" || return 1; fi
  touch "$O/DONE"; say "DONE $O"
}

case "$step" in
  heldout) JOBS="$H/heldout_jobs.csv" OUT="$INTERJECT_DATA/gen_ho" bash "$INTERJECT_ROOT/scripts/libero_pro/02_collect_branches.sh";;
  data) set -e; "$PY_SUP" -u "$H/mk_data.py"; ( cd "$W/first_design" && find data -name '*.jsonl' | sort | xargs sha256sum > FROZEN.txt )
        "$PY_SUP" -u "$H/mk_folds.py"; "$PY_SUP" -u "$H/mk_ho.py";;
  freeze) cd "$W" && [ ! -e FROZEN.txt ] || { say "FROZEN.txt exists or no data"; exit 1; }
        rel() { local x; for x; do realpath --relative-to="$W" "$x"; done; }
        sha256sum $(rel "$H"/{exp2,analyze,mk_data,mk_folds,mk_ho}.py "$H"/{folds.json,raw_index.jsonl,heldout_jobs.csv} "$LP"/gate/{calibrate,uni_gate}.py "$LP"/pairs/{vis_sup_lpv,strict_lp_vpg,build_pairs_vpg2}.py "$LP"/sup/{train_sup,sup_common,build_pairs}.py "$INTERJECT_DATA/pairs_vis2/pairs_train.jsonl" "$INTERJECT_RUNS/lpv2_image/train_meta.json") \
          data/f?/{AR,BRo}_s?.jsonl data/f?/BR_s?/*.jsonl data/f?/states_{train,val,test}.jsonl data/f1/states_ho_new.jsonl data/heldout_flags.json data/folds_info.json > FROZEN.txt.tmp && mv FROZEN.txt.tmp FROZEN.txt && wc -l FROZEN.txt;;
  train) one "${2:-}" "${3:-}" "${4:-}";;
  all) for s in 0 1 2; do for f in 1 2 3 4 5; do for g in AR BR BRo; do ( one $g $f $s ) || exit; done; done; for g in C D; do ( one $g 1 $s ) || exit; done; done;;
  analyze) "$PY_SUP" "$H/analyze.py" run "$W/runs" "$W/result.json";;
  power) "$PY_SUP" "$H/power_sim/fit_truth.py" && "$PY_SUP" "$H/power_cv.py" "${2:-170}" "${3:-$(nproc)}";;
  test) "$PY_SUP" "$H/analyze.py" selftest && "$PY_SUP" "$H/test_loss.py";;
  *) sed -n '2,17p' "${BASH_SOURCE[0]}"; exit 2;;
esac
