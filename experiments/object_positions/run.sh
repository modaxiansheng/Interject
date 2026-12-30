#!/bin/bash
# Object-position experiment: does the supervisor choose better on new tasks when the prompt also gives the object positions of the simulator?  A diagnosis, not part of the method.
# Rules: PROTOCOL.md.  P0 = the transfer experiment, P1 = P0 + object lines, P2 = P0 + the object lines of another episode.  Everything is written to $INTERJECT_RUNS/object_positions (called W below).
# Usage: bash experiments/object_positions/run.sh <step>
#   data p1|p2      write the data of a version from those of the transfer experiment (CPU) -> W/<version>.  p2 stops as long as states have no donor (PROTOCOL.md, limit 4)
#   freeze [p2]     write W/FROZEN.txt (or W/FROZEN_P2.txt); every run and the analysis refuse if a listed file changes afterwards
#   train V F S     one run on one GPU: V = p1|p2, F = fold 2-5, S = seed 0|1|2          all V    the 12 runs of a version one after the other
#   analyze         once, after the 12 runs of P0 and of P1 are finished -> W/result_p1.json
#   analyze2        P1 against P2, only after the verdict "helps" and the 12 runs of P2 -> W/result_p2.json
#   test            CPU test of the analysis
# Needs: the frozen data of the transfer experiment (experiments/transfer/run.sh data, freeze) and the same inputs as that experiment.
set -uo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; . "$H/../../scripts/env.sh"; . "$H/../score.sh"
W="$INTERJECT_RUNS/object_positions"; T="$INTERJECT_RUNS/transfer"; mkdir -p "$W/tmp"; step="${1:-}"

one() {
  local v="$1" f="$2" s="$3" O; case "$v$f$s" in p[12][2-5][012]) ;; *) say "bad run $v $f $s"; return 2;; esac
  O="$W/$v/runs/f${f}_s$s"; mkdir -p "$O"; hold "$O"; [ -f "$O/DONE" ] && { say "already done: $O"; return 0; }
  ( cd "$W" && sha256sum --quiet -c FROZEN.txt ) && ( cd "$T" && sha256sum --quiet -c FROZEN.txt ) || { say "REFUSE: not frozen, or files differ from FROZEN.txt here or in the transfer experiment"; return 3; }
  [ "$v" = p1 ] || { grep -q '^ "verdict": 2,' "$W/result_p1.json" 2>/dev/null && ( cd "$W" && sha256sum --quiet -c FROZEN_P2.txt ); } || { say "REFUSE: P2 only after the verdict \"helps\" and with frozen P2 data"; return 3; }
  one_gpu; export VIS_LPV_GEN="$INTERJECT_DATA/gen_vis[2r]/out_*.jsonl"
  if [ ! -f "$O/TRAINED" ]; then
    say "TRAIN $v fold $f seed $s"; "$PY_SUP" -u "$H/obj.py" "$v" train --fold "$f" --seed "$s" --out "$O" > "$O/train.log" 2>&1 < /dev/null && [ -s "$O/best_val/lora.pt" ] && grep -q LTO_TRAIN_OK "$O/train.log" || { say "TRAIN_FAIL, see $O/train.log"; return 1; }
    rm -f "$O/out.jsonl" "$O/val.jsonl"; touch "$O/TRAINED"
  fi
  [ -s "$O/best_val/lora.pt" ] || { say "adapter missing in $O"; return 5; }
  score "$W/$v/data/f$f/states_out.jsonl" "$O/out.jsonl" "$O/best_val" "$H/obj.py" "$v" && score "$W/$v/data/f$f/states_val.jsonl" "$O/val.jsonl" "$O/best_val" "$H/obj.py" "$v" || return 1
  touch "$O/DONE"; say "DONE $O"
}

case "$step" in
  data) case "${2:-}" in p1|p2) "$PY_SUP" -u "$H/mk_obj.py" "$2";; *) say "data p1 or data p2"; exit 2;; esac;;
  freeze) v="${2:-p1}"; F=FROZEN.txt; [ "$v" = p2 ] && F=FROZEN_P2.txt; cd "$W" && [ ! -e $F ] && [ -d "$v/data/f2" ] || { say "$F exists or no data"; exit 1; }
        rel() { local x; for x; do realpath --relative-to="$W" "$x"; done; }
        L=(); [ "$v" = p1 ] && L=($(rel "$H"/{obj_common,obj,mk_obj,analyze_obj}.py "$T/FROZEN.txt"))
        sha256sum "${L[@]}" "$v/folds.json" "$v/data/base_rate.json" "$v"/data/f?/{groups_val,pairs_train,states_out,states_val}.jsonl > $F.tmp && mv $F.tmp $F && wc -l $F;;
  train) one "${2:-}" "${3:-}" "${4:-}";;
  all) for s in 0 1 2; do for f in 2 3 4 5; do ( one "${2:-}" $f $s ) || exit; done; done;;
  analyze) "$PY_SUP" "$H/analyze_obj.py" run;;
  analyze2) "$PY_SUP" "$H/analyze_obj.py" run2;;
  test) "$PY_SUP" "$H/analyze_obj.py" selftest;;
  *) sed -n '2,12p' "${BASH_SOURCE[0]}"; exit 2;;
esac
