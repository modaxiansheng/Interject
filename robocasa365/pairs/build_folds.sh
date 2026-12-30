#!/bin/bash
# Check the finished collection (gate.py, once), then build the training pairs and the validation states of the 4 cross-fitting folds. CPU only.
# Usage: bash robocasa365/pairs/build_folds.sh          Folds that are already built are skipped.
# Input:  $INTERJECT_DATA/robocasa365/gen_vpg/ (run_collect.sh)
# Output: $INTERJECT_DATA/robocasa365/gate_gen_vpg.json and pairs/pairs_f0 .. pairs_f3, build log pairs/build_f<k>.log
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh" || exit 1
B="$INTERJECT_DATA/robocasa365"; mkdir -p "$B/pairs"
command -v "$PY_SUP" > /dev/null || { say "MISSING python $PY_SUP (set PY_SUP)"; exit 1; }
[ -s "$B/gate_gen_vpg.json" ] || "$PY_SUP" "$RCD/pairs/gate.py" || { say "GATE_REFUSE: the collection is not complete, or it changed in the last 5 minutes"; exit 1; }
for f in 0 1 2 3; do
  n="pairs_f$f"; l="$B/pairs/build_f$f.log"
  [ -d "$B/pairs/$n" ] || "$PY_SUP" "$RCD/pairs/build.py" --name "$n" --fold "$f" > "$l" 2>&1
  grep -q BUILD_OK "$l" || { say "BUILD_FAIL fold $f (remove $B/pairs/$n before the next try)"; tail -5 "$l"; exit 1; }
  say "BUILD_OK $n"; grep -E "^(FLIP_PAIRS|BASE) " "$l"
done
