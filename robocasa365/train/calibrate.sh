#!/bin/bash
# One threshold tau from the four score files on tasks that the scoring model has not seen (PROTOCOL.md). CPU only.
# Usage: bash robocasa365/train/calibrate.sh <image|text>          Runs once: an existing cal.json is refused.
# Input:  the four finished runs of train.sh for this mode
# Output: $INTERJECT_RUNS/robocasa365/pool_<mode>/cal.json (field "tau"; inf = never intervene) and cal.txt. The closed loop uses this tau with final/ of fold 0.
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh" || exit 1
m="${1:-}"; case "$m" in image|text) ;; *) echo "usage: $0 <image|text>"; exit 2;; esac
A=(); for f in 0 1 2 3; do r="$INTERJECT_RUNS/robocasa365/train/${m}_pairs_f$f"; [ -f "$r/DONE" ] || { say "not DONE: $r"; exit 4; }; A+=(--run "$INTERJECT_DATA/robocasa365/pairs/pairs_f$f" "$r/scores.jsonl"); done
O="$INTERJECT_RUNS/robocasa365/pool_$m"; [ -e "$O/cal.json" ] && { say "exists, calibration is done once: $O/cal.json"; exit 1; }
mkdir -p "$O" && CUDA_VISIBLE_DEVICES="" "$PY_SUP" "$RCD/cal_task.py" run --out "$O/cal.json" "${A[@]}" 2>&1 | tee "$O/cal.txt"
