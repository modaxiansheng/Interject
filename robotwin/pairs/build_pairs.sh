#!/bin/bash
# Optional single-split builder for preference pairs, groups and SFT rows (CPU).
# Usage: bash robotwin/pairs/build_pairs.sh [options of build_pairs_vpg_rt.py]
#   GX_OUT   name of the branch data below $RT_DATA (default gen_vpg)     PAIRS_OUT  output folder (default $RT_DATA/pairs_vpg; must not exist)
# This split uses 20% of the remaining families as validation. Run robotwin/training/run.sh prepare for the four paper folds.
set -uo pipefail
RTB="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; . "$RTB/env.sh"
GEN="$RT_DATA/${GX_OUT:-gen_vpg}"; OUT="${PAIRS_OUT:-$RT_DATA/pairs_vpg}"
compgen -G "$GEN/out_*.jsonl" > /dev/null || { say "MISSING $GEN/out_*.jsonl (run collect/run_collect.sh first)"; exit 2; }
[ ! -e "$OUT" ] || { say "REFUSE: $OUT exists"; exit 2; }
n=$(ls "$GEN"/out_*.jsonl | wc -l); d=$(ls "$GEN/done" 2>/dev/null | wc -l); [ "$n" = "$d" ] || say "WARNING: $n units have rows, $d are marked done; the collection is not complete"
"$PY_NODE" "$RTB/pairs/build_pairs_vpg_rt.py" --gen "$GEN/out_*.jsonl" --out "$OUT" "$@"
