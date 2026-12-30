#!/bin/bash
# Branch records -> same-state training pairs of the supervisor (CPU, a few minutes).
# Usage: bash scripts/libero_pro/03_build_pairs.sh [output folder, default $INTERJECT_DATA/pairs_vis2] [globs of branch records..., default gen_vis2 and gen_visr in $INTERJECT_DATA]
# Needs: the branch records with images (02_collect_branches.sh) and the reference build that fixes the task split and the pair rule:
#        $INTERJECT_DATA/pairs_v1/ and $INTERJECT_DATA/split_v1.json (see libero_pro/pairs/build_pairs_vpg2.py).
#        Without the released reference build an empty one also works: pairs_v1/stats.json = {"holdout_tasks": [...], "args": {...}} (args: the options of
#        libero_pro/sup/build_pairs.py), empty files pairs_v1/{pairs,groups}_{train,val,test_unseen}.jsonl, and split_v1.json = {"split": {}, "hold": [same tasks],
#        "args": {same args}}. All trunks then count as new (val: 1/4 by hash of the id), so the split differs from the released one.
# Output: {pairs,groups,sft}_{train,val,test_unseen}.jsonl and stats.json; log in <output folder>.log
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
OUT="${1:-$INTERJECT_DATA/pairs_vis2}"; [ $# -gt 0 ] && shift
[ $# -gt 0 ] || set -- "$INTERJECT_DATA/gen_vis2/out_*.jsonl" "$INTERJECT_DATA/gen_visr/out_*.jsonl"
[ -s "$INTERJECT_DATA/pairs_v1/stats.json" ] || { say "MISSING $INTERJECT_DATA/pairs_v1/stats.json (reference build with the task split)"; exit 1; }
mkdir -p "$(dirname "$OUT")"
"$PY" -u "$INTERJECT_ROOT/libero_pro/pairs/build_pairs_vpg2.py" --gen "$@" --out "$OUT" > "$OUT.log" 2>&1 && grep -q BUILD_PAIRS_VPG_OK "$OUT.log" || { say "BUILD_FAIL, see $OUT.log"; tail -5 "$OUT.log"; exit 1; }
wc -l "$OUT"/*.jsonl; say "BUILD_OK $OUT"
