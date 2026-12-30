#!/bin/bash
# Step 1: evaluate the plain policy on LIBERO-PRO (full table: 8000 episodes) on one machine with one or more GPUs.
# Run the same command again to resume; finished episodes are skipped.
# Usage: bash scripts/libero_pro/01_evaluate_policy.sh
# Settings (environment variables):
#   JOBS            episode table (default $INTERJECT_DATA/jobs_full.csv; written by make_eval_table.py if it does not exist)
#   OUT             output folder (default $INTERJECT_RUNS/full_official)
#   GPUS            physical GPU numbers, e.g. "0 1" (default: all)
#   SHARDS_PER_GPU  processes per GPU (default: as many as fit, at 10 GB each, at most 6)
#   NSHARD          number of parts of the table (default 12; do not change it when resuming)
#   SHARDS          parts to run, e.g. "0 1 2" (default: all)
#   TAG             full (default) or smoke; only a label in the records
# Output: $OUT/out_<shard>.jsonl (one line per episode), log_<shard>.txt, jobs.csv
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh"; . "$(dirname "${BASH_SOURCE[0]}")/common.sh"
LP="$INTERJECT_ROOT/libero_pro"; JOBS="${JOBS:-$INTERJECT_DATA/jobs_full.csv}"; OUT="${OUT:-$INTERJECT_RUNS/full_official}"; NSHARD="${NSHARD:-12}"
unset CUDA_VISIBLE_DEVICES MUJOCO_EGL_DEVICE_ID   # the workers choose their GPU themselves; use GPUS
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

check_policy_files || exit 2
[ "$JOBS" != "$INTERJECT_DATA/jobs_full.csv" ] || [ -s "$JOBS" ] || "$PY" "$LP/make_eval_table.py" "$JOBS" || exit 2
mkdir -p "$OUT"; lock_out "$OUT" || exit 2; use_table "$JOBS" "$OUT" || exit 2
trap stop_started EXIT; trap 'exit 130' INT TERM

read -r -a GPU_IDS <<< "${GPUS:-$(gpu_list)}"
for g in "${GPU_IDS[@]}"; do n="${SHARDS_PER_GPU:-$(gpu_room "$g" 0 10000 6)}"; add_slots "$g" "$n"; done
[ "${#SLOT_GPU[@]}" -gt 0 ] || { say "no GPU with enough free memory (10 GB per process)"; exit 2; }
read -r -a WANTED <<< "${SHARDS:-$(seq -s ' ' 0 $((NSHARD - 1)))}"
say "BEGIN out=$OUT gpus=[${GPU_IDS[*]}] processes=${#SLOT_GPU[@]} shards=${#WANTED[@]}/$NSHARD"

worker() { exec "$PY" -u "$LP/evaluate_policy.py" --jobs "$OUT/jobs.csv" --out "$OUT/out_$1.jsonl" --gpu "$2" --shard "$1/$NSHARD" --tag "${TAG:-full}"; }
run_shards "$OUT" "$NSHARD" worker "${WANTED[@]}"; RC=$?

"$PY" - "$OUT" <<'PY'
import glob, json, sys
R = {}; err = 0
for f in sorted(glob.glob(sys.argv[1] + "/out_*.jsonl")):
    for l in open(f):
        try: r = json.loads(l)
        except ValueError: continue
        if r.get("program_error") or r.get("success") is None: err += 1; continue
        R.setdefault(r["id"], r)
cells = {}
for r in R.values(): c = cells.setdefault(r["suite"], [0, 0]); c[0] += r["success"]; c[1] += 1
for k in sorted(cells): print("%-24s %4d / %4d" % (k, *cells[k]))
print("SUMMARY episodes %d successes %d records_with_program_error %d" % (len(R), sum(r["success"] for r in R.values()), err))
PY
say "END rc=$RC"; exit "$RC"
