#!/bin/bash
# Step 2: collect branch data on one machine with one or more GPUs. Starts two servers (Qwen3.5-4B candidate proposals and Qwen3.5-4B object localiser)
# on one GPU, runs the shards on all GPUs, prints a summary and stops the servers. Run the same command again to resume; finished trunks are skipped.
# Usage: bash scripts/libero_pro/02_collect_branches.sh [jobs|collect]
#   jobs     only write the job table      collect (default)  write the table if it does not exist, then collect
# Job table (needs the results of step 1 in $INTERJECT_RUNS/full_official):
#   POOL     reseed (default): new trunks with other seeds, no evaluation episodes, no held-out tasks -> jobs_gen2.csv, output gen_vis2
#            official:         unused evaluation episodes of tasks that are not held out -> jobs_genr.csv, output gen_visr (exclude these episodes from the evaluation)
#            first:            evaluation episodes of all tasks, also held-out ones (they serve only as test data) -> jobs_gen.csv, output gen_a
#   HOLDOUT  json file with the key holdout_tasks (default $INTERJECT_DATA/pairs_v1/stats.json if it exists, else splits/libero_pro_holdout_tasks.json)
#   USED     job tables whose trunks must not be used again (default: the other tables listed above, as far as they exist)
#   FAIL_PER_TASK=3  SUCC_PER_TASK=1  MAX_PER_CELL=0 (no limit)
# Collection:
#                              This pool also uses the camera pregrasp arm; the first data set of the paper was made with an older generator whose pregrasp used the simulator position
#            A table given with JOBS is not checked against the held-out tasks; their number is printed as on_held_out_tasks
#   JOBS     job table (default: see POOL)       OUT  output folder (default $INTERJECT_DATA/<see POOL>)
#   GPUS     physical GPU numbers, e.g. "0 1" (default: all)
#   SERVE_GPU  GPU of the two servers (default: the first of GPUS; they need about 23 GB together)
#   SHARDS_PER_GPU, SHARDS_ON_SERVE_GPU  processes per GPU (default: as many as fit, at 10 GB each, at most 6 and 4)
#   NSHARD=24  number of parts of the table (do not change it when resuming)     SHARDS  parts to run, e.g. "0 1 2" (default: all)
#   SUP_CAND_PORT=47811  SUP_VPG_PORT=47851  ports of the servers on 127.0.0.1
#   SUP_CAND_SOURCE, SUP_ARMS, SUP_K, ... are passed on to collect_branches.py (see the top of that file); leave them unset for the standard data.
# Output: $OUT/out_<shard>.jsonl (one line per trunk), log_<shard>.txt, img/, jobs.csv, serve/*.log
# Exit code: 0 complete, 1 some shards not complete, 2 bad settings or missing files, 5 a server did not start, 6 a server died
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh"; . "$(dirname "${BASH_SOURCE[0]}")/common.sh"
MODE="${1:-collect}"; case "$MODE" in jobs|collect) ;; *) echo "usage: $0 [jobs|collect]"; exit 2;; esac
LP="$INTERJECT_ROOT/libero_pro"; D="$INTERJECT_DATA"; NSHARD="${NSHARD:-24}"; POOL="${POOL:-reseed}"
case "$POOL" in reseed) T=jobs_gen2.csv; N=gen_vis2;; official) T=jobs_genr.csv; N=gen_visr;; first) T=jobs_gen.csv; N=gen_a;; *) say "BAD POOL=$POOL"; exit 2;; esac
JOBS="${JOBS:-$D/$T}"; OUT="${OUT:-$D/$N}"
unset CUDA_VISIBLE_DEVICES MUJOCO_EGL_DEVICE_ID   # the workers choose their GPU themselves; use GPUS

# ---------------------------------------------------------------- job table
if [ ! -s "$JOBS" ]; then
  OFFICIAL="$INTERJECT_RUNS/full_official/out_*.jsonl"; compgen -G "$OFFICIAL" > /dev/null || { say "MISSING $OFFICIAL (run 01_evaluate_policy.sh first, or give JOBS)"; exit 2; }
  Q=(--official "$OFFICIAL" --out "$JOBS" --fail-per-task "${FAIL_PER_TASK:-3}" --succ-per-task "${SUCC_PER_TASK:-1}" --max-per-cell "${MAX_PER_CELL:-0}" --nshard "$NSHARD")
  if [ "$POOL" = first ]; then "$PY" "$LP/pregrasp/collect_branches.py" make-jobs "${Q[@]}" || exit 2
  else
    HOLDOUT="${HOLDOUT:-$D/pairs_v1/stats.json}"; [ -s "$HOLDOUT" ] || HOLDOUT="$INTERJECT_ROOT/splits/libero_pro_holdout_tasks.json"
    U=(); if [ -n "${USED+x}" ]; then read -r -a U <<< "$USED"; else for f in "$D/gen_a/jobs.csv" "$D/jobs_gen.csv" "$D/jobs_gen2.csv" "$D/jobs_genr.csv"; do [ -s "$f" ] && U+=("$f"); done; fi
    "$PY" "$LP/make_jobs.py" --pool "$POOL" "${Q[@]}" --stats "$HOLDOUT" --used "${U[@]}" || exit 2
  fi
fi
[ "$MODE" = collect ] || { say "job table: $JOBS"; exit 0; }

# ---------------------------------------------------------------- checks
check_policy_files || exit 2
CS="${SUP_CAND_SOURCE:-llm}"; CP="${SUP_CAND_PORT:-47811}"; VP="${SUP_VPG_PORT:-47851}"
NEED=0; CAND=0; LOC=0   # MiB for the servers
[ "$CS" = llm ] && { CAND=1; NEED=$((NEED + 12000)); }
case ",${SUP_ARMS:-cont,retry,rephrase,subgoal,vpregrasp}," in *,vpregrasp,*) LOC=1; NEED=$((NEED + 10600));; esac
[ "$NEED" = 0 ] || [ -s "$SUP_MODEL/config.json" ] || { say "MISSING Qwen3.5-4B folder $SUP_MODEL (set SUP_MODEL)"; exit 2; }
mkdir -p "$OUT/serve"; lock_out "$OUT" || exit 2; use_table "$JOBS" "$OUT" || exit 2
HO="${HOLDOUT:-$D/pairs_v1/stats.json}"; [ -s "$HO" ] || HO="$INTERJECT_ROOT/splits/libero_pro_holdout_tasks.json"
"$PY" - "$OUT/jobs.csv" "$HO" <<'PY' || { say "REFUSE: the job table has wrong columns or repeated ids"; exit 2; }
import csv, json, sys
H = set(json.load(open(sys.argv[2]))["holdout_tasks"]); R = list(csv.DictReader(open(sys.argv[1]))); need = ["id", "suite", "task", "init_state", "env_seed", "max_steps", "official_success", "official_steps"]
print("JOBS rows", len(R), "evaluation_episodes", sum(r["id"].startswith("full|") for r in R), "on_held_out_tasks", sum("%s:%d" % (r["suite"].split("_")[1], int(r["task"])) in H for r in R) if R and "suite" in R[0] and "task" in R[0] else "?"); sys.exit(not (R and list(R[0]) == need and len({r["id"] for r in R}) == len(R)))
PY
trap stop_started EXIT; trap 'exit 130' INT TERM

read -r -a GPU_IDS <<< "${GPUS:-$(gpu_list)}"; [ "${#GPU_IDS[@]}" -gt 0 ] || { say "no GPU"; exit 2; }
SG="${SERVE_GPU:-${GPU_IDS[0]}}"
if [ "$NEED" -gt 0 ] && [ "$(gpu_room "$SG" "$NEED" 1 1)" != 1 ]; then say "GPU $SG has too little free memory for the servers (about $NEED MiB)"; exit 2; fi
for g in "${GPU_IDS[@]}"; do
  if [ "$g" = "$SG" ]; then n="${SHARDS_ON_SERVE_GPU:-$(gpu_room "$g" "$NEED" 10000 4)}"; else n="${SHARDS_PER_GPU:-$(gpu_room "$g" 0 10000 6)}"; fi
  add_slots "$g" "$n"
done
[ "${#SLOT_GPU[@]}" -gt 0 ] || { say "no memory left for a worker (10 GB each, servers $NEED MiB on GPU $SG); use more GPUs"; exit 2; }
read -r -a WANTED <<< "${SHARDS:-$(seq -s ' ' 0 $((NSHARD - 1)))}"
say "BEGIN out=$OUT jobs=$JOBS gpus=[${GPU_IDS[*]}] serve_gpu=$SG processes=${#SLOT_GPU[@]} shards=${#WANTED[@]}/$NSHARD cand_source=$CS"

# ---------------------------------------------------------------- servers
SENV=(env CUDA_VISIBLE_DEVICES="$SG" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2)
[ "$LOC" = 0 ] || start_server localiser "$OUT/serve/localiser.log" "${SENV[@]}" VPG_MODEL="${VPG_MODEL:-$SUP_MODEL}" "$PY_SUP" -u "$LP/pregrasp/vserve.py" "$VP"
[ "$CAND" = 0 ] || start_server candidates "$OUT/serve/candidates.log" "${SENV[@]}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$PY_SUP" -u "$LP/sup/infer_sup.py" --model "$SUP_MODEL" --port "$CP"
[ "$LOC" = 0 ] || wait_server localiser "vpg server ready" "${SERVER_WAIT_S:-600}" || exit 5
[ "$CAND" = 0 ] || wait_server candidates "SERVING 127.0.0.1:$CP" "${SERVER_WAIT_S:-600}" || exit 5

# ---------------------------------------------------------------- shards
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
worker() {
  export SUP_GPU="$2" SUP_SHARD="$1/$NSHARD"
  exec "$PY" -u "$LP/pregrasp/collect_branches.py" run "$OUT/jobs.csv" "$OUT/out_$1.jsonl" --cand-source "$CS" --cand-port "$CP" --vpg-port "$VP"
}
run_shards "$OUT" "$NSHARD" worker "${WANTED[@]}"; RC=$?
stop_started

"$PY" - "$OUT" <<'PY'
import collections, glob, json, sys
n = err = ck = 0; arms = collections.Counter(); ok = collections.Counter(); ex = collections.Counter(); src = collections.Counter()
for f in glob.glob(sys.argv[1] + "/out_*.jsonl"):
    for l in open(f):
        try: r = json.loads(l)
        except ValueError: continue
        if "error" in r: err += 1; continue
        n += 1; ck += len(r.get("checkpoints") or [])
        for b in r.get("branches") or []:
            if b.get("skipped"): continue
            arms[b["arm"]] += 1; ok[b["arm"]] += bool(b.get("success_in_cap")); src[b.get("cand_source")] += 1
            if b["arm"] == "vpregrasp": ex[str(bool((b.get("vpg") or {}).get("executed")))] += 1
print("SUMMARY trunks", n, "records_with_error", err, "checkpoints", ck, "branches", dict(arms), "success_in_cap", dict(ok), "candidate_sources", dict(src), "vpregrasp_executed", dict(ex))
PY
say "END rc=$RC"; exit "$RC"
