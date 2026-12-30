#!/bin/bash
# Closed-loop evaluation on LIBERO-PRO on one machine with one or more GPUs.
# Every GPU runs one supervisor server, one camera localiser server and several workers; a worker only talks to the servers of its own GPU.
# The episodes of the job table are cut into shards; each arm runs every shard, and the arms of one shard are next to each other in the queue.
#
# usage:  VCL_RUN=<name> VCL_JOBS=<csv> VCL_TABLE=<kind> VCL_TAU=<tau> VCL_ADAPTER=<folder with lora.pt> bash scripts/libero_pro/06_closed_loop.sh
# example (plain policy and supervisor on the pilot episodes):
#   VCL_RUN=pilot VCL_JOBS=libero_pro/closed_loop/jobs_pilot.csv VCL_TABLE=pilot VCL_TAU=0.5 VCL_ADAPTER=runs/lpv2_image/best_val bash scripts/libero_pro/06_closed_loop.sh
#
# required
#   VCL_RUN      output folder name; results go to $INTERJECT_RUNS/closed_loop/<VCL_RUN>
#   VCL_JOBS     job table (csv: id,suite,task,init_state,env_seed,max_steps), relative to the repository root or absolute
#   VCL_TABLE    what the table holds, checked before the start: official = episodes of jobs_full.csv only;
#                pilot = held-out tasks only, no official episode; train = no held-out task, no official episode
#   VCL_TAU      threshold chosen with 05_calibrate.sh, a number, inf (never interrupt) or -inf; only needed with a supervisor arm
# optional
#   VCL_ARMS     "plain sup" (default).  Names starting with "plain" run the plain policy, all other names run the supervisor
#   VCL_ADAPTER  folder with lora.pt, relative to the repository root or absolute; "base" (default) = the model without adapter
#   VCL_GPUS     "0 1 2 ..." physical GPU numbers (default: all)      VCL_NSHARD  number of shards (default 64; keep it when resuming)
#   VCL_PER_GPU  workers per GPU next to the servers (default 4)      VCL_PER_GPU_PLAIN  workers per GPU without a supervisor arm (default 6)
#   VCL_SUP_MIB, VCL_LOC_MIB, VCL_WORKER_MIB  memory planned for one supervisor server / localiser / worker (default 14000 / 12000 / 10000 MiB)
#   VCL_CARD_MIB memory that may be used on one GPU (default: 90% of the smallest selected GPU)
#   VCL_RETRY=2  further tries of an unfinished shard     VCL_SERVE_RESTARTS=2  restarts of a dead server     VCL_SUP_WAIT_S=900  how long a worker waits for a server
#   VCL_MAX_HOURS=0  stop starting new shards after this many hours (0 = no limit)     VCL_STAGGER_S=3  pause between worker starts
#   VCL_SUP_PORT0=47861, VCL_LOC_PORT0=47881  server ports are these numbers + GPU number
#   VCL_IMG_DIR  folder of the query images (default: a new folder under TMPDIR; the records keep their sha256)
#   PY_SUP       python of the two servers, if they need another environment than the simulator (see scripts/env.sh)
#   passed on to the servers: VIS_MODE=image|text (must be the mode the adapter was trained with)  VIS_SIDE  VCL_PROPOSE_IMAGE=0|1  VCL_SCORE=auto|reward|logp
#
# output: jobs.csv, launcher.log, <arm>/out_<shard>.jsonl (one line per episode), <arm>/log_<shard>.txt, serve/*.log
# resume: run the same command again.  Finished episodes are skipped, voided ones are run again.  Other settings (tau, adapter, code, weights, prompt
#   or image mode, job table) in the same VCL_RUN are refused.
# exit:   0 all shards done, 1 some shards failed or were not started (or a required variable is not set), 2 bad settings, 5 a server did not start, 6 a server died too often, 7 settings differ from the existing records
# compare two arms afterwards: see the usage text at the top of libero_pro/closed_loop/cl_vpg.py
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../env.sh" || exit 2
set -uo pipefail; export CUDA_DEVICE_ORDER=PCI_BUS_ID; unset CUDA_VISIBLE_DEVICES      # GPU numbers are those of nvidia-smi
: "${INTERJECT_ROOT:?}" "${INTERJECT_DATA:?}" "${INTERJECT_RUNS:?}" "${PI05_CHECKPOINT_PATH:?}" "${PY:?}" "${PY_SUP:=$PY}"
V="$INTERJECT_ROOT/libero_pro/closed_loop"; RUN="${VCL_RUN:?set VCL_RUN}"; J="${VCL_JOBS:?set VCL_JOBS}"; TB="${VCL_TABLE:?set VCL_TABLE}"; ARMS="${VCL_ARMS:-plain sup}"; NS="${VCL_NSHARD:-64}"
[[ "$RUN" =~ ^[A-Za-z0-9_./-]+$ && "$RUN" != *..* ]] || { echo "BAD VCL_RUN"; exit 2; }
[[ "$NS" =~ ^[1-9][0-9]*$ ]] || { echo "BAD VCL_NSHARD"; exit 2; }
cd "$INTERJECT_ROOT" || exit 2
case "$J" in /*) ;; *) J="$INTERJECT_ROOT/$J";; esac; [ -s "$J" ] || { echo "MISSING $J"; exit 2; }
O="$INTERJECT_RUNS/closed_loop/$RUN"; mkdir -p "$O" || exit 2; O="$(cd "$O" && pwd)"; LOG="$O/launcher.log"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
# One launcher per run folder.  Servers and workers inherit the lock, so leftover processes of a killed launcher also block a second start.
exec 9> "$O/.lock"; flock -n 9 || { say "REFUSE: another launcher (or a leftover worker / server of one) is still using $O"; exit 2; }
IMG="${VCL_IMG_DIR:-${TMPDIR:-/tmp}/interject_closed_loop_$(echo "$RUN" | tr '/' '_')_$$}"; mkdir -p "$IMG" || exit 2

# ---------------------------------------------------------------- settings
read -r -a G <<< "${VCL_GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')}"; NG=${#G[@]}; [ "$NG" -ge 1 ] || { say "NO_GPU"; exit 2; }
MINMIB=0
for g in "${G[@]}"; do [[ "$g" =~ ^[0-9]+$ ]] || { say "BAD GPU number $g"; exit 2; }
  m=$(nvidia-smi -i "$g" --query-gpu=memory.total --format=csv,noheader,nounits | tr -d ' '); [[ "$m" =~ ^[0-9]+$ ]] || { say "NO_GPU $g"; exit 2; }
  if [ "$MINMIB" = 0 ] || [ "$m" -lt "$MINMIB" ]; then MINMIB="$m"; fi; done
SUPARM=0; for a in $ARMS; do [[ "$a" =~ ^[A-Za-z0-9_-]+$ ]] || { say "BAD arm $a"; exit 2; }; mkdir -p "$O/$a"; case "$a" in plain*) ;; *) SUPARM=1;; esac; done
SMIB="${VCL_SUP_MIB:-14000}"; LMIB="${VCL_LOC_MIB:-12000}"; WMIB="${VCL_WORKER_MIB:-10000}"; CMIB="${VCL_CARD_MIB:-$((MINMIB * 9 / 10))}"
PG="${VCL_PER_GPU:-4}"; [ "$SUPARM" = 1 ] || PG="${VCL_PER_GPU_PLAIN:-6}"; [[ "$PG" =~ ^[1-9][0-9]*$ ]] || { say "BAD number of workers per GPU: $PG"; exit 2; }
NEED=$(( PG * WMIB + SUPARM * (SMIB + LMIB) ))
[ "$NEED" -le "$CMIB" ] || { say "OVER_BUDGET per GPU: $PG workers x $WMIB + servers $((SUPARM * (SMIB + LMIB))) = $NEED > $CMIB MiB; lower VCL_PER_GPU / VCL_PER_GPU_PLAIN"; exit 2; }
AD="${VCL_ADAPTER:-base}"; case "$AD" in base|/*) ;; *) AD="$INTERJECT_ROOT/$AD";; esac
if [ "$SUPARM" = 1 ]; then : "${VCL_TAU:?set VCL_TAU}" "${SUP_MODEL:?set SUP_MODEL}"; [ "$AD" = base ] || [ -s "$AD/lora.pt" ] || { say "MISSING adapter $AD/lora.pt"; exit 2; }; fi
if [ -f "$O/jobs.csv" ]; then cmp -s "$J" "$O/jobs.csv" || { say "REFUSE: $O/jobs.csv differs from VCL_JOBS; use a new VCL_RUN"; exit 2; }; else cp "$J" "$O/jobs.csv.$$" && mv "$O/jobs.csv.$$" "$O/jobs.csv" || exit 2; fi
if [ -f "$O/nshard" ]; then [ "$(cat "$O/nshard")" = "$NS" ] || { say "REFUSE: this run was started with VCL_NSHARD=$(cat "$O/nshard")"; exit 2; }; else echo "$NS" > "$O/nshard"; fi
[ -s "$INTERJECT_DATA/jobs_full.csv" ] || { say "MISSING $INTERJECT_DATA/jobs_full.csv (written by 01_evaluate_policy.sh)"; exit 2; }
[ -s "$INTERJECT_DATA/pairs_v1/stats.json" ] || { say "MISSING $INTERJECT_DATA/pairs_v1/stats.json (the reference build, see docs/reproduce.md, step 3)"; exit 2; }
"$PY" - "$O/jobs.csv" "$INTERJECT_DATA" "$TB" <<'PYEOF' 2>&1 | tee -a "$LOG" || { say "REFUSE: the job table is not of kind VCL_TABLE=$TB"; exit 2; }
import csv, json, sys
R = list(csv.DictReader(open(sys.argv[1]))); D, kind = sys.argv[2:4]; off = {r["id"] for r in csv.DictReader(open(D + "/jobs_full.csv"))}; hold = set(json.load(open(D + "/pairs_v1/stats.json"))["holdout_tasks"])
no = sum(r["id"] in off or int(r["env_seed"]) < 50 for r in R); nh = sum("%s:%d" % (r["suite"].split("_")[1], int(r["task"])) in hold for r in R); print("TABLE", kind, "rows", len(R), "official", no, "held-out tasks", nh)
sys.exit(0 if R and len({r["id"] for r in R}) == len(R) and {"train": no == 0 and nh == 0, "pilot": no == 0 and nh == len(R), "official": no == len(R)}.get(kind) else 1)
PYEOF
W="$PI05_CHECKPOINT_PATH/model.safetensors"
for f in "$W" "$W.sha256" "$RPENT_ROOT" "$LIBERO_CONFIG_PATH/config.yaml"; do [ -e "$f" ] || { say "MISSING $f (see docs/install.md)"; exit 2; }; done
say "BEGIN run=$RUN gpus=[${G[*]}] table=$TB arms=[$ARMS] nshard=$NS per_gpu=$PG tau=${VCL_TAU:-} vis=${VIS_MODE:-image} propose_image=${VCL_PROPOSE_IMAGE:-0} adapter=$AD images=$IMG"
sha256sum "$O/jobs.csv" "$V"/*.py >> "$LOG"

# ---------------------------------------------------------------- servers (started before any worker; each keeps its reserved memory)
declare -A SPID RST SP SQ; SD="$O/serve"; mkdir -p "$SD"
sup_port() { echo $(( ${VCL_SUP_PORT0:-47861} + $1 )); }
loc_port() { echo $(( ${VCL_LOC_PORT0:-47881} + $1 )); }
start_server() {  # $1 = sup|loc, $2 = GPU
  local k="$1" g="$2"
  ( export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES="$g"
    if [ "$k" = sup ]; then A=(--model "$SUP_MODEL" --port "$(sup_port "$g")"); [ "$AD" = base ] || A+=(--adapter "$AD"); export UNI_TAU="$VCL_TAU" VCL_RESERVE_MIB=$((SMIB - 1000)); exec "$PY_SUP" -u "$V/vcl_serve.py" "${A[@]}"
    else export VPG_MODEL="$SUP_MODEL" VPG_RESERVE_MIB=$((LMIB - 1000)); exec "$PY_SUP" -u "$V/loc_entry.py" "$(loc_port "$g")"; fi ) >> "$SD/${k}_$g.log" 2>&1 < /dev/null &
  SPID[$k$g]=$!; }
stop_all() { local p; for p in "${SP[@]:-}" "${SPID[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done; for p in "${SP[@]:-}" "${SPID[@]:-}"; do [ -n "$p" ] && wait "$p" 2>/dev/null; done; return 0; }
trap 'say "STOPPED by a signal; run the same command again to resume"; stop_all; exit 143' TERM INT
if [ "$SUPARM" = 1 ]; then
  for g in "${G[@]}"; do : > "$SD/sup_$g.log"; : > "$SD/loc_$g.log"; start_server sup "$g"; start_server loc "$g"; done
  for g in "${G[@]}"; do for k in sup loc; do pat="SERVING"; [ "$k" = loc ] && pat="vpg server ready"; ok=0
    for _ in $(seq 1 180); do grep -q "$pat" "$SD/${k}_$g.log" && { ok=1; break; }; kill -0 "${SPID[$k$g]}" 2>/dev/null || break; sleep 4; done
    [ "$ok" = 1 ] || { say "SERVE_FAILED $k GPU $g: $(tail -n 3 "$SD/${k}_$g.log" | tr '\n' ' ' | cut -c1-500)"; stop_all; exit 5; }; done; done
  say "SERVERS_READY"
fi

# ---------------------------------------------------------------- queue and scheduling
Q=(); for k in $(seq 0 $((NS - 1))); do for a in $ARMS; do Q+=("$a $k"); done; done; declare -A ST TR; for i in "${!Q[@]}"; do ST[$i]=pending; done
SLOT=(); for w in $(seq 1 "$PG"); do for g in "${G[@]}"; do SLOT+=("$g"); done; done
T0=$(date +%s); MAXS=$(awk -v h="${VCL_MAX_HOURS:-0}" 'BEGIN{print int(h*3600)}'); RC=0; failed=0; closing=0
while :; do busy=0; pend=0
  for s in "${!SLOT[@]}"; do g="${SLOT[$s]}"
    if [ -n "${SP[$s]:-}" ]; then i="${SQ[$s]}"; read -r a k <<< "${Q[$i]}"
      if kill -0 "${SP[$s]}" 2>/dev/null; then busy=$((busy + 1)); continue; fi
      wait "${SP[$s]}"; rc=$?; SP[$s]=""; LAST=$(tail -n 1 "$O/$a/log_$k.txt")
      if [ "$rc" = 0 ] && [[ "$LAST" = "WORKER_END voided=0" || "$LAST" = WORKER_END ]]; then ST[$i]=done; say "DONE $a $k"
      elif grep -q "RESUME_IDENTITY_MISMATCH" <<< "$LAST"; then say "STOP $a $k: ${LAST:0:600}"; RC=7; closing=1; ST[$i]=failed; failed=$((failed + 1))
      else TR[$i]=$(( ${TR[$i]:-0} + 1 )); say "WORKER_NOT_COMPLETE rc=$rc $a $k try ${TR[$i]}: ${LAST:0:400}"
        if [ "${TR[$i]}" -le "${VCL_RETRY:-2}" ]; then ST[$i]=pending; else ST[$i]=failed; failed=$((failed + 1)); say "GIVE_UP $a $k"; fi; fi
    fi
    [ "$MAXS" -gt 0 ] && [ $(( $(date +%s) - T0 )) -ge "$MAXS" ] && closing=1
    [ "$closing" = 0 ] || continue
    for i in "${!Q[@]}"; do [ "${ST[$i]}" = pending ] || continue; read -r a k <<< "${Q[$i]}"
      A=(--jobs "$O/jobs.csv" --out "$O/$a/out_$k.jsonl" --gpu "$g" --shard "$k/$NS" --tag vpg_cl --img-dir "$IMG/$a")
      case "$a" in plain*) A+=(--policy none);; *) A+=(--policy supervisor --sup-port "$(sup_port "$g")" --cand-port "$(sup_port "$g")" --vpg-port "$(loc_port "$g")" --max-queries 3 --max-interventions 1 --sup-wait-s "${VCL_SUP_WAIT_S:-900}" --sup-retry-wait 10)
        [ -n "${VCL_TEST_BONUS:-}" ] && A+=(--allow-test-bonus);; esac
      "$PY" -u "$V/cl_vpg.py" run "${A[@]}" >> "$O/$a/log_$k.txt" 2>&1 < /dev/null &
      SP[$s]=$!; SQ[$s]=$i; ST[$i]=running; busy=$((busy + 1)); say "STARTED $a $k GPU $g pid ${SP[$s]}"; sleep "${VCL_STAGGER_S:-3}"; break
    done
  done
  for x in "${!SPID[@]}"; do kill -0 "${SPID[$x]}" 2>/dev/null && continue
    [ "$RC" = 6 ] && continue
    say "SERVER_DEAD $x: $(tail -n 2 "$SD/${x:0:3}_${x:3}.log" | tr '\n' ' ' | cut -c1-300)"; RST[$x]=$(( ${RST[$x]:-0} + 1 ))
    if [ "${RST[$x]}" -le "${VCL_SERVE_RESTARTS:-2}" ]; then say "SERVER_RESTART $x (${RST[$x]})"; start_server "${x:0:3}" "${x:3}"; else say "SERVER_GIVEN_UP $x: no new work, workers will stop by themselves"; RC=6; closing=1; fi; done
  for i in "${!Q[@]}"; do [ "${ST[$i]}" = pending ] && pend=$((pend + 1)); done
  [ "$busy" = 0 ] && { [ "$pend" = 0 ] || [ "$closing" = 1 ]; } && break
  sleep 5
done
TW=$(( $(date +%s) - T0 )); stop_all
"$PY" - "$O" $ARMS <<'PYEOF' 2>&1 | tee -a "$LOG"
import glob, json, sys
O = sys.argv[1]
def read(a):
    for f in glob.glob("%s/%s/out_*.jsonl" % (O, a)):
        for l in open(f):
            try: yield json.loads(l)
            except ValueError: pass                                   # line cut off by a killed worker
for a in sys.argv[2:]:
    R = list(read(a)); ok = [r for r in R if not r["program_error"]]; w = [r["wall_s"] for r in ok]
    print("SUMMARY", a, "valid", len(ok), "voided", len(R) - len(ok), "mean_episode_s", round(sum(w) / max(1, len(w)), 1), "queries", sum(r["n_queries"] for r in ok), "interventions", sum(r["n_interventions"] for r in ok),
          "retries", sum(r["sup_retries"] for r in ok), "max_gpu_mem_gib", max([r["gpu_mem_gib"] or 0 for r in ok] or [0]))
PYEOF
[ "$RC" = 0 ] && [ $((failed + pend)) != 0 ] && RC=1
say "END rc=$RC failed=$failed pending=$pend elapsed_s=$TW"; exit "$RC"
