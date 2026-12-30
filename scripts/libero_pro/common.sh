# Helpers for 01_evaluate_policy.sh and 02_collect_branches.sh: file checks, GPU slots, and a small scheduler that runs shards on one machine.
# Source scripts/env.sh first. Only processes started here are ever stopped.

declare -A SERVER_PID SERVER_LOG SHARD_PID   # name -> pid, name -> log file, slot -> pid
SLOT_GPU=()                                  # one entry (physical GPU number) for every process that may run at the same time

stop_started() {   # stop the shards and servers that this script started
  local p
  for p in "${SHARD_PID[@]}" "${SERVER_PID[@]}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done
  wait 2>/dev/null; SHARD_PID=(); SERVER_PID=()
}

check_policy_files() {
  local w="$PI05_CHECKPOINT_PATH/model.safetensors"
  [ -s "$w" ] || { say "MISSING policy weights $w (set PI05_CHECKPOINT_PATH)"; return 1; }
  [ -s "$w.sha256" ] || { say "MISSING $w.sha256 (put the published sha256 there, or: sha256sum '$w' > '$w.sha256')"; return 1; }
  [ -d "$RPENT_ROOT" ] || { say "MISSING RPent checkout $RPENT_ROOT (set RPENT_ROOT)"; return 1; }
  [ -s "$LIBERO_CONFIG_PATH/config.yaml" ] || { say "MISSING $LIBERO_CONFIG_PATH/config.yaml (set LIBERO_CONFIG_PATH)"; return 1; }
}

gpu_list() { nvidia-smi --query-gpu=index --format=csv,noheader,nounits | tr '\n' ' '; }

gpu_room() {   # gpu_room GPU RESERVED_MIB PER_PROCESS_MIB MAX: how many processes fit into 90 % of the free memory after RESERVED_MIB
  local free n; free=$(nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits) || return 1
  n=$(( (free * 9 / 10 - $2) / $3 )); [ "$n" -lt 0 ] && n=0; [ "$n" -gt "$4" ] && n="$4"; echo "$n"
}

add_slots() { local i; for ((i = 0; i < $2; i++)); do SLOT_GPU+=("$1"); done; }   # add_slots GPU COUNT

use_table() {   # use_table CSV OUTDIR: keep a copy as OUTDIR/jobs.csv; a run can only be resumed with the same table
  [ -s "$1" ] || { say "MISSING job table $1"; return 1; }
  if [ -f "$2/jobs.csv" ]; then cmp -s "$1" "$2/jobs.csv" || { say "REFUSE: $2/jobs.csv differs from $1; use another output folder"; return 1; }
  else cp "$1" "$2/jobs.csv.tmp" && mv "$2/jobs.csv.tmp" "$2/jobs.csv"; fi
}

lock_out() {   # lock_out OUTDIR: two runs must not write to the same folder
  exec 9> "$1/.lock"; flock -n 9 || { say "REFUSE: another run is using $1"; return 1; }
}

start_server() {   # start_server NAME LOG COMMAND...
  local name="$1" log="$2"; shift 2; : > "$log"
  "$@" >> "$log" 2>&1 < /dev/null 9>&- &
  SERVER_PID[$name]=$!; SERVER_LOG[$name]="$log"; say "SERVER_STARTED $name pid $! log $log"
}

wait_server() {   # wait_server NAME TEXT SECONDS: wait until TEXT is in the log
  local t0=$SECONDS
  until grep -qF "$2" "${SERVER_LOG[$1]}"; do
    kill -0 "${SERVER_PID[$1]}" 2>/dev/null || { say "SERVER_FAILED $1:"; tail -n 5 "${SERVER_LOG[$1]}"; return 1; }
    [ $(( SECONDS - t0 )) -lt "$3" ] || { say "SERVER_NOT_READY $1 after $3 s"; return 1; }
    sleep 3
  done
  say "SERVER_READY $1"
}

servers_alive() {
  local n
  for n in "${!SERVER_PID[@]}"; do kill -0 "${SERVER_PID[$n]}" 2>/dev/null || { say "SERVER_DEAD $n:"; tail -n 5 "${SERVER_LOG[$n]}"; return 1; }; done
}

# run_shards OUTDIR NSHARD COMMAND SHARD...
# COMMAND is a function called as  COMMAND SHARD GPU  that becomes the worker (it should end in exec). Output goes to OUTDIR/log_<shard>.txt.
# A shard is complete when the last lines of its log contain WORKER_END. Returns 0 (all complete), 1 (some not complete), 6 (a server died).
run_shards() {
  local out="$1" ns="$2" cmd="$3"; shift 3
  local queue=("$@") qi=0 failed=0 busy s k; local -A shard_of=()
  while :; do
    servers_alive || { say "stopping the shards; run the same command again to resume"; return 6; }
    busy=0
    for s in "${!SLOT_GPU[@]}"; do
      if [ -n "${SHARD_PID[$s]:-}" ]; then
        if kill -0 "${SHARD_PID[$s]}" 2>/dev/null; then busy=$((busy + 1)); continue; fi
        k="${shard_of[$s]}"; SHARD_PID[$s]=""
        if tail -n 3 "$out/log_$k.txt" | grep -q WORKER_END; then say "SHARD_DONE $k rows $(cat "$out/out_$k.jsonl" 2>/dev/null | wc -l)"
        else failed=$((failed + 1)); say "SHARD_NOT_COMPLETE $k: $(tail -n 2 "$out/log_$k.txt" | tr '\n' ' ' | cut -c1-400)"; fi
      fi
      [ "$qi" -lt "${#queue[@]}" ] || continue
      k="${queue[$qi]}"; qi=$((qi + 1))
      if ! [[ "$k" =~ ^[0-9]+$ ]] || [ "$k" -ge "$ns" ]; then say "BAD shard $k (0..$((ns - 1)))"; failed=$((failed + 1)); continue; fi
      # a run that was stopped while writing can leave half a line; end it so that the next record starts on its own line
      if [ -s "$out/out_$k.jsonl" ] && [ -n "$(tail -c 1 "$out/out_$k.jsonl")" ]; then echo >> "$out/out_$k.jsonl"; fi
      echo "=== start $(date '+%F %T') shard $k/$ns gpu ${SLOT_GPU[$s]}" >> "$out/log_$k.txt"
      ( "$cmd" "$k" "${SLOT_GPU[$s]}" ) >> "$out/log_$k.txt" 2>&1 < /dev/null 9>&- &
      SHARD_PID[$s]=$!; shard_of[$s]="$k"; busy=$((busy + 1)); say "SHARD_STARTED $k/$ns gpu ${SLOT_GPU[$s]} pid $!"; sleep "${STAGGER_S:-5}"
    done
    [ "$busy" = 0 ] && [ "$qi" -ge "${#queue[@]}" ] && break
    sleep "${POLL_S:-10}"
  done
  [ "$failed" = 0 ] || { say "$failed shard(s) not complete; run the same command again to resume"; return 1; }
}
