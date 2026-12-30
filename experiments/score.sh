# Shared by the run.sh files of the experiments; source it after scripts/env.sh.
# score <states file> <scores file> <adapter> <command...>    scores every state with the adapter: <command...> score lpv <model> <adapter> <scores file> <states file>
# Rows that are already there are kept, so an interrupted call can be repeated.  Afterwards every state must have exactly one row with the same actions.
repair() { [ -f "$1" ] || return 0; "$PY_SUP" - "$1" <<'PYEOF'
import json, sys      # an interrupted run may leave a half-written last line: cut it off
b = open(sys.argv[1], "rb").read(); L = b.split(b"\n"); good = L[:-1]
while good:
    try: json.loads(good[-1]); break
    except ValueError: good.pop()
n = sum(len(x) + 1 for x in good)
for x in good: json.loads(x)      # damage in the middle is an error, not something to repair
if n != len(b): open(sys.argv[1], "r+b").truncate(n); print("REPAIRED", sys.argv[1], "rows kept", len(good), "bytes cut", len(b) - n)
PYEOF
}
score() {
  local S="$1" R="$2" A="$3"; shift 3; repair "$R" || { say "SCORE_FILE_DAMAGED $R"; return 1; }
  "$PY_SUP" -u "$@" score lpv "$SUP_MODEL" "$A" "$R" "$S" >> "$(dirname "$R")/score.log" 2>&1 || { say "SCORE_FAIL, see $(dirname "$R")/score.log"; tail -5 "$(dirname "$R")/score.log"; return 1; }
  "$PY_SUP" - "$S" "$R" <<'PYEOF' || { say "SCORE_INCOMPLETE $R"; return 1; }
import json, os, sys
S = [json.loads(l) for l in open(sys.argv[1])]; R = [json.loads(l) for l in open(sys.argv[2])]; b = os.path.basename(sys.argv[1]); print("rows", len(R), "of", len(S)); i = lambda r: int(r["key"].split("|")[-1])
sys.exit(not (sorted(r["key"] for r in R) == sorted("%s|%d" % (b, k) for k in range(len(S))) and all(r["actions"] == S[i(r)]["actions"] and (r["meta"]["id"], r["meta"]["ck"]) == (S[i(r)]["meta"]["id"], S[i(r)]["meta"]["ck"]) and len(r["la"]) == len(r["lb"]) == len(r["actions"]) for r in R)))
PYEOF
  say "scored $(basename "$S")"
}
# one_gpu: environment of a training or scoring process
one_gpu() { unset RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT; export VIS_MODE=image CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" PYTHONDONTWRITEBYTECODE=1; }
# hold <run folder>: only one process may work on a run
hold() { exec 9> "$1/.lock"; flock -n 9 || { say "another process works on $1"; exit 4; }; }
