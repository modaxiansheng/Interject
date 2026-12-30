#!/bin/bash
# Optional check of the guarded renderer on GPU 0: finished episodes of a plain run WITHOUT the guard are run again with it; steps, action digest, success ... must be identical.
# Needs G_SRC (default $RT_RUNS/plain_unguarded): 100 episodes per unit made with closed_loop/cl_node.py and SAPIEN's own shader, for the units of units_chk.txt and the eight units of the four pad tasks.
# Output: the comparison on the screen, and $RT_RUNS/guard_check/CHECK_PASS.<code hash> if everything is identical (a note for yourself; no other script asks for it).
set -uo pipefail
RTB="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; . "$RTB/env.sh"; . "$RTB/collect/run_common.sh"
export G_SRC="${G_SRC:-$RT_RUNS/plain_unguarded}" C_NGPU=1; [ -s "$G_SRC/ident_none.json" ] || { say "MISSING $G_SRC/ident_none.json"; exit 2; }
mkdir -p "$RT_RUNS/guard_check"; rt_check || exit 2; rt_work || exit 2
( cd "$RTB/render_guard" && sha256sum rt_guard.py g_worker.py g_node.py g_check.py ) > "$RT_RUNS/guard_check/SHA256_guard.txt"
"$PY_NODE" -u "$RTB/render_guard/g_check.py"
