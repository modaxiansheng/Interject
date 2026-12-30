#!/bin/bash
# Step 4: plain policy in the closed loop, with the guarded renderer. The supervisor and rule arms are paired with these rows, so this step comes first.
# Usage: bash robotwin/closed_loop/run_plain.sh          Run the same command again to resume.
#   CL_SET=official  50 tasks x clean,rand, seeds from 100000, CL_N=100 episodes per task and config (default)
#          train     training tasks, seeds 50000-50015, CL_N=8 (at most 16)
#   PLAIN_OUT        output folder below $RT_RUNS (default plain; plain_train for CL_SET=train)     CL_TASKS, CL_CONFIGS  subsets, comma separated     CL_CHUNK=25  episodes per simulator process
#   C_NGPU, VC_SIMS (default 3 per GPU), VC_MAX_HOURS and the other VC_* variables as in collect/run_collect.sh
#   G_SRC, G_SEED=1  continue the units of an older plain run made without the guard (see render_guard/g_node.py; then give G_UNITS, e.g. @robotwin/render_guard/units11.txt)
# Output: $RT_RUNS/<PLAIN_OUT>/results/<config>/none/<task>.jsonl, cache/ (expert check), ident_none.json, done/, claim/, nodes/
# Exit code: as collect/run_collect.sh; 1 = refused, the reason is the last line
set -uo pipefail
RTB="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; . "$RTB/env.sh"; . "$RTB/collect/run_common.sh"
export CL_SET="${CL_SET:-official}" CL_ARMS=none G_SEED="${G_SEED:-cache}"; [ "$CL_SET" = official ] && d=plain || d=plain_train
export CL_TAG="${PLAIN_OUT:-$d}"; export CL_ROOT="$RT_RUNS/$CL_TAG"; mkdir -p "$RT_RUNS"
rt_check || exit 2; rt_cards 3 3 || exit 2; rt_work || exit 2
if [ -z "${G_UNITS:-}" ]; then G_UNITS="$("$PY_NODE" - "$RTB/collect" <<'P'
import os, sys
sys.path.insert(0, sys.argv[1]); import rt_common as R
E = os.environ; hold = set(R.holdout_tasks()); T = [t for t in (E.get("CL_TASKS") or "").split(",") if t] or [t for t in R.TASKS if E["CL_SET"] == "official" or t not in hold]
print(",".join("%s.%s" % (c, t) for c in (E.get("CL_CONFIGS") or "clean,rand").split(",") for t in T))
P
)" || exit 2; fi; export G_UNITS
rt_loop "$PY_NODE" -u "$RTB/render_guard/g_node.py"; rc=$?; say "END rc=$rc units done $(ls "$CL_ROOT/done" 2>/dev/null | wc -l)"; exit "$rc"
