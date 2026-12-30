#!/bin/bash
# Step 6: control arms with fixed rules instead of the supervisor (controls/README.md), with the guarded renderer, on the seeds of the finished plain units.
# Usage: RULE_ARMS=stall_retry,fixed_retry bash robotwin/controls/run_rules.sh          Run the same command again to resume.
#   RULE_ARMS    comma list: stall_retry | stall_retry:detector | fixed_retry | random_action:<p>:<seed>.  Run random_action on its own: it needs the Qwen servers, the others do not.
#   GX_OUT       output folder below $RT_RUNS (default rules)
#   GX_PLAIN     folder of the plain rows, read only (default $RT_RUNS/plain, or plain_train for CL_SET=train)
#   CL_SET, CL_N, CL_TASKS, CL_CONFIGS, CL_CHUNK, CL_KEEP_IMGS as for the other closed-loop scripts; CL_SET and CL_N must be those of the plain run
#   C_NGPU, VC_SIMS (default: 1 GPU: 2; otherwise 3, and 2 on the GPUs named in VC_CAND_CARDS and VC_LOC_CARDS, also when no Qwen server is started. More than 3 per GPU, or 2 next to a Qwen server, ran out of GPU memory in the lab), VC_CAND_CARDS, VC_LOC_CARDS, VC_MAX_HOURS ... as in collect/run_collect.sh
# Output: $RT_RUNS/<GX_OUT>/results/<config>/<rule tag>/<task>.jsonl, ident_<rule tag>.json;  summary: python3 robotwin/controls/r_summary.py table $RT_RUNS/rules
set -uo pipefail
RTB="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; . "$RTB/env.sh"; . "$RTB/collect/run_common.sh"
export RULE_ARMS="${RULE_ARMS:?set RULE_ARMS}" CL_SET="${CL_SET:-official}" GX_OUT="${GX_OUT:-rules}"; [ "$CL_SET" = official ] && d=plain || d=plain_train
export GX_PLAIN="${GX_PLAIN:-$RT_RUNS/$d}" CL_TAG="$GX_OUT"; [ -s "$GX_PLAIN/ident_none.json" ] || { say "MISSING plain rows in $GX_PLAIN (run closed_loop/run_plain.sh first)"; exit 2; }
GX_PLAIN="$(cd "$GX_PLAIN" && pwd)"
Q=""; case ",$RULE_ARMS" in *,random_action*) Q=qwen;; esac
rt_check $Q || exit 2; rt_cards 2 3 || exit 2; rt_work || exit 2
rt_loop "$PY_NODE" -u "$RTB/render_guard/gx_node.py" rule; rc=$?; say "END rc=$rc"; exit "$rc"
