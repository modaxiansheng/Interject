#!/bin/bash
# Step 5: supervisor arm in the closed loop, with the guarded renderer. A unit (task, config) runs exactly the seeds of its finished plain unit.
# Usage: UNI_TAU=<tau> CL_ADAPTER=<folder with lora_config.json> bash robotwin/closed_loop/run_supervisor.sh          Run the same command again to resume.
#   UNI_TAU      threshold (required); inf = never interrupt, -inf = always take the best action
#   CL_ADAPTER   LoRA folder of the supervisor; "base" = no adapter (untrained control: scores are log-probabilities of the base model, calibrate their tau separately)
#   CL_SUP_TAG   name of the variant (default sup)                 GX_OUT    output folder below $RT_RUNS (default sup); several variants may share it
#   GX_PLAIN     folder of the plain rows (default $RT_RUNS/plain, or plain_train for CL_SET=train)
#   CL_SET, CL_N, CL_TASKS, CL_CONFIGS, CL_CHUNK as for run_plain.sh; CL_SET and CL_N must be those of the plain run     VIS_MODE=image|text  must be the mode of the training     CL_KEEP_IMGS=1  keep the query images
#   C_NGPU, VC_SIMS (default: 1 GPU: 2; otherwise 2 on a GPU with Qwen servers, 3 on the others), VC_CAND_CARDS, VC_LOC_CARDS, VC_MAX_HOURS ... as in collect/run_collect.sh
# Output: $RT_RUNS/<GX_OUT>/results/<config>/<CL_SUP_TAG>/<task>.jsonl next to links to the plain rows, ident_<CL_SUP_TAG>.json, nodes/*/gate_log.jsonl
# Use the pooled threshold and the fold-0 adapter from training/run.sh. An infinite threshold means no intervention.
set -uo pipefail
RTB="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; . "$RTB/env.sh"; . "$RTB/collect/run_common.sh"
: "${UNI_TAU:?set UNI_TAU}" "${CL_ADAPTER:?set CL_ADAPTER (a LoRA folder, or base)}"
if [ "$CL_ADAPTER" = base ]; then unset CL_ADAPTER; else [ -s "$CL_ADAPTER/lora_config.json" ] || { say "MISSING $CL_ADAPTER/lora_config.json"; exit 2; }; CL_ADAPTER="$(cd "$CL_ADAPTER" && pwd)"; export CL_ADAPTER; fi
export UNI_TAU CL_SET="${CL_SET:-official}" CL_ARMS=sup GX_OUT="${GX_OUT:-sup}"; [ "$CL_SET" = official ] && d=plain || d=plain_train
export GX_PLAIN="${GX_PLAIN:-$RT_RUNS/$d}" CL_TAG="$GX_OUT"; [ -s "$GX_PLAIN/ident_none.json" ] || { say "MISSING plain rows in $GX_PLAIN (run closed_loop/run_plain.sh first)"; exit 2; }
GX_PLAIN="$(cd "$GX_PLAIN" && pwd)"
rt_check qwen || exit 2; rt_cards 2 3 || exit 2; rt_work || exit 2
rt_loop "$PY_NODE" -u "$RTB/render_guard/gx_node.py" cl; rc=$?; say "END rc=$rc"; exit "$rc"
