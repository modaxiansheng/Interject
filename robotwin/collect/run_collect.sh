#!/bin/bash
# Step 1: collect branch data on one machine with one or more GPUs (guarded renderer). Every GPU runs one policy server and several simulators; one or two GPUs also run the Qwen servers.
# Usage: bash robotwin/collect/run_collect.sh            Run the same command again to resume: finished units are skipped, rows with an error are made again, good rows are kept.
#   GX_OUT       name of the output folder below $RT_DATA (default gen_vpg)
#   VC_JOBS      job table (default collect/jobs.csv: 40 training tasks x clean,rand, 160 units of 16 seeds)     VC_UNITS  units to run, e.g. 0,1,2 (default: all)
#   C_NGPU       number of GPUs, the first ones of nvidia-smi (default: all)
#   VC_SIMS      simulators per GPU, one value per GPU (default: 1 GPU: 2; 8 GPUs: 3,3,4,4,4,4,4,4; other numbers follow the same pattern and were never tried)
#   VC_CAND_CARDS, VC_LOC_CARDS   GPUs of the proposer servers / localisation servers (default 0; with 8 GPUs 0,1)
#   VC_MAX_HOURS stop starting new units after this many hours     RT_PASSES=25  restarts after a dead server
#   VC_HANG_S, VC_TRIES, VC_UNIT_ERRS, VC_CARD_ERRS, VC_MAX_ERR_ROWS, VC_TTL_S, VC_STAGGER_S, VC_POLL_S, VC_GEN_EXTRA: see node.py
#   GX_OLD, GX_SEED, GX_FORCE, GX_REVERSE: continue an older collection that was made without the guard, see render_guard/gx_node.py
# Output: $RT_DATA/<GX_OUT>/out_<unit>.jsonl (one line per trunk), img/, jobs.csv, claim/, done/, nodes/
# Exit code: 0 nothing left to do, 2 missing files, 5 a server died, 6 stopped by a signal, 7 a unit failed too often, 8 too many errors on one GPU
set -uo pipefail
RTB="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; . "$RTB/env.sh"; . "$RTB/collect/run_common.sh"
export GX_OUT="${GX_OUT:-gen_vpg}"; mkdir -p "$RT_DATA"
rt_check qwen || exit 2; rt_cards 3 4 || exit 2; rt_work || exit 2
rt_loop "$PY_NODE" -u "$RTB/render_guard/gx_node.py" gen; rc=$?; say "END rc=$rc units done $(ls "$RT_DATA/$GX_OUT/done" 2>/dev/null | wc -l)"; exit "$rc"
