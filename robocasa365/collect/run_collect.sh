#!/bin/bash
# Collect the branch data: policy trunks, at most 3 checkpoints per trunk, and from the same simulator state the branches continue / retry / rephrase / subgoal / camera pregrasp. All GPUs of this machine.
# Usage: bash robocasa365/collect/run_collect.sh          Running the same command again resumes; finished trunks are skipped.
# Environment: VR_NAME (gen_vpg)  VR_JOBS (robocasa365/jobs.csv, absolute path)  VR_NSHARD (324)  VR_XR_PER_GPU (2 policy servers)  VR_WORKERS_PER_GPU (8 simulators)  VR_MAX_HOURS (0 = no limit)
#              RFX_RETRY (2: reruns of a shard after a render fault)  and the SUP_* switches of gen_branches_rc.py. See robocasa365/env.sh for paths.
# Output: $INTERJECT_DATA/robocasa365/$VR_NAME/ with out_*.jsonl (one line per trunk), img/*.tar, logs/, node_<name>.log.  Stop cleanly: touch <output>/STOP
# Exit: as vqueue.py (0 all done, 4 a server died, 5 servers did not start); 9 = a shard had RFX_RETRY+1 render faults that could not be repaired. Ends with check_fix.py on the output.
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh" || exit 1
export VR_NAME="${VR_NAME:-gen_vpg}" VR_JOBS="${VR_JOBS:-$RCD/jobs.csv}" VR_NSHARD="${VR_NSHARD:-324}" VR_WORKERS_PER_GPU="${VR_WORKERS_PER_GPU:-8}"
O="$INTERJECT_DATA/robocasa365/$VR_NAME"; mkdir -p "$O"; exec > >(tee -a "$O/node_$RC_JOB_NAME.log") 2>&1
T0=$(date +%s); unset RFX_TEST_FAULT RFX_BENCH; rc_sim_env || exit 1
say "COLLECT_BEGIN $VR_NAME gpus=$C_NGPU attn=$SUP_RC_XR_ATTN weights=$SUP_RC_XR_WEIGHTS_SHA"
"$PY_XR" -u "$RCD/collect/warm_xr_code.py" "$SUP_RC_XR_MODEL" || { say WARM_FAIL; exit 1; }   # one writer first; the servers then find the file complete
"$PY_ROBOCASA" -u "$RCD/collect/vqueue_fix.py" < /dev/null & Q=$!
trap 'kill -TERM $Q 2>/dev/null; wait $Q; exit 143' TERM INT
wait $Q; R=$?
"$PY_ROBOCASA" -u "$RCD/collect/check_fix.py" "$O" | cut -c1-600
say "COLLECT_END rc=$R elapsed=$(( $(date +%s) - T0 )) s"; exit $R
