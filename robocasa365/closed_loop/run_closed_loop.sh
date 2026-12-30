#!/bin/bash
# Closed loop with the corrected renderer: several arms, one after the other, on all GPUs of this machine.
# Usage: RCV_RUN=<name> RCV_JOBS=<absolute csv> RCV_TABLE=train|pilot|official RCV_NSHARD=<n> RFX_PLAN="<item> <item> ..." bash robocasa365/closed_loop/run_closed_loop.sh
#   items: plain                                         policy alone
#          sup:<tau>:<adapter folder>[:image|text]       trained supervisor; arm name sup, or sup_<mode> if the mode is given (use it when a plan holds two adapters)
#          untrained:<tau>                               base model without adapter; needs its own tau, see README.md, Arms
#          stall_retry | stall_retry_any | fixed_retry   rules without a language model
#          random_action:<p>:<seed>                      random action of the same menu
# The 2500 evaluation episodes: RCV_JOBS=<repository>/robocasa365/closed_loop/jobs_official2500.csv RCV_TABLE=official RCV_ALLOW_OFFICIAL=1 RCV_NSHARD=500
# More switches: VIS_MODE (image)  RCV_WORKERS (6 simulators per GPU)  RCV_XR (2 policy servers per GPU)  RCV_AUDIT  RCV_HANG_S  RCV_MAX_HOURS  RFX_RETRY; see queue_rule.py.
# Output: $INTERJECT_RUNS/robocasa365/$RCV_RUN/<arm>/out_*.jsonl.  Running the same command again resumes; finished episodes are skipped.
# The plan stops at the first arm that does not end with 0 (codes in queue_rule.py; 6 with a RENDER_FAULT_PERSISTENT line = render fault that could not be repaired). Ends with check_fix.py on the run.
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh" || exit 1
: "${RCV_RUN:?}" "${RCV_JOBS:?}" "${RCV_TABLE:?}" "${RCV_NSHARD:?}" "${RFX_PLAN:?}"; export RCV_RUN RCV_JOBS RCV_TABLE RCV_NSHARD
O="$INTERJECT_RUNS/robocasa365/$RCV_RUN"; mkdir -p "$O"; exec > >(tee -a "$O/node_$RC_JOB_NAME.log") 2>&1; T0=$(date +%s)
VM="${VIS_MODE:-image}"; unset RCV_TEST_BONUS RCV_RULE RCV_RULE_P RCV_RULE_SEED RFX_TEST_FAULT RFX_BENCH; rc_sim_env || exit 1
say "CLOSED_LOOP_BEGIN $RCV_RUN gpus=$C_NGPU attn=$SUP_RC_XR_ATTN weights=$SUP_RC_XR_WEIGHTS_SHA"
Q=; trap '[ -n "$Q" ] && { kill -TERM $Q 2>/dev/null; wait $Q; }; exit 143' TERM INT
"$PY_XR" -u "$RCD/collect/warm_xr_code.py" "$SUP_RC_XR_MODEL" || { say WARM_FAIL; exit 1; }   # one writer first; the servers then find the file complete
RC=0
for x in $RFX_PLAN; do IFS=: read -r k p s m <<< "$x"; a="$k"; vm="$VM"
  case "$k" in
    plain) e=(RCV_TAU=plain RCV_ADAPTER=base);;
    untrained) e=(RCV_TAU="${p:?}" RCV_ADAPTER=base);;
    sup) e=(RCV_TAU="${p:?}" RCV_ADAPTER="${s:?}"); [ -z "${m:-}" ] || { a="sup_$m"; vm="$m"; };;
    stall_retry|stall_retry_any|fixed_retry) e=(RCV_TAU=plain RCV_ADAPTER=base RCV_RULE="$k");;
    random_action) e=(RCV_TAU=plain RCV_ADAPTER=base RCV_RULE="$k" RCV_RULE_P="${p:?}" RCV_RULE_SEED="${s:?}");;
    *) say "bad plan item $x"; RC=2; break;;
  esac
  env RCV_ARM="$a" VIS_MODE="$vm" "${e[@]}" "$PY_ROBOCASA" -u "$RCD/closed_loop/queue_fix.py" < /dev/null & Q=$!; wait $Q; R=$?; Q=; say "ARM_END $x rc=$R"
  rm -rf -- "$RC_TMP/rcv_${RCV_RUN}_$a"; [ $R = 0 ] || { RC=$R; break; }
done
"$PY_ROBOCASA" -u "$RCD/collect/check_fix.py" "$O" | cut -c1-600 || RC=$(( RC ? RC : 1 ))
say "CLOSED_LOOP_END rc=$RC elapsed=$(( $(date +%s) - T0 )) s"; exit $RC
