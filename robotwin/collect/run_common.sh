# Helpers of the RoboTwin run scripts. Source robotwin/env.sh first.

rt_check() {   # rt_check [qwen]: files that every run needs; "qwen" = also the files of the Qwen servers
  local f bad=0 p
  for f in "$ROBOTWIN_ROOT/scripts/eval_policy_xpolicylab.py" "$ROBOTWIN_ROOT/assets/objects" "$XPOLICYLAB_ROOT/setup_policy_server_shared.py" "$XPOLICYLAB_ROOT"/policy/LingBot_VLA_rep/{__init__.py,deploy.yml,model.py} "$XPL_IMPORT_SHIM/XPolicyLab" \
      "$RT_CKPT_DIR/lingbot_rep_view/config.json" "$RT_CKPT_DIR/lingbot_rep_view/model.safetensors" "$RT_CKPT_DIR/Qwen2.5-VL-3B-Instruct/config.json"; do
    [ -e "$f" ] || { say "MISSING $f (see robotwin/README.md, setup)"; bad=1; }; done
  for p in "$PY_NODE" "$PY_ROBOTWIN" "$PY_LINGBOT"; do command -v "$p" > /dev/null || { say "MISSING python $p"; bad=1; }; done
  if [ "${1:-}" = qwen ]; then
    [ -s "$SUP_MODEL/config.json" ] || { say "MISSING $SUP_MODEL/config.json (set SUP_MODEL)"; bad=1; }
    command -v "$PY_SUP" > /dev/null || { say "MISSING python $PY_SUP (set PY_SUP)"; bad=1; }
    [ "$PY_SUP" != "$PY_ROBOTWIN" ] || { say "PY_SUP and PY_ROBOTWIN must be different paths (the simulator workers are recognised by PY_ROBOTWIN)"; bad=1; }
    [ "${VC_PROPOSER:-clean}" = clean ] || { say "VC_PROPOSER=$VC_PROPOSER needs a server that is not part of this repository"; bad=1; }
  fi
  [ "$PY_LINGBOT" != "$PY_ROBOTWIN" ] || { say "PY_LINGBOT and PY_ROBOTWIN must be different paths"; bad=1; }
  return $bad; }

rt_cards() {   # rt_cards A B: number of GPUs and simulators per GPU (VC_SIMS, one value per GPU): A on a GPU with Qwen servers, B on the others; one GPU: 2
  local g s="" q
  : "${C_NGPU:=$(nvidia-smi -L | grep -c '^GPU')}"; [[ "$C_NGPU" =~ ^[1-9][0-9]*$ ]] || { say "NO_GPU"; return 1; }
  if [ "$C_NGPU" -ge 8 ]; then : "${VC_CAND_CARDS:=0,1}" "${VC_LOC_CARDS:=0,1}"; else : "${VC_CAND_CARDS:=0}" "${VC_LOC_CARDS:=0}"; fi
  if [ -z "${VC_SIMS:-}" ]; then q=",$VC_CAND_CARDS,$VC_LOC_CARDS,"
    for ((g = 0; g < C_NGPU; g++)); do case "$q" in *",$g,"*) s="$s,$1";; *) s="$s,$2";; esac; done
    VC_SIMS="${s:1}"; [ "$C_NGPU" != 1 ] || [ "$1" = "$2" ] || VC_SIMS=2; fi
  export C_NGPU VC_CAND_CARDS VC_LOC_CARDS VC_SIMS; say "GPUs $C_NGPU simulators per GPU $VC_SIMS proposer / supervisor server on $VC_CAND_CARDS localisation server on $VC_LOC_CARDS"; }

rt_work() {   # local work folder of this start
  if [ -z "${RT_WORK:-}" ]; then RT_WORK="$(mktemp -d "${TMPDIR:-/tmp}/interject_robotwin.XXXXXX")" || return 1; fi
  mkdir -p "$RT_WORK" && export RT_WORK="$(cd "$RT_WORK" && pwd)" && say "WORK $RT_WORK"; ulimit -n 65535 2>/dev/null || true; }

rt_loop() {   # rt_loop COMMAND...: run a scheduler; start it again (at most 25 passes) when it stops with code 5 (a server died, usually GPU memory). Good rows are kept.
  local n m rc=0 p
  for n in $(seq "${RT_PASSES:-25}"); do
    "$@" & p=$!; trap 'kill -TERM '"$p"' 2>/dev/null' TERM INT
    wait "$p"; rc=$?; while kill -0 "$p" 2>/dev/null; do wait "$p"; rc=$?; done; trap - TERM INT
    say "PASS $n rc=$rc"; [ "$rc" = 5 ] || break; sleep "${RT_PASS_SLEEP:-60}"
    m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n "$C_NGPU" | sort -n | tail -n 1); [ "$m" -lt "${RT_PASS_MAX_MIB:-3000}" ] || { say "STOP: $m MiB still in use on a GPU"; break; }
  done; return "$rc"; }
