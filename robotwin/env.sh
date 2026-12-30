# Settings of the RoboTwin 2.0 part. Every script in robotwin/ sources this file; it sources scripts/env.sh first (INTERJECT_ROOT, INTERJECT_DATA, INTERJECT_RUNS, SUP_MODEL, PY, PY_SUP).
# Every value can be set in the environment before a script is started (give absolute paths); the lines below only fill in defaults.
. "$(dirname "${BASH_SOURCE[0]}")/../scripts/env.sh"

# ---- where results go
export RT_DATA="${RT_DATA:-$INTERJECT_DATA/robotwin}"    # branch data (gen_vpg/) and pairs (pairs_vpg/)
export RT_RUNS="${RT_RUNS:-$INTERJECT_RUNS/robotwin}"    # closed-loop results: plain/, sup/, rules/, guard_check/
mkdir -p "$RT_DATA" "$RT_RUNS"; RT_DATA="$(cd "$RT_DATA" && pwd)"; RT_RUNS="$(cd "$RT_RUNS" && pwd)"    # absolute: the workers run in ROBOTWIN_ROOT
# RT_WORK = local work folder (server and simulator logs, guarded shader, query images). Not set: every start makes a new folder below TMPDIR; it can be deleted when the run has ended.
export RT_NODE_NAME="${RT_NODE_NAME:-run}"               # name of this run in the claim and node files; give parallel starts on one machine different names

# ---- RoboTwin, policy and weights (made by setup/build_env.sh and setup/get_resources.sh)
RT_HOME="${RT_HOME:-$INTERJECT_ROOT/third_party/robotwin_env}"
export ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-$RT_HOME/RoboTwin}"                       # RoboTwin checkout with assets
export XPOLICYLAB_ROOT="${XPOLICYLAB_ROOT:-$ROBOTWIN_ROOT/XPolicyLab}"           # XPolicyLab checkout inside it, with the additions of policy_adapter/
export XPL_IMPORT_SHIM="${XPL_IMPORT_SHIM:-$XPOLICYLAB_ROOT/.xpl_import_shim}"   # folder that holds one link XPolicyLab -> XPOLICYLAB_ROOT, so that "import XPolicyLab" works
export PY_ROBOTWIN="${PY_ROBOTWIN:-$RT_HOME/env_robotwin/bin/python}"            # simulator environment (sapien, mplib, curobo)
export PY_LINGBOT="${PY_LINGBOT:-$RT_HOME/env_lingbot/bin/python}"               # policy environment (LingBot-VLA)
export RT_CKPT_DIR="${RT_CKPT_DIR:-$INTERJECT_ROOT/checkpoints/robotwin}"        # lingbot-vla-4b-posttrain-robotwin/, lingbot_rep_view/, Qwen2.5-VL-3B-Instruct/
export RT_POLICY_NAME="${RT_POLICY_NAME:-lingbot-vla-4b-posttrain-robotwin}"
export PY_NODE="${PY_NODE:-python3}"                                             # any python >= 3.8 for the schedulers (standard library only)

# ---- Qwen servers (they run with PY_SUP and do not inherit PYTHONPATH / LD_LIBRARY_PATH)
export QWEN_PYTHONPATH="${QWEN_PYTHONPATH:-}"              # extra packages for PY_SUP, if needed
export QWEN_LD_LIBRARY_PATH="${QWEN_LD_LIBRARY_PATH:-}"    # library folders for PY_SUP, if needed (NVIDIA driver, libglvnd)

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME CUDA_VISIBLE_DEVICES           # the schedulers use GPU 0 .. C_NGPU-1 of nvidia-smi
unset TRITON_PTXAS_PATH TRITON_CUOBJDUMP_PATH TRITON_NVDISASM_PATH TRITON_CUPTI_LIB_PATH TRITON_CUPTI_INCLUDE_PATH   # the triton package brings its own tools
