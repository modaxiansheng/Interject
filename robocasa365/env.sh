# Settings of the RoboCasa365 part. Source this file from every script of robocasa365/. It sources scripts/env.sh first (INTERJECT_ROOT, INTERJECT_DATA, INTERJECT_RUNS, SUP_MODEL, PY_SUP).
# Every value can be set in the environment before a script is started; the lines below only fill in defaults.
. "$(dirname "${BASH_SOURCE[0]}")/../scripts/env.sh"
export RCD="$INTERJECT_ROOT/robocasa365"

# ---- python: three environments (see setup/). PY_SUP comes from scripts/env.sh.
export PY_ROBOCASA="${PY_ROBOCASA:-$INTERJECT_ROOT/envs/robocasa/bin/python}"   # simulator: robocasa, robosuite, mujoco
export PY_XR="${PY_XR:-$INTERJECT_ROOT/envs/xiaomi_robotics_1/bin/python}"       # policy server: Xiaomi-Robotics-1

# ---- policy
export SUP_RC_XR_REPO="${SUP_RC_XR_REPO:-$INTERJECT_ROOT/third_party/Xiaomi-Robotics-1}"                     # checkout with eval_robocasa365
export SUP_RC_XR_MODEL="${SUP_RC_XR_MODEL:-$INTERJECT_ROOT/checkpoints/Xiaomi-Robotics-1-RoboCasa365}"       # weights and model code

# ---- names read by collect/vqueue.py and closed_loop/queue_rule.py
export VR_PY_SIM="$PY_ROBOCASA" VR_PY_XR="$PY_XR" VR_PY_SUP="$PY_SUP" VR_QWEN="$SUP_MODEL"
export VR_OVERLAY="${VR_OVERLAY:-}"                                 # extra PYTHONPATH of the supervisor, proposer and localiser servers; normally empty
export RC_TMP="${RC_TMP:-${TMPDIR:-/tmp}/interject_rc}"             # temporary images, unpacked image archives and training output; may need several GB
export RC_JOB_NAME="${RC_JOB_NAME:-$(hostname)}"                    # name of this copy; must differ between machines that share INTERJECT_DATA / INTERJECT_RUNS
export SUP_IMG="${SUP_IMG:-1}"                                      # 1: the camera images of every checkpoint are saved (needed for the image version)

# ---- threads, rendering
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME
mkdir -p "$RC_TMP"
# absolute paths without a trailing slash: gate.py compares folder names, and the workers run in another working directory
INTERJECT_DATA="$(cd "$INTERJECT_DATA" && pwd)" && INTERJECT_RUNS="$(cd "$INTERJECT_RUNS" && pwd)" && RC_TMP="$(cd "$RC_TMP" && pwd)" || { echo "cannot enter INTERJECT_DATA, INTERJECT_RUNS or RC_TMP"; exit 1; }

# rc_sim_env: checks and settings of the two steps that run the simulator and the servers (collection, closed loop). Uses the GPUs 0 .. C_NGPU-1.
rc_sim_env() {
  local x
  unset MUJOCO_EGL_DEVICE_ID EGL_DEVICE_ID CUDA_VISIBLE_DEVICES
  for x in "$PY_ROBOCASA" "$PY_XR" "$PY_SUP"; do command -v "$x" > /dev/null || { say "MISSING python $x (set PY_ROBOCASA, PY_XR, PY_SUP; see robocasa365/setup)"; return 1; }; done
  [ -d "$SUP_RC_XR_REPO" ] || { say "MISSING checkout $SUP_RC_XR_REPO (set SUP_RC_XR_REPO)"; return 1; }
  [ -s "$SUP_RC_XR_MODEL/config.json" ] || { say "MISSING policy weights $SUP_RC_XR_MODEL (set SUP_RC_XR_MODEL)"; return 1; }
  [ -s "$SUP_MODEL/config.json" ] || { say "MISSING model folder $SUP_MODEL (set SUP_MODEL)"; return 1; }
  export C_NGPU="${C_NGPU:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')}"
  [ "$C_NGPU" -ge 1 ] || { say "no GPU found"; return 1; }
  # attention of the policy server; written into every record
  if [ -z "${SUP_RC_XR_ATTN:-}" ]; then if "$PY_XR" -c "import flash_attn" 2>/dev/null; then SUP_RC_XR_ATTN=flash_attention_2; else SUP_RC_XR_ATTN=sdpa; fi; fi; export SUP_RC_XR_ATTN
  # digest of all files of the policy weights; written into every record and part of the identity that must match when a run is resumed (reads about 10 GB)
  if [ -z "${SUP_RC_XR_WEIGHTS_SHA:-}" ]; then
    SUP_RC_XR_WEIGHTS_SHA="$(set -o pipefail; cd "$SUP_RC_XR_MODEL" && find -L . -type f -not -path '*/.*' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16)" || { say "cannot read $SUP_RC_XR_MODEL"; return 1; }
  fi; export SUP_RC_XR_WEIGHTS_SHA
}
