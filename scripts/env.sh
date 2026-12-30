# Shared settings. Source this file from every script:  . "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
# Every value can be set in the environment before the script is started; the lines below only fill in defaults.

# ---- folders
export INTERJECT_ROOT="${INTERJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"   # repository root
export INTERJECT_DATA="${INTERJECT_DATA:-$INTERJECT_ROOT/data}"                               # branch data, job tables, preference pairs
export INTERJECT_RUNS="${INTERJECT_RUNS:-$INTERJECT_ROOT/runs}"                               # training runs, evaluation results, caches

# ---- weights
export PI05_CHECKPOINT_PATH="${PI05_CHECKPOINT_PATH:-$INTERJECT_ROOT/checkpoints/pi05_libero}"   # policy: model.safetensors and model.safetensors.sha256
export SUP_MODEL="${SUP_MODEL:-$INTERJECT_ROOT/checkpoints/Qwen3.5-4B}"                          # base model of the supervisor and of the object localiser

# ---- python
export PY="${PY:-python}"              # environment with the simulator and the policy
export PY_SUP="${PY_SUP:-$PY}"         # environment with a transformers version that knows Qwen3.5; set it if this is not the same as PY

# ---- simulator and policy code (only needed by the steps that run LIBERO-PRO)
export RPENT_ROOT="${RPENT_ROOT:-$INTERJECT_ROOT/third_party/RPent}"                 # RPent checkout: robots.libero.env_server and rpent.*
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$INTERJECT_ROOT/third_party/libero_cfg}"   # folder with the LIBERO config.yaml that points to the LIBERO-PRO task files
export LIBERO_TYPE="${LIBERO_TYPE:-pro}" ROBOT_PLATFORM="${ROBOT_PLATFORM:-LIBERO}"
export MUJOCO_GL="${MUJOCO_GL:-egl}" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID    # the same GPU numbers in nvidia-smi, CUDA and EGL
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}" XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

# ---- all weights are read from local folders
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}" HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

mkdir -p "$INTERJECT_DATA" "$INTERJECT_RUNS"
say() { echo "$(date '+%F %T') $*"; }
