#!/bin/bash
# Builds the simulator and policy environments of the RoboTwin part below RT_HOME (default third_party/robotwin_env). Needs network, git, uv, a CUDA 11.8 toolkit and gcc 11.
# This is a one-machine rewrite of the setup that was used; the rewrite itself has not been run. Commits and package versions are those that were used.
# The five curobo libraries are compiled here and are not byte-identical to the ones used for the paper. curobo plans the motions of the expert check, so in rare cases another seed could be skipped.
# Usage: CUDA_HOME=<CUDA 11.8 toolkit> CC=<gcc 11> CXX=<g++ 11> bash robotwin/setup/build_env.sh
#   (for example a conda environment with cuda-toolkit=11.8 from nvidia/label/cuda-11.8.0 and gcc_linux-64=11 gxx_linux-64=11 from conda-forge)
#   TORCH_CUDA_ARCH_LIST  GPU architecture for pytorch3d and curobo (default 8.0; 8.6 for RTX 30, 8.9 for RTX 40)     MAX_JOBS=16
# Afterwards: run setup/get_resources.sh. Finished steps are skipped when the script is run again.
set -uo pipefail
RTB="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; . "$RTB/env.sh"; SET="$RTB/setup"
for c in git uv; do command -v "$c" > /dev/null || { say "MISSING $c"; exit 2; }; done
: "${CUDA_HOME:?set CUDA_HOME to a CUDA 11.8 toolkit}" "${CC:?set CC to gcc 11}" "${CXX:?set CXX to g++ 11}"; [ -x "$CUDA_HOME/bin/nvcc" ] || { say "MISSING $CUDA_HOME/bin/nvcc"; exit 2; }
export CUDA_HOME CC CXX CUDAHOSTCXX="$CXX" PATH="$CUDA_HOME/bin:$PATH" FORCE_CUDA=1 MAX_JOBS="${MAX_JOBS:-16}" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}" GIT_LFS_SKIP_SMUDGE=1 UV_HTTP_TIMEOUT=600
[ "$ROBOTWIN_ROOT" = "$RT_HOME/RoboTwin" ] && [ "$XPOLICYLAB_ROOT" = "$ROBOTWIN_ROOT/XPolicyLab" ] || { say "this script builds below RT_HOME; unset ROBOTWIN_ROOT and XPOLICYLAB_ROOT"; exit 2; }
mkdir -p "$RT_HOME/logs" "$RT_HOME/wheels"; LOG="$RT_HOME/logs"; ERT="$RT_HOME/env_robotwin"; ELB="$RT_HOME/env_lingbot"; BLD="$RT_HOME/env_build"

clone() {   # clone FOLDER URL COMMIT
  [ -d "$1/.git" ] || git clone -q "$2" "$1" || { say "CLONE_FAILED $2"; exit 3; }
  git -C "$1" -c advice.detachedHead=false checkout -q "$3" && [ "$(git -C "$1" rev-parse HEAD)" = "$3" ] || { say "CHECKOUT_FAILED $1 $3"; exit 3; }; say "GIT_OK $1 $3"; }
clone "$ROBOTWIN_ROOT" https://github.com/RoboTwin-Platform/RoboTwin.git ea8b21121ebb3cd201ff5b3fe361944ac94eda3f
clone "$XPOLICYLAB_ROOT" https://github.com/XPolicyLab/XPolicyLab.git fa431ecd893ee706883e64fe5fe1464ec8cd928d
LBD="$XPOLICYLAB_ROOT/policy/LingBot_VLA/lingbot_vla"
clone "$LBD/.vendor/lerobot" https://github.com/huggingface/lerobot.git 0cf864870cf29f4738d3ade893e6fd13fbd7cdb5
clone "$ROBOTWIN_ROOT/envs/curobo" https://github.com/NVlabs/curobo.git d64c4b005459db10c5dd867d8b30a87d5bda9bdb
clone "$RT_HOME/pytorch3d" https://github.com/facebookresearch/pytorch3d.git 75ebeeaea0908c5527e7b1e305fbc7681382db47
mkdir -p "$XPL_IMPORT_SHIM" && ln -sfn "$XPOLICYLAB_ROOT" "$XPL_IMPORT_SHIM/XPolicyLab"

# ---- pytorch3d wheel and curobo extensions (compiled in place)
if ! ls "$RT_HOME"/wheels/pytorch3d-*.whl > /dev/null 2>&1 || [ "$(ls "$ROBOTWIN_ROOT"/envs/curobo/src/curobo/curobolib/*.so 2>/dev/null | wc -l)" != 5 ]; then
  [ -x "$BLD/bin/python" ] || uv venv -q --python 3.11.14 "$BLD" || exit 4
  uv pip install -q --python "$BLD/bin/python" "torch @ https://download.pytorch.org/whl/cu118/torch-2.4.1%2Bcu118-cp311-cp311-linux_x86_64.whl" "torchvision @ https://download.pytorch.org/whl/cu118/torchvision-0.19.1%2Bcu118-cp311-cp311-linux_x86_64.whl" \
    numpy==1.26.4 setuptools==69.5.1 wheel ninja setuptools_scm pip > "$LOG/build_env.log" 2>&1 || { say "FAILED build environment, see $LOG/build_env.log"; exit 4; }
  ( cd "$RT_HOME/pytorch3d" && "$BLD/bin/python" -m pip wheel --no-build-isolation --no-deps -w "$RT_HOME/wheels" . ) > "$LOG/pytorch3d.log" 2>&1 || { say "FAILED pytorch3d, see $LOG/pytorch3d.log"; exit 4; }
  ( cd "$ROBOTWIN_ROOT/envs/curobo" && "$BLD/bin/python" -m pip install --no-build-isolation --no-deps -e . ) > "$LOG/curobo.log" 2>&1 || { say "FAILED curobo, see $LOG/curobo.log"; exit 4; }
fi; say BUILD_OK

# ---- simulator environment
if [ ! -f "$ERT/.ok" ]; then
  rm -rf "$ERT"; uv venv -q --python 3.11.14 "$ERT" || exit 5; sp="$ERT/lib/python3.11/site-packages"; P=(uv pip install -q --python "$ERT/bin/python" --no-deps)
  { "${P[@]}" -r "$SET/requirements_robotwin.txt" && "${P[@]}" --python-platform x86_64-manylinux_2_17 -r "$SET/requirements_robotwin_manylinux2_17.txt" && "${P[@]}" "$RT_HOME"/wheels/pytorch3d-*.whl && "${P[@]}" -e "$XPOLICYLAB_ROOT"; } > "$LOG/env_robotwin.log" 2>&1 || { say "FAILED env_robotwin, see $LOG/env_robotwin.log"; exit 5; }
  # curobo is used from the source folder (its extensions were compiled there)
  echo "$ROBOTWIN_ROOT/envs/curobo/src" > "$sp/__editable__.nvidia_curobo-0.7.8.pth"; mkdir -p "$sp/nvidia_curobo-0.7.8.dist-info"
  printf 'Metadata-Version: 2.1\nName: nvidia_curobo\nVersion: 0.7.8\n' > "$sp/nvidia_curobo-0.7.8.dist-info/METADATA"; : > "$sp/nvidia_curobo-0.7.8.dist-info/RECORD"
  # the two patches of the RoboTwin installation script
  sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' "$sp/sapien/wrapper/urdf_loader.py"
  sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' "$sp/mplib/planner.py"
  echo "13aad693f05663472a4f1b59ea34fb313db6ee2f1416fce19ad4830cfa588059  $sp/sapien/wrapper/urdf_loader.py
23c51d083ce1892e5fbd0e1473df432d1c33609e50bfac8bdf9e8bfcf6c2cf3c  $sp/mplib/planner.py" | sha256sum -c --quiet || { say "the patched files are not those that were used (other sapien or mplib version?)"; exit 5; }
  touch "$ERT/.ok"
fi; say ENV_ROBOTWIN_OK

# ---- policy environment
if [ ! -f "$ELB/.ok" ]; then
  FA=flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl; W="$RT_HOME/wheels/$FA"
  [ -s "$W" ] || curl -sSL --retry 2 -o "$W" "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/$FA"
  echo "3d41b2fc55753faa7f45d6568ea73a96b96afb48b82994ab9b49bcbcb6c87588  $W" | sha256sum -c --quiet || { say "BAD flash-attn wheel $W"; exit 6; }
  rm -rf "$ELB"; uv venv -q --python 3.11.14 "$ELB" || exit 6; P=(uv pip install -q --python "$ELB/bin/python" --no-deps)
  { "${P[@]}" -r "$SET/requirements_lingbot.txt" "$W" && "${P[@]}" --python-platform x86_64-manylinux_2_17 -r "$SET/requirements_lingbot_manylinux2_17.txt" && "${P[@]}" -e "$LBD/.vendor/lerobot" -e "$LBD" -e "$XPOLICYLAB_ROOT"; } > "$LOG/env_lingbot.log" 2>&1 \
    || { say "FAILED env_lingbot, see $LOG/env_lingbot.log"; exit 6; }
  touch "$ELB/.ok"
fi; say ENV_LINGBOT_OK
# the additions to XPolicyLab (robotwin/policy_adapter)
cp -r "$RTB/policy_adapter/XPolicyLab/." "$XPOLICYLAB_ROOT/" && say ADAPTER_OK || { say "FAILED to copy policy_adapter"; exit 7; }
say "BUILD_END next: setup/get_resources.sh"
