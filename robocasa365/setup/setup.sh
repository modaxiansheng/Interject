#!/bin/bash
# Prepare the simulator and the policy of the RoboCasa365 part: code at fixed commits, two Python 3.11 environments, assets, policy weights. Needs network, git, curl and Python 3.11 (3.11.14 was used).
# Usage: bash robocasa365/setup/setup.sh [code] [envs] [flash] [assets] [weights]          Without arguments all steps are run. Finished steps are skipped.
# Everything goes to the default places of robocasa365/env.sh: $INTERJECT_ROOT/third_party, envs, checkpoints. The assets take about 22 GB unpacked, the weights about 10 GB, the two environments about 16 GB.
# The environment of the supervisor (PY_SUP: torch and a transformers version that knows Qwen3.5) and the weights of Qwen3.5-4B (SUP_MODEL) are not installed here.
# The sha256 of the asset zips, of the policy weights with their model code, and of the flash-attention wheel are compared with public_files.tsv. This check was added for the release and has not been run on real downloads.
# Read the licences of the code, weights and assets before you use them; they come from their own publishers.
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh" || exit 1
TP="$INTERJECT_ROOT/third_party"; EN="$INTERJECT_ROOT/envs"; SD="$RCD/setup"; PY311="${PY311:-python3.11}"; DL="${RC_DOWNLOADS:-$RC_TMP/downloads}"; mkdir -p "$TP" "$EN" "$DL"
want() { awk -F'\t' -v k="$1" -v n="$2" '$1 == k && $2 == n {print $3}' "$SD/public_files.tsv"; }   # want KIND FILE : recorded sha256
same() { [ -n "$2" ] && [ "$(sha256sum "$1" 2>/dev/null | cut -d' ' -f1)" = "$2" ]; }   # same PATH SHA256
STEPS="${*:-code envs flash assets weights}"; has() { case " $STEPS " in *" $1 "*) return 0;; esac; return 1; }

clone() {   # clone NAME URL COMMIT
  [ "$(git -C "$TP/$1" rev-parse HEAD 2>/dev/null)" = "$3" ] && { say "have $1"; return 0; }
  [ -d "$TP/$1/.git" ] || git clone "$2" "$TP/$1" || return 1
  git -C "$TP/$1" checkout --quiet "$3" && say "CODE_OK $1 $3"
}
if has code; then
  clone Xiaomi-Robotics-1 https://github.com/XiaomiRobotics/Xiaomi-Robotics-1 0dd7aef8dc87296246aae812a1f59ccb708e5546 || exit 2
  clone robosuite https://github.com/ARISE-Initiative/robosuite 5ce6643f3092639d08f7b0f90ed1c6a84f50552c || exit 2
  clone robocasa https://github.com/robocasa/robocasa 7bfc60c9d26c02506d4265cbe0e86b35e6e25d42 || exit 2
fi

mkenv() {   # mkenv FOLDER TORCH_REQUIREMENTS REQUIREMENTS : every version is pinned, so no dependency resolution
  [ -f "$1/.requirements_ok" ] && { say "have $1"; return 0; }
  [ -x "$1/bin/python" ] || "$PY311" -m venv "$1" || return 1
  "$1/bin/python" -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu128 -r "$2" && "$1/bin/python" -m pip install --no-deps --prefer-binary -r "$3" && touch "$1/.requirements_ok" && say "ENV_OK $1"
}
if has envs; then
  mkenv "$EN/robocasa" "$SD/requirements_robocasa_torch.txt" "$SD/requirements_robocasa.txt" || exit 3
  [ -f "$EN/robocasa/.editable_ok" ] || { "$EN/robocasa/bin/python" -m pip install --no-deps --no-build-isolation -e "$TP/robosuite" -e "$TP/robocasa" && touch "$EN/robocasa/.editable_ok"; } || exit 3
  mkenv "$EN/xiaomi_robotics_1" "$SD/requirements_policy_torch.txt" "$SD/requirements_policy.txt" || exit 3
fi

if has flash; then   # optional; without it the policy server uses sdpa attention (env.sh finds out, every record says which one was used)
  P="$EN/xiaomi_robotics_1/bin/python"
  F=flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
  "$P" -c "import flash_attn" 2>/dev/null || { { same "$DL/$F" "$(want wheel "$F")" || curl -fL --retry 3 -o "$DL/$F" "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/${F//+/%2B}"; } && same "$DL/$F" "$(want wheel "$F")" && "$P" -m pip install --no-deps "$DL/$F"; } \
    || say "FLASH_UNAVAILABLE: the policy server will use sdpa attention"
fi

get_zip() {   # get_zip REPOSITORY FILE TARGET_PARENT : download a zip of a Hugging Face dataset, compare its sha256, unpack it into TARGET_PARENT
  local z="$DL/$2"; [ -f "$DL/.done_$2" ] && return 0
  curl -fL --retry 8 --retry-delay 10 -C - -o "$z" "https://huggingface.co/datasets/$1/resolve/main/$2" || return 1
  same "$z" "$(want asset "$2")" || { say "SHA_MISMATCH $z : not the file that was used (changed upstream, or damaged; delete it to download again)"; return 1; }
  mkdir -p "$3" && "$EN/robocasa/bin/python" -I -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$z" "$3" && rm -f "$z" && touch "$DL/.done_$2" && say "ASSETS_OK $2"
}
if has assets; then
  AS="$TP/robocasa/robocasa/models/assets"; [ -d "$AS" ] || { say "MISSING $AS (run the step code)"; exit 4; }
  get_zip robocasa/robocasa-assets textures.zip "$AS" && get_zip robocasa/robocasa-assets generative_textures.zip "$AS" \
    && get_zip robocasa/robocasa-assets objaverse.zip "$AS/objects" && get_zip robocasa/robocasa-assets aigen_objs.zip "$AS/objects" \
    && get_zip IIFAN/robocasa365-lightwheel-objects objects_lightwheel.zip "$AS/objects" && get_zip IIFAN/robocasa365-lightwheel-fixtures fixtures_lightwheel.zip "$AS" || exit 4      # each zip holds its own top folder
  for d in textures generative_textures fixtures objects/objaverse objects/aigen_objs objects/lightwheel; do [ -d "$AS/$d" ] || { say "ASSETS_MISSING $AS/$d"; exit 4; }; done
fi

if has weights; then
  [ -s "$SUP_RC_XR_MODEL/config.json" ] && [ -f "$SUP_RC_XR_MODEL/.download_ok" ] || "$EN/robocasa/bin/python" - "$SUP_RC_XR_MODEL" <<'PYEOF' || exit 5
import os, sys
for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"): os.environ.pop(k, None)
from huggingface_hub import snapshot_download
snapshot_download("XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365", local_dir=sys.argv[1]); open(os.path.join(sys.argv[1], ".download_ok"), "w").close()
PYEOF
  bad=0; while IFS=$'\t' read -r k n s; do [ "$k" != weight ] || same "$SUP_RC_XR_MODEL/$n" "$s" || { say "SHA_MISMATCH $SUP_RC_XR_MODEL/$n : not the file that was used"; bad=1; }; done < "$SD/public_files.tsv"
  [ $bad = 0 ] || exit 5; say "WEIGHTS_OK $SUP_RC_XR_MODEL"
fi

if has envs; then
  CUDA_VISIBLE_DEVICES="" "$EN/robocasa/bin/python" -c "import robocasa, robosuite, mujoco, numpy, torch; print('IMPORT_OK simulator', robosuite.__version__, mujoco.__version__, numpy.__version__, torch.__version__)" || exit 6
  CUDA_VISIBLE_DEVICES="" "$EN/xiaomi_robotics_1/bin/python" -c "import torch, transformers; print('IMPORT_OK policy', torch.__version__, transformers.__version__)" || exit 6
fi
say "SETUP_END"
