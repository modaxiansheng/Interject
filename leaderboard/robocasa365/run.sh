#!/usr/bin/env bash
# Portable official-start evaluation in a user-selected private working directory.
set -euo pipefail
umask 077
HERE="$(cd "$(dirname "$0")" && pwd -P)"
PY311="${PY311:-python3.11}"
CACHE="${INTERJECT_WORK:-$HERE/work}"
REPO="${INTERJECT_ROOT:-$CACHE/Interject}"
RESULTS="${RESULTS:-$HERE/runs}"
REV=04f3b34fa91508fa292679bd51130dbd3333cc67
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
case "${1:-run}" in
  audit)
    "$PY311" "$HERE/audit.py"
    exit 0 ;;
  run|prepare|both) ;;
  *) echo "Usage: bash run.sh [audit|prepare|run|both]" >&2;exit 2 ;;
esac
mkdir -p "$CACHE"
if [ ! -e "$REPO" ];then
    git clone --no-checkout https://github.com/modaxiansheng/Interject.git "$REPO"
    git -C "$REPO" checkout --detach "$REV"
fi
REPO="$(cd "$REPO" && pwd -P)"
"$PY311" "$HERE/audit.py" --upstream "$REPO"
export INTERJECT_ROOT="$REPO" PY311
export PY_SUP="${PY_SUP:-$REPO/envs/qwen/bin/python}"
export SUP_MODEL="${SUP_MODEL:-$REPO/checkpoints/Qwen3.5-4B}"
export HF_HOME="${HF_HOME:-$CACHE/huggingface}" PIP_CACHE_DIR="${PIP_CACHE_DIR:-$CACHE/pip}"
export RC_TMP="${RC_TMP:-$CACHE/assets}" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ "${PREPARED:-0}" != 1 ];then
    mkdir -p "$REPO/data" "$REPO/runs" "$REPO/checkpoints" "$REPO/envs" "$RC_TMP"
    (cd "$REPO" && bash robocasa365/setup/setup.sh code envs assets weights)
    if [ "$PY_SUP" = "$REPO/envs/qwen/bin/python" ];then
        installed="$REPO/envs/qwen/.interject-judge-deps"
        expected="$(sha256sum "$HERE/requirements-judge.txt" | cut -d' ' -f1)"
        if [ ! -x "$PY_SUP" ] || [ ! -f "$installed" ] || [ "$(cat "$installed")" != "$expected" ];then
            "$PY311" -m venv "$REPO/envs/qwen"
            "$PY_SUP" -m pip install --no-deps --index-url https://pypi.org/simple -r "$HERE/requirements-judge.txt"
            "$PY_SUP" -m pip check
            printf '%s\n' "$expected" > "$installed"
        fi
    else
        [ -x "$PY_SUP" ] || { echo 'External PY_SUP is missing';exit 3; }
    fi
    "$PY_SUP" - "$SUP_MODEL" "$HERE/qwen_meta.json" <<'PY'
from huggingface_hub import snapshot_download
from pathlib import Path as P
import json,sys
path=P(sys.argv[1])
info=json.load(open(sys.argv[2]))
assert info['id']=='Qwen/Qwen3.5-4B'
def missing(f):
    name=f['rfilename']
    if '/' in name or name.startswith('.') or name in ('README.md','LICENSE'):return False
    p=path/name
    return not p.is_file() or p.stat().st_size!=f['size']
if any(missing(f) for f in info['siblings']):
    snapshot_download(info['id'],revision=info['sha'],local_dir=str(path))
PY
fi
if [ "${1:-run}" = prepare ];then
    "$PY311" "$HERE/evaluate.py" --upstream "$REPO" --prepare
    exit 0
fi
"$PY311" "$HERE/evaluate.py" --upstream "$REPO" --dry-run
"$PY311" "$HERE/evaluate.py" --upstream "$REPO" --out "$RESULTS" --arm interject
if [ "${1:-run}" = both ];then
    "$PY311" "$HERE/evaluate.py" --upstream "$REPO" --out "$RESULTS" --arm plain
    "$PY_SUP" "$HERE/summarize.py" --out "$RESULTS" --paired
else
    "$PY311" "$HERE/summarize.py" --out "$RESULTS"
fi
