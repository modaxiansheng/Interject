#!/usr/bin/env bash
# From the repository root, run bash robotwin/training/run.sh plan
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/../env.sh"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${RT_FIT_BLAS_THREADS:-1}"
exec "$PY_NODE" -I -B "$HERE/workflow.py" "$@"
