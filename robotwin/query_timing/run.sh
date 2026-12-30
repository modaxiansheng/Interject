#!/usr/bin/env bash
# One simulator allocation per invocation. --plan and --check are CPU-only.
set -euo pipefail
RTB="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$RTB/env.sh"
. "$RTB/collect/run_common.sh"
export PYTHONDONTWRITEBYTECODE=1
if [[ " $* " == *" --run "* ]]; then
    rt_check
    if [[ "$(nvidia-smi -L | grep -c '^GPU')" != 1 ]]; then
        echo 'Allocate exactly one visible physical GPU per process (device 0 inside its container).' >&2
        exit 2
    fi
    export C_NGPU=1
    rt_cards 3 3
    rt_work
else
    export RT_WORK="${TMPDIR:-/tmp}"
fi
exec "$PY_NODE" -u "$RTB/query_timing/q_node.py" "$@"
