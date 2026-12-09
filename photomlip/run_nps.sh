#!/usr/bin/env bash
# Run one photomlip script on the NPS under a timeout, after the same checks as npubench/run_nps.sh: no other user on
# the NPS, the NPU lock free, no other run of ours. Usage: bash run_nps.sh <timeout_s> <script> [args...]
# e.g. bash run_nps.sh 900 npu_static --model npu_inputs/cluster.pt --frames npu_inputs/s12.extxyz --backend qant ...
# Shared-NPU rule (2026-11-13): no start while npu_guard.sh's flag ~/photonic_MLIP/NPU_YIELD is raised or another user
# is logged in or running anything (npu_presence.sh); idle VS Code server programs left behind after logout do not
# count. Exit code 3 = not started, retry later.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
source ../npubench/nps_env.sh
source ./npu_presence.sh

flag=$HOME/photonic_MLIP/NPU_YIELD
if [ -s "$flag" ]; then
    echo "other users have priority on the NPS ($(cat "$flag")), not starting"
    exit 3
fi
others=$(npu_others)
if [ -n "$others" ]; then
    echo "other users on the NPS, not starting: $others"
    exit 3
fi
if ! .venv/bin/python -c "from qant_native_computing_toolkit import generic; generic.init_npu(0); generic.release_npu(0)" 2>/dev/null; then
    echo "NPU 0 is locked by another process, not starting"
    exit 3
fi
mine=$(pgrep -u "$USER" -af -- "(-m npubench\.bench\.|scripts/npu_)" || true)
if [ -n "$mine" ]; then
    echo "another NPU run of ours is active, not starting:"
    echo "$mine"
    exit 3
fi
mkdir -p "$HOME/photonic_MLIP/logs"
timeout "$1" .venv/bin/python "scripts/$2.py" "${@:3}"
