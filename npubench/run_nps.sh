#!/usr/bin/env bash
# Run one bench module on the NPS under a timeout, after checking that nobody else is using the NPU.
# Usage: bash run_nps.sh <timeout_seconds> <module> [bench args...]   e.g. bash run_nps.sh 600 b1_linear
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
source ./nps_env.sh

# Other users' programs that look like NPU work (match the command, not the user name).
busy=$(ps -eo user=,pid=,args= | awk -v me="$USER" '$1 != me && $1 != "root" {
    a = $0; sub(/^[^ ]+ +[^ ]+ +/, "", a); if (a ~ /python|qant_native|npubench/) print }' || true)
others=$(who | awk -v me="$USER" '$1 != me' || true)
if [ -n "$others" ]; then
    echo "note: other users are logged in:"
    echo "$others"
fi
if [ -n "$busy" ]; then
    echo "NPU may be in use by other users, not starting:"
    echo "$busy"
    exit 3
fi
# The driver gives a process an exclusive lock on the NPU; a second process fails at once with "NPU already locked"
# (no queue). Probe it directly: initialising and releasing takes ~0.5 s and does not trigger a calibration.
if ! .venv/bin/python -c "from qant_native_computing_toolkit import generic; generic.init_npu(0); generic.release_npu(0)" 2>/dev/null; then
    echo "NPU 0 is locked by another process, not starting"
    exit 3
fi
mine=$(pgrep -u "$USER" -af -- "-m npubench\.bench\." || true)
if [ -n "$mine" ]; then
    echo "another npubench run is active, not starting:"
    echo "$mine"
    exit 3
fi

timeout "$1" .venv/bin/python -m "npubench.bench.$2" --out "$HOME/photonic_MLIP/results/m2" "${@:3}"
