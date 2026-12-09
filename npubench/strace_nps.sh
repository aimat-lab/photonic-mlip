#!/usr/bin/env bash
# Run one bench module on the NPS under strace and a timeout, after the checks of run_nps.sh (nobody else's NPU-like
# process or login, guard flag empty, NPU lock free, no other run of ours). 2026-11-24.
# Usage: bash strace_nps.sh <timeout_seconds> <module> [bench args...]   e.g. bash strace_nps.sh 300 strace_switch
# Log: ~/photonic_MLIP/results/m2/strace_<module>_<stamp>.txt (clock_nanosleep and write syscalls, all threads).
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
source ./nps_env.sh
source ../photomlip/npu_presence.sh

busy=$(ps -eo user=,pid=,args= | awk -v me="$USER" '$1 != me && $1 != "root" {
    a = $0; sub(/^[^ ]+ +[^ ]+ +/, "", a); if (a ~ /python|qant_native|npubench|photomlip/) print }' || true)
if [ -n "$busy" ] || [ -n "$(npu_others)" ] || [ -s "$HOME/photonic_MLIP/NPU_YIELD" ]; then
    echo "NPU may be in use by other users, not starting"
    exit 3
fi
if ! .venv/bin/python -c "from qant_native_computing_toolkit import generic; generic.init_npu(0); generic.release_npu(0)" 2>/dev/null; then
    echo "NPU 0 is locked by another process, not starting"
    exit 3
fi
mine=$(pgrep -u "$USER" -af -- "(-m npubench\.bench\.|scripts/npu_|us_batched[.]py)" || true)
if [ -n "$mine" ]; then
    echo "another NPU run of ours is active, not starting:"
    echo "$mine"
    exit 3
fi
out="$HOME/photonic_MLIP/results/m2"
mkdir -p "$out"
log="$out/strace_$2_$(date +%Y%m%d_%H%M%S).txt"
timeout "$1" strace -f -tt -T -s 80 -e trace=clock_nanosleep,write -o "$log" .venv/bin/python -m "npubench.bench.$2" --out "$out" "${@:3}"
echo "strace log: $log"
