#!/usr/bin/env bash
# One long NPU MD trajectory as a chain of segments: each segment is a separate npu_md.py process that holds the NPU
# for at most <minutes> and then releases it; before each segment run_nps.sh checks that nobody else is using or
# waiting for the NPU, and the chain stops if so. Runs in the background; log in ~/photonic_MLIP/logs.
# Usage: bash npu_chain.sh <segments> <minutes> <run name> <npu_md.py args without --minutes/--name/--continue>
set -uo pipefail
cd "$(dirname "$(realpath "$0")")"
n=$1; min=$2; name=$3; shift 3
out=$HOME/photonic_MLIP/results/mlip
for k in $(seq 0 $((n - 1))); do
    if [ "$k" -eq 0 ]; then extra=(--name "$name" --out "$out"); else extra=(--continue "$out/$name" --out "$out"); fi
    echo "$(date '+%F %T') segment $k"
    bash run_nps.sh $((60 * min + 300)) npu_md "$@" --minutes "$min" "${extra[@]}"
    rc=$?
    if [ $rc -ne 0 ]; then echo "$(date '+%F %T') segment $k ended with code $rc; chain stopped"; exit $rc; fi
    grep -q '"status": "blow-up' "$out/$name/summary.json" && { echo "blow-up; chain stopped"; exit 4; }
    sleep 20  # leave the NPU free for a moment between segments
done
echo "$(date '+%F %T') chain done"
