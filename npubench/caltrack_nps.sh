#!/usr/bin/env bash
# Calibration tracking on the NPS (B4 with a tcos Fourier fit every 5 s).
#   run1: one 28-min process, started after the NPU has been idle (tests start-of-process and after-idle effects)
#   run2: six 4.4-min processes back to back, ~28 min (6 process starts, 2 calibration states each)
# Usage: bash caltrack_nps.sh run1|run2
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
out="$HOME/photonic_MLIP/results/m2/caltrack/$1_$(date +%Y%m%d_%H%M%S)"
export B4_INTERVAL=5
case "$1" in
    run1) B4_MINUTES=28 bash run_nps.sh 1800 b4_drift --out "$out" ;;
    run2) for i in 1 2 3 4 5 6; do B4_MINUTES=4.4 bash run_nps.sh 330 b4_drift --out "$out"; done ;;
    *) echo "usage: $0 run1|run2"; exit 2 ;;
esac
echo "results in $out"
