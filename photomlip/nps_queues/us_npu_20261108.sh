#!/usr/bin/env bash
# One-off NPU session (2026-11-08): batched umbrella sampling of the 1/r reaction case on the NPU (scripts/peropyrene/
# us_batched.py; 24 windows, one NPU row per molecule; placement H: P, W, [W2, W2^T], W^T, P^T on the NPU), 15 ps per
# window at 500 K, in segments of 25 min through run_nps.sh (lock checks, timeout): one-layer student, then two-layer.
# No arguments.
cd "$(dirname "$(realpath "$0")")"
R=$HOME/photonic_MLIP/results/mlip
for m in perop_1L perop_2L; do
    out=$R/perop_usb_npu_$m
    for seg in $(seq 1 14); do
        [ -f $out/DONE ] && break
        [ -f $out/FAILED ] && { echo "$(date '+%F %T') $m failed: $(cat $out/FAILED)"; break; }
        echo "$(date '+%F %T') $m segment $seg"
        bash run_nps.sh 1800 peropyrene/us_batched --student npu_inputs/$m.pt --starts npu_inputs/perop_us_starts.extxyz \
            --backend qant --proj backend --ps 15 --minutes 25 --out $out || { echo "$(date '+%F %T') exit $?"; sleep 60; }
        sleep 5
    done
done
echo "$(date '+%F %T') done"
