#!/usr/bin/env bash
# One-off NPU static session 2 (2026-11-08): the 1/r students (P on host and on the NPU; the first try failed on stale
# device handles, fixed in invr_static.py) and the whitened two-layer cluster student of the tolerance check. No arguments.
cd "$(dirname "$(realpath "$0")")"
R=$HOME/photonic_MLIP/results/mlip
run() { echo "$(date '+%F %T') $*"; bash run_nps.sh 1500 "$@" || echo "$(date '+%F %T') FAILED ($?)"; sleep 5; }
run peropyrene/invr_static npu_inputs/perop_1L.pt npu_inputs/perop_2L.pt --frames npu_inputs/perop_test.npz \
    --backends qant --repeats 3 --proj host backend --json $R/invr_static_qant_$(date +%Y%m%d_%H%M).json
run npu_static --model npu_inputs/cluster_2L_sw0.5.pt --frames npu_inputs/hw21_T300_s12_every50.extxyz --backend qant \
    --paths A --repeats 3 --proj host --out $R
echo "$(date '+%F %T') done"
