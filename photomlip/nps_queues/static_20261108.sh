#!/usr/bin/env bash
# One-off NPU static session (2026-11-08): cluster students in placement A (P on the host) and H (P on the NPU),
# then the 1/r students. Each run goes through run_nps.sh (lock checks, timeout). No arguments.
cd "$(dirname "$(realpath "$0")")"
R=$HOME/photonic_MLIP/results/mlip
fr=npu_inputs/hw21_T300_s12_every50.extxyz
run() { echo "$(date '+%F %T') $*"; bash run_nps.sh 1500 "$@" || echo "$(date '+%F %T') FAILED ($?)"; sleep 5; }
run npu_static --model npu_inputs/cluster_final.pt --frames $fr --backend qant --paths A --repeats 3 --proj host --out $R
run npu_static --model npu_inputs/cluster_final.pt --frames $fr --backend qant --paths A --repeats 3 --proj backend --out $R
run npu_static --model npu_inputs/cluster_2L_sw0.5.pt --frames $fr --backend qant --paths A --repeats 3 --proj host --out $R
for m in cluster_2L_pcp0 cluster_1L_raw; do
    for p in host backend; do
        paths=A; [ $m = cluster_1L_raw ] && paths="A B6"
        run npu_static --model npu_inputs/$m.pt --frames $fr --backend qant --paths $paths --repeats 3 --proj $p --out $R
    done
done
run peropyrene/invr_static npu_inputs/perop_1L.pt npu_inputs/perop_2L.pt --frames npu_inputs/perop_test.npz \
    --backends qant --repeats 3 --proj host backend --json $R/invr_static_qant_$(date +%Y%m%d_%H%M).json
echo "$(date '+%F %T') done"
