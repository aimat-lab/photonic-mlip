#!/usr/bin/env bash
# One-off NPU session (2026-11-08), queued behind us_npu_20261108.sh and us_npu2_20261108.sh: the NPU's common linear
# gain (about -0.4 % per product) corrected on the host (--lin-gain auto: measured at the start, photomlip.engine).
# In the uncorrected placement-H umbrella run of the one-layer 1/r student, the ring-closure profile came out steeper;
# the emulator reproduces the mean-force error behind it from the gain alone. Here: the static error with the
# correction (1/r students in A and H; cluster students), then the batched umbrella sampling in H, one-layer, then
# two-layer. Each run goes through run_nps.sh (lock checks, timeout). No arguments.
cd "$(dirname "$(realpath "$0")")"
R=$HOME/photonic_MLIP/results/mlip
while pgrep -u "$USER" -f "bash us_npu2?_20261108[.]sh" > /dev/null; do sleep 60; done
run() { echo "$(date '+%F %T') $*"; bash run_nps.sh 1500 "$@" || echo "$(date '+%F %T') FAILED ($?)"; sleep 5; }
run peropyrene/invr_static npu_inputs/perop_1L.pt npu_inputs/perop_2L.pt --frames npu_inputs/perop_test.npz \
    --backends qant --repeats 3 --proj host backend --lin-gain auto --json $R/invr_static_qant_gc_$(date +%Y%m%d_%H%M).json
fr=npu_inputs/hw21_T300_s12_every50.extxyz
run npu_static --model npu_inputs/cluster_final.pt --frames $fr --backend qant --paths A --repeats 3 --proj host \
    --lin-gain auto --out $R
for m in cluster_2L_pcp0 cluster_1L_raw; do
    run npu_static --model npu_inputs/$m.pt --frames $fr --backend qant --paths A --repeats 3 --proj backend \
        --lin-gain auto --out $R
done
for m in perop_1L perop_2L; do
    out=$R/perop_usb_npu_${m}_gc
    for seg in $(seq 1 14); do
        [ -f $out/DONE ] && break
        [ -f $out/FAILED ] && { echo "$(date '+%F %T') $m failed: $(cat $out/FAILED)"; break; }
        echo "$(date '+%F %T') $m gain-corrected segment $seg"
        bash run_nps.sh 1800 peropyrene/us_batched --student npu_inputs/$m.pt --starts npu_inputs/perop_us_starts.extxyz \
            --backend qant --proj backend --lin-gain auto --ps 15 --minutes 25 --out $out \
            || { echo "$(date '+%F %T') exit $?"; sleep 60; }
        sleep 5
    done
done
echo "$(date '+%F %T') done"
