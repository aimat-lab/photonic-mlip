#!/usr/bin/env bash
# One-off NPU session (2026-11-08), queued behind us_npu_20261108.sh: the one-layer 1/r student's batched umbrella
# sampling in placement A (P and P^T exact on the host, W and W^T on the NPU), to compare with placement H: the static
# test puts most of the NPU's systematic error of H into P^T, and fixed errors of that size shift the torsion profile.
# No arguments.
cd "$(dirname "$(realpath "$0")")"
R=$HOME/photonic_MLIP/results/mlip
while pgrep -u "$USER" -f "bash us_npu_20261108[.]sh" > /dev/null; do sleep 60; done
out=$R/perop_usb_npu_perop_1L_projhost
for seg in $(seq 1 10); do
    [ -f $out/DONE ] && break
    [ -f $out/FAILED ] && { echo "$(date '+%F %T') failed: $(cat $out/FAILED)"; break; }
    echo "$(date '+%F %T') perop_1L projhost segment $seg"
    bash run_nps.sh 1800 peropyrene/us_batched --student npu_inputs/perop_1L.pt --starts npu_inputs/perop_us_starts.extxyz \
        --backend qant --proj host --ps 15 --minutes 25 --out $out || { echo "$(date '+%F %T') exit $?"; sleep 60; }
    sleep 5
done
echo "$(date '+%F %T') done"
