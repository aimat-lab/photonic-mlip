#!/usr/bin/env bash
# NPU insert 4 (2026-11-13), in the pauses between the queues' 15-min segments (as inserts 1-3). The 1/r two-layer
# student (round 4) in full matrix offload with the short-pair digital split at 3.0 A (rows of P^T and columns of P of
# the 180 pairs with mean distance < 3.0 A on the CPU; static test insert 3: added force error 58.7 -> 25.8 meV/A):
#   1. energy-drift test without thermostat, 16 min, as perop_nve_npu_2L_r4_backend (+11.9 K equivalent before);
#   2. umbrella sampling with gain correction, 15 ps per window (own BAOAB), as perop_usb_npu_perop_2L_r4_gc
#      (+9.8 K and free energies within statistics before); resumes segment by segment until DONE.
# Other users first. No arguments; log in ~/photonic_MLIP/logs.
cd "$(dirname "$(realpath "$0")")"
R=$HOME/photonic_MLIP/results/mlip
sp=(--student npu_inputs/perop_2L_r4.pt --starts npu_inputs/perop_us_starts.extxyz --backend qant --proj backend
    --lin-gain auto --pt-near 3.0 --p-near 3.0)

others() {  # other users' NPU-like processes (as run_nps.sh)
    ps -eo user=,pid=,args= | awk -v me="$USER" '$1 != me && $1 != "root" {
        a = $0; sub(/^[^ ]+ +[^ ]+ +/, "", a)
        if (a !~ /^[^ ]*\/\.vscode-server\// && a ~ /python|qant_native|npubench|photomlip/) print }'
}
wait_free() {
    local n=0
    [ -z "$(others)" ] && return 0
    echo "$(date '+%F %T') NPS in use by another user, waiting"
    while [ $n -lt 10 ]; do
        if [ -z "$(others)" ]; then n=$((n + 1)); else n=0; fi
        sleep 60
    done
    echo "$(date '+%F %T') free again"
}
gap_run() {  # run_nps.sh in the next pause between our chain's segments; retry if the NPU was taken (exit 3)
    local rc
    while true; do
        while pgrep -u "$USER" -f "scripts/npu_md[.]py" > /dev/null; do sleep 2; done
        wait_free
        echo "$(date '+%F %T') $*"
        bash run_nps.sh "$@"; rc=$?
        [ $rc -ne 3 ] && return $rc
        sleep 20
    done
}
out=$R/perop_nve_npu_2L_r4_split3
[ -f $out/meta_00.json ] || gap_run 1200 peropyrene/us_batched "${sp[@]}" --friction 0 --eq-ps 0.05 --ps 1.4     --every-fs 5 --minutes 16 --out $out || echo "$(date '+%F %T') exit $?"
out=$R/perop_usb_npu_perop_2L_r4_gc_split3
for seg in $(seq 1 30); do
    [ -f $out/DONE ] && break
    [ -f $out/FAILED ] && { echo "$(date '+%F %T') failed: $(cat $out/FAILED)"; break; }
    echo "$(date '+%F %T') umbrella segment $seg"
    gap_run 1200 peropyrene/us_batched "${sp[@]}" --ps 15 --minutes 15 --out $out || echo "$(date '+%F %T') exit $?"
    sleep 30
done
echo "$(date '+%F %T') insert 4 done"
