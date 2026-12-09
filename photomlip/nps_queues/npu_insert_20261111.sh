#!/usr/bin/env bash
# NPU insert (2026-11-11), run in the pauses between the 15-min segments of npu_queue2_20261110.sh (that queue then
# finds the NPU locked and retries, as designed). NVE tests (no thermostat) for the heating in placement H:
#   1. the final 1/r student (two-layer, round 4), batched umbrella windows, H (P on the NPU) and A (P on the host),
#      ~15 min each: under the thermostat its H runs are 9-10 K hot, A runs not; injected errors of the same static
#      size heat 2.5x less, and the total-energy drift per molecule measures the hardware's heating power directly
#      (scripts/peropyrene/nve_drift_us.py);
#   2. three more 15-min segments of the argyrodite NVE run in H (nve_argy_backend), to tighten its drift.
# Other users first, as in the queues. No arguments; log in ~/photonic_MLIP/logs.
cd "$(dirname "$(realpath "$0")")"
R=$HOME/photonic_MLIP/results/mlip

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

for p in backend host; do
    out=$R/perop_nve_npu_2L_r4_$p
    [ -f $out/meta_00.json ] && continue
    gap_run 1200 peropyrene/us_batched --student npu_inputs/perop_2L_r4.pt --starts npu_inputs/perop_us_starts.extxyz \
        --backend qant --proj $p --lin-gain auto --friction 0 --eq-ps 0.05 --ps 1.4 --every-fs 5 --minutes 16 \
        --out $out || echo "$(date '+%F %T') exit $?"
done
for k in 1 2 3; do
    gap_run 1200 npu_md --model npu_inputs/argy_final.pt --start npu_inputs/argy_start_T900.extxyz --backend qant \
        --path A --lin-gain auto --T 900 --dt 1.0 --charge 0 --seed 1100 --proj backend --friction 0 --stride 10 \
        --minutes 15 --continue $R/nve_argy_backend --out $R || echo "$(date '+%F %T') exit $?"
done
echo "$(date '+%F %T') insert done"
