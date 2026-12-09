#!/usr/bin/env bash
# NPU queue (2026-11-09). The NPS is shared now: another user benchmarked on the NPU at 13:09 and the first chain of the
# two-layer cluster student stopped after segment 0 (run_nps.sh refuses to start while another user's process runs).
# So when another user's NPU-like process is there (the same test as run_nps.sh), every run here first waits until none
# has been seen for 10 minutes, and a refusal by run_nps.sh (exit 3) means wait and retry, not stop. An idle editor
# connection (VS Code server) does not count. Chains run 15-min segments (so another user waits at most ~15 min), with
# a pause between them, and resume an existing run directory.
# Everything with the common linear gain corrected on the host (--lin-gain auto) and P, P^T on the NPU (placement H)
# unless noted. In order:
#   1. the first 8 h chain of the two-layer cluster student in H, resumed (cluster_2L_pcp0_npu_H_long1: one 30-min
#      segment done, 31 x 15 min to go);
#   2. argyrodite final student: static error on 50 held-out frames, placement A (host P) and H, H also uncorrected;
#   3. round-4 1/r students (2.5x the data): static error (A and H), then batched umbrella sampling in H, 2L then 1L;
#   4. the second 8 h chain of the cluster student (seed 32);
#   5. argyrodite MD in H, 8 h at 900 K, then 8 h at 600 K (dt 1 fs, as the digital and teacher references).
# No arguments; log in ~/photonic_MLIP/logs.
cd "$(dirname "$(realpath "$0")")"
R=$HOME/photonic_MLIP/results/mlip

others() {  # other users' NPU-like processes (as run_nps.sh)
    ps -eo user=,pid=,args= | awk -v me="$USER" '$1 != me && $1 != "root" {
        a = $0; sub(/^[^ ]+ +[^ ]+ +/, "", a)
        if (a !~ /^[^ ]*\/\.vscode-server\// && a ~ /python|qant_native|npubench|photomlip/) print }'
}
wait_free() {  # at once if nobody else is there, else until 10 consecutive free minutes
    local n=0
    [ -z "$(others)" ] && return 0
    echo "$(date '+%F %T') NPS in use by another user, waiting"
    while [ $n -lt 10 ]; do
        if [ -z "$(others)" ]; then n=$((n + 1)); else n=0; fi
        sleep 60
    done
    echo "$(date '+%F %T') free again"
}
nps() {  # nps <timeout_s> <script> [args]: run_nps.sh, waiting and retrying while the NPU is busy (exit 3)
    local rc
    while true; do
        wait_free
        bash run_nps.sh "$@"; rc=$?
        [ $rc -ne 3 ] && return $rc
        sleep 300
    done
}
run() { echo "$(date '+%F %T') $*"; nps 1500 "$@" || echo "$(date '+%F %T') FAILED ($?)"; sleep 30; }
nseg() { python3 -c "import json, sys; print(len(json.load(open(sys.argv[1]))['segments']))" "$R/$1/summary.json" \
             2>/dev/null || echo 0; }
chain() {  # chain <segments> <run name> <npu_md args without --minutes/--name/--continue/--out>
    local n=$1 name=$2 fails=0 rc extra
    shift 2
    while [ "$(nseg $name)" -lt "$n" ]; do
        if [ -f "$R/$name/summary.json" ]; then extra=(--continue "$R/$name" --out "$R"); else extra=(--name "$name" --out "$R"); fi
        echo "$(date '+%F %T') $name segment $(nseg $name)"
        nps 1200 npu_md "$@" --minutes 15 "${extra[@]}"; rc=$?
        if [ $rc -ne 0 ]; then
            fails=$((fails + 1)); echo "$(date '+%F %T') $name: exit $rc"
            [ $fails -ge 2 ] && { echo "$(date '+%F %T') $name stopped"; return $rc; }
        fi
        grep -q '"status": "blow-up' "$R/$name/summary.json" 2>/dev/null && { echo "$name: blow-up, stopped"; return 4; }
        sleep 30  # leave the NPU free for a moment between segments
    done
    echo "$(date '+%F %T') $name done ($(nseg $name) segments)"
}

cl=(--model npu_inputs/cluster_2L_pcp0.pt --start npu_inputs/hw21_T300_s12_every50.extxyz --backend qant --path A
    --proj backend --lin-gain auto --T 300)
chain 32 cluster_2L_pcp0_npu_H_long1 "${cl[@]}" --seed 31

af=npu_inputs/argy_holdout_s91_every20.extxyz
run npu_static --model npu_inputs/argy_final.pt --frames $af --backend qant --paths A --repeats 3 --proj host \
    --lin-gain auto --out $R
run npu_static --model npu_inputs/argy_final.pt --frames $af --backend qant --paths A --repeats 3 --proj backend \
    --lin-gain auto --out $R
run npu_static --model npu_inputs/argy_final.pt --frames $af --backend qant --paths A --repeats 3 --proj backend \
    --out $R

run peropyrene/invr_static npu_inputs/perop_1L_r4.pt npu_inputs/perop_2L_r4.pt --frames npu_inputs/perop_test.npz \
    --backends qant --repeats 3 --proj host backend --lin-gain auto --json $R/invr_static_qant_gc_r4_$(date +%Y%m%d_%H%M).json
for m in perop_2L_r4 perop_1L_r4; do
    out=$R/perop_usb_npu_${m}_gc
    for seg in $(seq 1 30); do
        [ -f $out/DONE ] && break
        [ -f $out/FAILED ] && { echo "$(date '+%F %T') $m failed: $(cat $out/FAILED)"; break; }
        echo "$(date '+%F %T') $m gain-corrected segment $seg"
        nps 1200 peropyrene/us_batched --student npu_inputs/$m.pt --starts npu_inputs/perop_us_starts.extxyz \
            --backend qant --proj backend --lin-gain auto --ps 15 --minutes 15 --out $out \
            || { echo "$(date '+%F %T') exit $?"; sleep 60; }
        sleep 30
    done
done

chain 32 cluster_2L_pcp0_npu_H_long2 "${cl[@]}" --seed 32

for T in 900 600; do
    chain 32 argy_final_npu_H_T$T --model npu_inputs/argy_final.pt --start npu_inputs/argy_start_T$T.extxyz \
        --backend qant --path A --proj backend --lin-gain auto --T $T --dt 1.0 --stride 50 --charge 0 --seed 1100
done
echo "$(date '+%F %T') queue done"
