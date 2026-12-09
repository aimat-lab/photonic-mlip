#!/usr/bin/env bash
# NPU queue 2 (2026-11-10), behind npu_queue_20261109.sh. Same rules for the shared NPS (helpers copied from queue 1):
# wait while another user's NPU-like process runs (an idle VS Code server does not count), retry on exit 3, 15-min
# segments. Runs:
#   1. NVE tests (no thermostat, 15 min each), argyrodite and cluster 2L, placement A (P, P^T on the host) and H
#      (P, P^T on the NPU): in H the NPU runs come out 1-2 % hot under the thermostat (argyrodite 900 K: ~928 vs
#      912.6 K digital; 1/r 504-509 vs 497.7 K; in A no excess), so the total-energy drift shows whether the hardware
#      error makes the forces non-conservative, and how much of it comes from the projection;
#   2. two more 8 h chains of the two-layer cluster student in H (seeds 33, 34): the hop rate of the first two runs is
#      1.7 sigma low, driven by one run;
#   3. 8 h of argyrodite at 900 K in placement A (same start and seed as the H run), for the heating comparison.
# Gain correction (--lin-gain auto) everywhere. No arguments; log in ~/photonic_MLIP/logs.
cd "$(dirname "$(realpath "$0")")"
R=$HOME/photonic_MLIP/results/mlip
while pgrep -u "$USER" -f "bash npu_queue_20261109[.]sh" > /dev/null; do sleep 60; done
sleep 30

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


ar=(--model npu_inputs/argy_final.pt --start npu_inputs/argy_start_T900.extxyz --backend qant --path A --lin-gain auto
    --T 900 --dt 1.0 --charge 0 --seed 1100)
cl=(--model npu_inputs/cluster_2L_pcp0.pt --start npu_inputs/hw21_T300_s12_every50.extxyz --backend qant --path A
    --lin-gain auto --T 300)
for p in backend host; do
    [ -f $R/nve_argy_$p/summary.json ] || run npu_md "${ar[@]}" --proj $p --friction 0 --stride 10 --minutes 15 \
        --name nve_argy_$p --out $R
    [ -f $R/nve_cluster2L_$p/summary.json ] || run npu_md "${cl[@]}" --proj $p --friction 0 --stride 10 --seed 31 \
        --minutes 15 --name nve_cluster2L_$p --out $R
done

chain 32 cluster_2L_pcp0_npu_H_long3 "${cl[@]}" --proj backend --seed 33
chain 32 cluster_2L_pcp0_npu_H_long4 "${cl[@]}" --proj backend --seed 34
chain 32 argy_final_npu_A_T900 "${ar[@]}" --proj host --stride 50
echo "$(date '+%F %T') queue 2 done"
