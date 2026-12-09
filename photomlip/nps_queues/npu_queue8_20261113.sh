#!/usr/bin/env bash
# NPU queue 8 (2026-11-13), behind npu_queue7_20261112.sh. Same rules for the shared NPS (helpers as in queue 7). The
# on-chip cosine (path B6: six phase-shifted tcos copies per cosine) with Langevin BAOAB, for the SI (user 2026-11-13):
#   1. the old one-layer cluster student (cluster_final.pt, P on the host) as in the 2026-11-03 run (seed 31), now with
#      BAOAB and the linear gain correction;
#   2. the two-layer cluster student in full H: P, W1, W2 and their transposes on the NPU and both layers' cosines and
#      sines from the tcos (seed 45; photomlip.engine since 2026-11-13).
# No arguments; log in ~/photonic_MLIP/logs.
cd "$(dirname "$(realpath "$0")")"
R=$HOME/photonic_MLIP/results/mlip
while pgrep -u "$USER" -f "bash npu_queue7_20261112[.]sh" > /dev/null; do sleep 60; done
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

cl=(--start npu_inputs/hw21_T300_s12_every50.extxyz --backend qant --path B6 --lin-gain auto --T 300 --integrator baoab)
chain 32 cluster_final_npu_pathB6_baoab --model npu_inputs/cluster_final.pt "${cl[@]}" --proj host --seed 31
chain 32 cluster_2L_pcp0_npu_H_B6_baoab --model npu_inputs/cluster_2L_pcp0.pt "${cl[@]}" --proj backend --seed 45
echo "$(date '+%F %T') queue 8 done"
