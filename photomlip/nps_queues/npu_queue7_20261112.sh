#!/usr/bin/env bash
# NPU queue 7 (2026-11-12), behind npu_queue6_20261112.sh. Same rules for the shared NPS (helpers as in queue 6): wait
# while another user's NPU-like process runs (an idle VS Code server does not count), retry on exit 3, 15-min segments.
# User rule 2026-11-12: all MD with Langevin BAOAB (ASE's Langevin with fixcm biases T and heats light atoms), so the
# paper's cluster NPU runs are redone: 4 x 8 h of the two-layer student in H (seeds 41-44; the ASE runs long1-4 are
# obsolete), then a second 8 h argyrodite run in H at 600 and 900 K (seed 1102). Gain correction (--lin-gain auto).
# No arguments; log in ~/photonic_MLIP/logs.
cd "$(dirname "$(realpath "$0")")"
R=$HOME/photonic_MLIP/results/mlip
while pgrep -u "$USER" -f "bash npu_queue6_20261112[.]sh" > /dev/null; do sleep 60; done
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

cl=(--model npu_inputs/cluster_2L_pcp0.pt --start npu_inputs/hw21_T300_s12_every50.extxyz --backend qant --path A
    --lin-gain auto --T 300 --integrator baoab --proj backend)
for s in 41 42 43 44; do
    chain 32 cluster_2L_pcp0_npu_H_baoab_s$s "${cl[@]}" --seed $s
done
for T in 600 900; do
    chain 32 argy_final_npu_H_T${T}_baoab_s2 --model npu_inputs/argy_final.pt --start npu_inputs/argy_start_T$T.extxyz         --backend qant --path A --lin-gain auto --T $T --dt 1.0 --charge 0 --stride 50 --integrator baoab --proj backend         --seed 1102
done
echo "$(date '+%F %T') queue 7 done"
