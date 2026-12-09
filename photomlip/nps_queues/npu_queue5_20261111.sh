#!/usr/bin/env bash
# NPU queue 5 (2026-11-11), replaces npu_queue4_20261111.sh (stopped during argy_final_npu_A_T600; chains resume with
# --continue), which replaced the rest of queues 2 and 3. Same rules for the shared NPS:
# wait while another user's NPU-like process runs (an idle VS Code server does not count), retry on exit 3, 15-min
# segments. Argyrodite first: in H the Li run 15-25 K hot under the thermostat (framework normal, D_Li and RDF within
# noise), which neither the NVE drift (<= 1.2 K) nor injected errors of the NPU's size explain. Runs:
#   1. 8 h at 600 K in placement A (P, P^T on the host; same start and seed as the H run): is it the projection?
#   2. 8 h at 600 K in H with ASE's LangevinBAOAB (seed 1101) instead of ASE's Langevin (Vanden-Eijnden-Ciccotti,
#      fixcm): the 1/r runs (own BAOAB) heat only as much as their NVE drift predicts, and the digital Li offset
#      (+3.5 %) does not depend on dt (0.5 fs: 617 K), so the integrator is the suspect;
#   3. the cluster chains long3 (resumed) and long4 (hop rate).
# Gain correction (--lin-gain auto) everywhere. No arguments; log in ~/photonic_MLIP/logs.
cd "$(dirname "$(realpath "$0")")"
R=$HOME/photonic_MLIP/results/mlip
# start once the stopped queues' last segment has finished
while pgrep -u "$USER" -f "scripts/npu_md[.]py|bash run_nps[.]sh|bash npu_(queue2_20261110|queue3_20261111|queue4_20261111|insert2_20261111)[.]sh" > /dev/null; do sleep 20; done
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

ar6=(--model npu_inputs/argy_final.pt --start npu_inputs/argy_start_T600.extxyz --backend qant --path A --lin-gain auto
     --T 600 --charge 0)
cl=(--model npu_inputs/cluster_2L_pcp0.pt --start npu_inputs/hw21_T300_s12_every50.extxyz --backend qant --path A
    --lin-gain auto --T 300)
ar9=(--model npu_inputs/argy_final.pt --start npu_inputs/argy_start_T900.extxyz --backend qant --path A --lin-gain auto
     --T 900 --dt 1.0 --charge 0 --seed 1100)
chain 32 argy_final_npu_A_T600 "${ar6[@]}" --dt 1.0 --stride 50 --proj host --seed 1100
chain 32 argy_final_npu_H_T600_baoab "${ar6[@]}" --dt 1.0 --stride 50 --proj backend --seed 1101 --integrator baoab
chain 32 cluster_2L_pcp0_npu_H_long3 "${cl[@]}" --proj backend --seed 33
chain 32 cluster_2L_pcp0_npu_H_long4 "${cl[@]}" --proj backend --seed 34
echo "$(date '+%F %T') queue 5 done"
