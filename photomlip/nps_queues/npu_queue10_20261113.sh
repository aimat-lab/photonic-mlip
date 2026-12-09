#!/usr/bin/env bash
# NPU queue 10 (2026-11-13), replaces npu_queue9_20261113.sh. Shared-NPU rule of 2026-11-13: npu_guard.sh raises
# ~/photonic_MLIP/NPU_YIELD while another user runs a program or is logged in (idle connections older than 4 h are
# ignored; npu_presence.sh) or on a reserved day; a running segment then ends within one step (state saved) and no new
# segment starts until 10 min after they have gone. Each run is complete after 8 h of NPU time (sum of its segments'
# wall time), however often it was interrupted. 15-min segments. Device faults (a failed call or non-finite result) are
# repeated by the qant backend and counted in each segment's device_faults; runs that ended in a blow-up are skipped.
# Runs, all Langevin BAOAB with gain correction:
#   1. cluster two-layer student, full matrix offload, seeds 44 (resumed) and 43 (resumed from step 10260, see its
#      rollback.json; seeds 41 and 42 done);
#   2. argyrodite final student, full matrix offload, 600 K (resumed) and 900 K, seed 1102;
#   3. photonic cosine, phase-averaged (six copies): the old one-layer cluster student (descriptor projection on the
#      CPU, seed 31) and the two-layer student with full offload (seed 45), for the SI.
# No arguments; log in ~/photonic_MLIP/logs.
cd "$(dirname "$(realpath "$0")")"
source ./npu_presence.sh
R=$HOME/photonic_MLIP/results/mlip
FLAG=$HOME/photonic_MLIP/NPU_YIELD
NPU_S=28800  # 8 h of NPU time per run
# start once the stopped queue's last segment has finished
while pgrep -u "$USER" -f "scripts/npu_md[.]py|scripts/peropyrene/us_batched[.]py|bash run_nps[.]sh|bash npu_queue9_20261113[.]sh" > /dev/null; do sleep 20; done
sleep 10

wait_free() {  # while other users have priority (guard flag, or present right now)
    local said=0
    while [ -s "$FLAG" ] || [ -n "$(npu_others)" ]; do
        [ $said = 0 ] && echo "$(date '+%F %T') pausing for other users: $( [ -s "$FLAG" ] && cat "$FLAG" || npu_others | paste -sd ';')"
        said=1
        sleep 60
    done
    [ $said = 1 ] && echo "$(date '+%F %T') NPS free again"
    return 0
}
nps() {  # nps <timeout_s> <script> [args]: run_nps.sh, waiting and retrying while it cannot start (exit 3)
    local rc
    while true; do
        wait_free
        bash run_nps.sh "$@"; rc=$?
        [ $rc -ne 3 ] && return $rc
        sleep 60
    done
}
nwall() { python3 -c "import json, sys; print(int(json.load(open(sys.argv[1])).get('wall_s', 0)))" "$R/$1/summary.json" \
              2>/dev/null || echo 0; }
chain() {  # chain <run name> <npu_md args without --minutes/--name/--continue/--out>: until NPU_S of NPU time
    local name=$1 fails=0 rc extra
    shift
    grep -q '"status": "blow-up' "$R/$name/summary.json" 2>/dev/null && { echo "$name: ended in a blow-up earlier, skipped"; return 4; }
    while [ "$(nwall $name)" -lt "$NPU_S" ]; do
        if [ -f "$R/$name/summary.json" ]; then extra=(--continue "$R/$name" --out "$R"); else extra=(--name "$name" --out "$R"); fi
        echo "$(date '+%F %T') $name: $(( $(nwall $name) / 60 )) of $((NPU_S / 60)) min"
        nps 1200 npu_md "$@" --minutes 15 "${extra[@]}"; rc=$?
        if [ $rc -ne 0 ]; then
            fails=$((fails + 1)); echo "$(date '+%F %T') $name: exit $rc"
            [ $fails -ge 2 ] && { echo "$(date '+%F %T') $name stopped"; return $rc; }
        fi
        grep -q '"status": "blow-up' "$R/$name/summary.json" 2>/dev/null && { echo "$name: blow-up, stopped"; return 4; }
        sleep 30  # leave the NPU free for a moment between segments
    done
    echo "$(date '+%F %T') $name done ($(( $(nwall $name) / 60 )) min of NPU time)"
}

cl=(--model npu_inputs/cluster_2L_pcp0.pt --start npu_inputs/hw21_T300_s12_every50.extxyz --backend qant --path A
    --lin-gain auto --T 300 --integrator baoab --proj backend)
for s in 44 43; do
    chain cluster_2L_pcp0_npu_H_baoab_s$s "${cl[@]}" --seed $s
done
for T in 600 900; do
    chain argy_final_npu_H_T${T}_baoab_s2 --model npu_inputs/argy_final.pt --start npu_inputs/argy_start_T$T.extxyz \
        --backend qant --path A --lin-gain auto --T $T --dt 1.0 --charge 0 --stride 50 --integrator baoab \
        --proj backend --seed 1102
done
b6=(--start npu_inputs/hw21_T300_s12_every50.extxyz --backend qant --path B6 --lin-gain auto --T 300 --integrator baoab)
chain cluster_final_npu_pathB6_baoab --model npu_inputs/cluster_final.pt "${b6[@]}" --proj host --seed 31
chain cluster_2L_pcp0_npu_H_B6_baoab --model npu_inputs/cluster_2L_pcp0.pt "${b6[@]}" --proj backend --seed 45
echo "$(date '+%F %T') queue 10 done"
