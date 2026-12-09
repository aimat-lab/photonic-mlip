#!/usr/bin/env bash
# NPU queue 11 (2026-11-17): the cluster runs of the paper repeated with the adopted cluster student
# npu_inputs/cluster_2L_hop1.pt (gpu_cluster runs/hop1_s3: all committee rounds plus the targeted hop round; proton hops
# 1.20 per ps against 1.15 for the teacher, the earlier student cluster_2L_pcp0 1.51). Same settings as queues 8-10.
# Shared-NPU rule of 2026-11-13: npu_guard.sh raises ~/photonic_MLIP/NPU_YIELD while another user runs a program or is
# logged in (idle connections older than 4 h are ignored; npu_presence.sh) or on a reserved day; a running segment then
# ends within one step (state saved) and no new segment starts until 10 min after they have gone. Each MD run is
# complete after 8 h of NPU time (sum of its segments' wall time), however often it was interrupted. 15-min segments.
# Device faults are repeated by the qant backend and counted in each segment's device_faults; runs that ended in a
# blow-up are skipped.
#   1. static error on the held-out frames (3 repeats each): network-only offload (projection on the host), full matrix
#      offload with gain correction (path A), and full offload with paths A, B and B6 (photonic cosine, SI);
#   2. Langevin BAOAB MD, full matrix offload with gain correction, 300 K, seeds 41-44;
#   3. photonic cosine, phase-averaged (six copies), full offload, seed 45, for the SI.
# No arguments; log in ~/photonic_MLIP/logs.
cd "$(dirname "$(realpath "$0")")"
source ./npu_presence.sh
R=$HOME/photonic_MLIP/results/mlip
FLAG=$HOME/photonic_MLIP/NPU_YIELD
NPU_S=28800  # 8 h of NPU time per run
# start once no other NPU run of ours is active
while pgrep -u "$USER" -f "scripts/npu_md[.]py|scripts/npu_static[.]py|scripts/peropyrene/us_batched[.]py|bash run_nps[.]sh" > /dev/null; do sleep 20; done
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

M=npu_inputs/cluster_2L_hop1.pt
FR=npu_inputs/hw21_T300_s12_every50.extxyz
st=(--model $M --frames $FR --backend qant --repeats 3 --out "$R")
echo "$(date '+%F %T') static: network-only offload"
nps 1800 npu_static "${st[@]}" --paths A --proj host || echo "$(date '+%F %T') static (host) exit $?"
sleep 30
echo "$(date '+%F %T') static: full matrix offload, gain correction"
nps 1800 npu_static "${st[@]}" --paths A --proj backend --lin-gain auto || echo "$(date '+%F %T') static (backend) exit $?"
sleep 30
echo "$(date '+%F %T') static: full matrix offload, paths A, B, B6"
nps 1800 npu_static "${st[@]}" --paths A B B6 --proj backend --lin-gain auto || echo "$(date '+%F %T') static (A B B6) exit $?"
sleep 30

cl=(--model $M --start $FR --backend qant --path A --lin-gain auto --T 300 --integrator baoab --proj backend)
for s in 41 42 43 44; do
    chain cluster_2L_hop1_npu_H_baoab_s$s "${cl[@]}" --seed $s
done
chain cluster_2L_hop1_npu_H_B6_baoab --model $M --start $FR --backend qant --path B6 --lin-gain auto --T 300 \
    --integrator baoab --proj backend --seed 45
echo "$(date '+%F %T') queue 11 done"
