#!/usr/bin/env bash
# NPU queue 12 (2026-11-20): energy-drift (NVE) runs of the adopted cluster student npu_inputs/cluster_2L_hop1.pt
# (gpu_cluster runs/hop1_s3), repeating nve_cluster2L_host/backend of queue 2 (earlier student cluster_2L_pcp0.pt) with the
# same settings: friction 0, 15 min each, network-only offload (projection on the host) and full matrix offload.
# Shared-NPU rule of 2026-11-13 as in queue 11 (npu_guard.sh, NPU_YIELD; no new run starts while another user is present).
# No arguments; log in ~/photonic_MLIP/logs.
cd "$(dirname "$(realpath "$0")")"
source ./npu_presence.sh
R=$HOME/photonic_MLIP/results/mlip
FLAG=$HOME/photonic_MLIP/NPU_YIELD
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

nv=(--model npu_inputs/cluster_2L_hop1.pt --start npu_inputs/hw21_T300_s12_every50.extxyz --backend qant --path A
    --lin-gain auto --T 300 --friction 0 --stride 10 --seed 31 --minutes 15 --out "$R")
for p in host backend; do
    echo "$(date '+%F %T') NVE, projection on the $p"
    nps 1200 npu_md "${nv[@]}" --proj $p --name nve_cluster2L_hop1_$p || echo "$(date '+%F %T') NVE ($p) exit $?"
    sleep 30
done
echo "$(date '+%F %T') queue 12 done"
