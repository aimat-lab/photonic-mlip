#!/usr/bin/env bash
# Driver check, part 3 (2026-12-08, driver 2.4.3): step times of the two photonic-nonlinearity runs of the paper
# (Supplementary Note 5), 5 min each with their settings: cluster_2L_hop1_npu_H_B6_baoab (part 2 timed the earlier
# student cluster_2L_pcp0) and cluster_final_npu_pathB6_baoab (one-layer student, network-only offload).
# Results under ~/photonic_MLIP/results/mlip/driver243; log ~/photonic_MLIP/logs/driver_check3_20261208.log.
# The queue itself was stopped while waiting; the two runs were started directly on 2026-12-09 with the same commands
# (log ~/photonic_MLIP/logs/driver_check3x_20261208.log).
cd "$(dirname "$(realpath "$0")")"
source ./npu_presence.sh
R=$HOME/photonic_MLIP/results/mlip/driver243
FLAG=$HOME/photonic_MLIP/NPU_YIELD
while pgrep -u "$USER" -f "scripts/npu_md[.]py|scripts/npu_static[.]py|scripts/peropyrene/(us_batched|invr_static)[.]py|bash run_nps[.]sh|npubench[.]bench" > /dev/null; do sleep 20; done

wait_free() {
    local said=0
    while [ -s "$FLAG" ] || [ -n "$(npu_others)" ]; do
        [ $said = 0 ] && echo "$(date '+%F %T') pausing for other users: $( [ -s "$FLAG" ] && cat "$FLAG" || npu_others | paste -sd ';')"
        said=1
        sleep 60
    done
    [ $said = 1 ] && echo "$(date '+%F %T') NPS free again"
    return 0
}
retry() {
    local rc
    while true; do
        wait_free
        "$@"; rc=$?
        [ $rc -ne 3 ] && return $rc
        sleep 60
    done
}
step() { echo; echo "$(date '+%F %T') ### $*"; }

step "MD 5 min, photonic nonlinearity B6, adopted two-layer cluster student (settings of cluster_2L_hop1_npu_H_B6_baoab)"
retry bash run_nps.sh 900 npu_md --model npu_inputs/cluster_2L_hop1.pt --start npu_inputs/hw21_T300_s12_every50.extxyz \
    --backend qant --path B6 --lin-gain auto --T 300 --integrator baoab --proj backend --seed 45 --minutes 5 \
    --name drv243_cluster_2L_hop1_H_B6_baoab --out "$R" 2>&1 | tail -4
step "MD 5 min, photonic nonlinearity B6, one-layer cluster student (settings of cluster_final_npu_pathB6_baoab)"
retry bash run_nps.sh 900 npu_md --model npu_inputs/cluster_final.pt --start npu_inputs/hw21_T300_s12_every50.extxyz \
    --backend qant --path B6 --lin-gain auto --T 300 --integrator baoab --proj host --seed 31 --minutes 5 \
    --name drv243_cluster_final_A_B6_baoab --out "$R" 2>&1 | tail -4

echo; echo "$(date '+%F %T') driver check 3 done"
