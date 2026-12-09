#!/usr/bin/env bash
# Driver check, part 2 (2026-12-08, driver 2.4.3): starts after driver_check_20261208.sh. Covers the paper numbers that
# part 1 does not: the photonic nonlinearity (static paths B and B6 as e2_static_qant_projbe_20261117_162510, 10-min MD
# as cluster_2L_pcp0_npu_H_B6_baoab; these runs alternate products and nonlinearity calls) and the one-layer student
# with network-only offload behind the energy statement (5 min, settings of cluster_final_npu_long, BAOAB).
# Results under ~/photonic_MLIP/results/mlip/driver243; log ~/photonic_MLIP/logs/driver_check2_20261208.log.
cd "$(dirname "$(realpath "$0")")"
source ./npu_presence.sh
R=$HOME/photonic_MLIP/results/mlip/driver243
FLAG=$HOME/photonic_MLIP/NPU_YIELD
while pgrep -u "$USER" -f "driver_check_20261208[.]sh" > /dev/null; do sleep 20; done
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

step "static force errors, cluster, paths A, B, B6 (photonic nonlinearity)"
retry bash run_nps.sh 1200 npu_static --model npu_inputs/cluster_2L_hop1.pt --frames npu_inputs/hw21_T300_s12_every50.extxyz \
    --backend qant --repeats 3 --out "$R" --paths A B B6 --proj backend --lin-gain auto 2>&1 | tail -6
step "MD 10 min, photonic nonlinearity B6 (settings of cluster_2L_pcp0_npu_H_B6_baoab)"
retry bash run_nps.sh 1200 npu_md --model npu_inputs/cluster_2L_pcp0.pt --start npu_inputs/hw21_T300_s12_every50.extxyz \
    --backend qant --path B6 --lin-gain auto --T 300 --integrator baoab --proj backend --seed 45 --minutes 10 \
    --name drv243_cluster_2L_pcp0_H_B6_baoab --out "$R" 2>&1 | tail -4
step "MD 5 min, one-layer cluster student, network-only offload (settings of cluster_final_npu_long)"
retry bash run_nps.sh 900 npu_md --model npu_inputs/cluster_final.pt --start npu_inputs/hw21_T300_s12_every50.extxyz \
    --backend qant --path A --T 300 --seed 7 --integrator baoab --minutes 5 --name drv243_cluster_final_A_baoab --out "$R" 2>&1 | tail -4

echo; echo "$(date '+%F %T') driver check 2 done"
