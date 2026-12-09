#!/usr/bin/env bash
# Driver check (2026-12-08): after the update to driver 2.4.3, which shortened the calls, check that the error
# magnitudes stay as in the paper runs (driver 2.4.0) and measure the new times.
#   1. health check of the vendor examples
#   2. call timing: strace_switch (with strace: sleep system calls; without strace: wall and CPU times), the
#      self-contained switch test (strace_pkg_nps.sh), b5_latency (source of the paper's hw.call, hw.R and hw.tc)
#   3. product accuracy: b1_linear (same inputs as 2026-10-30 and 2026-11-26), b3_tcos (nonlinearity noise)
#   4. force errors on fixed frames with the settings of the paper sessions: cluster (e2_static 2026-11-17, proj host and
#      backend), electrolyte (e2_static 2026-11-10, proj host and backend), reaction (invr_static 2026-11-13: full
#      offload, short-pair split at 3.0 A, network-only), 3 repeats, gain correction as in those sessions
#   5. 10-min MD per system with the settings of the paper runs (step time, calls per step, stability)
# Results under ~/photonic_MLIP/results/{m2,mlip/driver243}; log ~/photonic_MLIP/logs/driver_check_20261208.log.
# Shared-NPU rule of 2026-11-13 (npu_guard.sh, NPU_YIELD): waits while other users have priority. No arguments.
cd "$(dirname "$(realpath "$0")")"
source ./npu_presence.sh
R=$HOME/photonic_MLIP/results/mlip/driver243
FLAG=$HOME/photonic_MLIP/NPU_YIELD
mkdir -p "$R"
while pgrep -u "$USER" -f "scripts/npu_md[.]py|scripts/npu_static[.]py|scripts/peropyrene/(us_batched|invr_static)[.]py|bash run_nps[.]sh|npubench[.]bench" > /dev/null; do sleep 20; done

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
retry() {  # retry <cmd...>: run, waiting and retrying while it cannot start (exit 3)
    local rc
    while true; do
        wait_free
        "$@"; rc=$?
        [ $rc -ne 3 ] && return $rc
        sleep 60
    done
}
step() { echo; echo "$(date '+%F %T') ### $*"; }

step "health check"
wait_free
( cd ../npubench && source ./nps_env.sh && timeout 600 .venv/bin/python -m pytest -p no:cacheprovider -q /opt/qant/examples/verification 2>&1 | tail -6 )

step "strace_switch with strace"
( cd ../npubench && retry bash strace_nps.sh 300 strace_switch 2>&1 | tail -3 )
step "strace_switch without strace"
( cd ../npubench && retry bash run_nps.sh 300 strace_switch 2>&1 | tail -3 )
step "self-contained switch test (strace)"
( cd ../npubench && retry bash strace_pkg_nps.sh 2>&1 | grep -v "^###" | tail -22 )
for b in b5_latency b1_linear b3_tcos; do
    step "$b"
    ( cd ../npubench && retry bash run_nps.sh 600 $b 2>&1 | tail -3 )
done

step "static force errors, cluster (proj host without gain correction, then backend with it, as the paper sessions)"
for p in host backend; do
    g=(); [ $p = backend ] && g=(--lin-gain auto)
    retry bash run_nps.sh 900 npu_static --model npu_inputs/cluster_2L_hop1.pt --frames npu_inputs/hw21_T300_s12_every50.extxyz \
        --backend qant --repeats 3 --out "$R" --paths A --proj $p "${g[@]}" 2>&1 | tail -4
done
step "static force errors, electrolyte (proj host, then backend)"
for p in host backend; do
    retry bash run_nps.sh 900 npu_static --model npu_inputs/argy_final.pt --frames npu_inputs/argy_holdout_s91_every20.extxyz \
        --backend qant --paths A --repeats 3 --proj $p --lin-gain auto --out "$R" 2>&1 | tail -4
done
step "static force errors, reaction"
retry bash run_nps.sh 1800 peropyrene/invr_static npu_inputs/perop_2L_r4.pt --frames npu_inputs/perop_test.npz --backends qant \
    --configs "backend" "backend;pt_near=3.0;p_near=3.0" "host" --repeats 3 --lin-gain auto --n 1000 \
    --json "$R/invr_static_perop_2L_r4_$(date +%Y%m%d_%H%M).json" 2>&1 | tail -6

step "MD 10 min, cluster (settings of cluster_2L_hop1_npu_H_baoab_s41)"
retry bash run_nps.sh 1200 npu_md --model npu_inputs/cluster_2L_hop1.pt --start npu_inputs/hw21_T300_s12_every50.extxyz \
    --backend qant --path A --lin-gain auto --T 300 --integrator baoab --proj backend --seed 41 --minutes 10 \
    --name drv243_cluster_2L_hop1_H_baoab_s41 --out "$R" 2>&1 | tail -4
step "MD 10 min, electrolyte 600 K (settings of argy_final_npu_H_T600_baoab)"
retry bash run_nps.sh 1200 npu_md --model npu_inputs/argy_final.pt --start npu_inputs/argy_start_T600.extxyz --backend qant \
    --path A --lin-gain auto --T 600 --charge 0 --dt 1.0 --stride 50 --proj backend --seed 1101 --integrator baoab \
    --minutes 10 --name drv243_argy_final_H_T600_baoab --out "$R" 2>&1 | tail -4
step "MD 10 min, reaction umbrella windows (settings of perop_usb_npu_perop_2L_r4_gc_split3)"
retry bash run_nps.sh 1200 peropyrene/us_batched --student npu_inputs/perop_2L_r4.pt --starts npu_inputs/perop_us_starts.extxyz \
    --backend qant --proj backend --lin-gain auto --pt-near 3.0 --p-near 3.0 --ps 15 --minutes 10 \
    --out "$R/drv243_perop_usb_2L_r4_gc_split3" 2>&1 | tail -4

echo; echo "$(date '+%F %T') driver check done"
