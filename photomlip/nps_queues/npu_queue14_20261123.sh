#!/usr/bin/env bash
# NPU queue 14 (2026-11-23): further independent seeds of the reaction's umbrella sampling on the processor. The torsion profile
# beyond 150 deg is not converged in 15-ps windows (independent teacher runs differ by up to 140 meV there), so the
# teacher (gpu_cluster perop_tors_seeds.sbatch), the CPU reference (local, runs/perop_usb_invr4_cos2L_ep800_exact_s<seed>) and
# the processor get seeds 2-5 in addition to seed 0 (queue 13). Queue 14 adds seeds 6-9 so that the processor and the CPU
# reference pool the same nine seeds as the student of Fig. 2 (five seeds left the high-angle torsion profile biased by the
# twisted or planar form of single runs). Settings as perop_usb_npu_perop_2L_r4_gc_split3 (queue insert 4):
# two-layer round-4 student, full matrix offload, gain correction, short-pair split at 3.0 A, 24 windows in one batch,
# 15 ps per window; the same seed as the CPU run gives the same random numbers. Resumes segment by segment (15 min) until
# DONE. Shared-NPU rule of 2026-11-13 (npu_guard.sh, NPU_YIELD). No arguments; log in ~/photonic_MLIP/logs.
cd "$(dirname "$(realpath "$0")")"
source ./npu_presence.sh
R=$HOME/photonic_MLIP/results/mlip
FLAG=$HOME/photonic_MLIP/NPU_YIELD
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

sp=(--student npu_inputs/perop_2L_r4.pt --starts npu_inputs/perop_us_starts.extxyz --backend qant --proj backend
    --lin-gain auto --pt-near 3.0 --p-near 3.0 --ps 15 --minutes 15)
for seed in 6 7 8 9; do
    out=$R/perop_usb_npu_perop_2L_r4_gc_split3_s$seed
    fails=0
    for seg in $(seq 1 40); do
        [ -f $out/DONE ] && break
        [ -f $out/FAILED ] && { echo "$(date '+%F %T') seed $seed failed: $(cat $out/FAILED)"; break; }
        echo "$(date '+%F %T') seed $seed, segment $seg"
        if ! nps 1200 peropyrene/us_batched "${sp[@]}" --seed $seed --out $out; then
            fails=$((fails + 1)); echo "$(date '+%F %T') seed $seed: exit"
            [ $fails -ge 3 ] && { echo "$(date '+%F %T') seed $seed stopped"; break; }
        fi
        sleep 30
    done
    [ -f $out/DONE ] && echo "$(date '+%F %T') seed $seed done"
done
echo "$(date '+%F %T') queue 14 done"
