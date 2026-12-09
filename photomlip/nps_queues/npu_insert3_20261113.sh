#!/usr/bin/env bash
# NPU insert 3 (2026-11-13), run in the pauses between the 15-min segments of the queues (as inserts 1 and 2). Static
# tests (minutes):
#   1. 1/r students (2L, 1L, round 4) in placement H with the error mitigations of photomlip.invr.InvREngine: the short
#      pairs' rows of P^T and columns of P on the host (pt_near, p_near), Hadamard-rotated inputs (rot), averaging over
#      repeated or permuted calls (avg); against plain H, P^T on the host (fwd) and placement A (host). Emulator
#      2026-11-13: H 64 -> 30 meV/A with both splits at 2.6 A, 25 with rot P + Pt:perm:4, A 19.
#   2. cluster students with the on-chip cosine (path B, B6): the 2L in full H (new) and the old 1L as in 2026-11-03.
# Other users first. No arguments; log in ~/photonic_MLIP/logs.
cd "$(dirname "$(realpath "$0")")"
R=$HOME/photonic_MLIP/results/mlip

others() {  # other users' NPU-like processes (as run_nps.sh)
    ps -eo user=,pid=,args= | awk -v me="$USER" '$1 != me && $1 != "root" {
        a = $0; sub(/^[^ ]+ +[^ ]+ +/, "", a)
        if (a !~ /^[^ ]*\/\.vscode-server\// && a ~ /python|qant_native|npubench|photomlip/) print }'
}
wait_free() {
    local n=0
    [ -z "$(others)" ] && return 0
    echo "$(date '+%F %T') NPS in use by another user, waiting"
    while [ $n -lt 10 ]; do
        if [ -z "$(others)" ]; then n=$((n + 1)); else n=0; fi
        sleep 60
    done
    echo "$(date '+%F %T') free again"
}
gap_run() {  # run_nps.sh in the next pause between our chain's segments; retry if the NPU was taken (exit 3)
    local rc
    while true; do
        while pgrep -u "$USER" -f "scripts/npu_md[.]py" > /dev/null; do sleep 2; done
        wait_free
        echo "$(date '+%F %T') $*"
        bash run_nps.sh "$@"; rc=$?
        [ $rc -ne 3 ] && return $rc
        sleep 20
    done
}
for mdl in perop_2L_r4 perop_1L_r4; do
    gap_run 1200 peropyrene/invr_static npu_inputs/$mdl.pt --frames npu_inputs/perop_test.npz --backends qant         --repeats 3 --lin-gain auto --json $R/invr_static_mitig_${mdl}_$(date +%Y%m%d_%H%M).json --configs "backend"         "backend;pt_near=2.6" "backend;pt_near=2.6;p_near=2.6" "backend;pt_near=3.0;p_near=3.0"         "backend;pt_near=2.6;p_near=2.6;rot=P" "backend;pt_near=2.6;p_near=2.6;rot=P;avg=Pt:perm:4"         "backend;avg=Pt:repeat:4" "backend;avg=Pt:perm:4" "backend;rot=P,Wt,W2t" "fwd" "host"         || echo "$(date '+%F %T') exit $?"
done
gap_run 1200 npu_static --model npu_inputs/cluster_2L_pcp0.pt --frames npu_inputs/hw21_T300_s12_every50.extxyz     --paths A B B6 --proj backend --lin-gain auto --repeats 3 --out $R || echo "$(date '+%F %T') exit $?"
gap_run 1200 npu_static --model npu_inputs/cluster_final.pt --frames npu_inputs/hw21_T300_s12_every50.extxyz     --paths A B6 --proj host --lin-gain auto --repeats 3 --out $R || echo "$(date '+%F %T') exit $?"
echo "$(date '+%F %T') insert 3 done"
