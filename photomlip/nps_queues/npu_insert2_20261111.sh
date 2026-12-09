#!/usr/bin/env bash
# NPU insert 2 (2026-11-11), run in the pauses between the 15-min segments of npu_queue2_20261110.sh (as insert 1).
# NVE tests (no thermostat) of the final argyrodite student at 600 K: under the thermostat the 8 h H run at 600 K is
# ~1 % hot (617 vs 609 K digital), while the NVE drift at 900 K in H predicts only ~1 K. Placement H 4 x 15 min,
# A 2 x 15 min (scripts/nve_drift.py). Other users first, as in the queues. No arguments; log in ~/photonic_MLIP/logs.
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
nseg() { python3 -c "import json, sys; print(len(json.load(open(sys.argv[1]))['segments']))" "$R/$1/summary.json" \
             2>/dev/null || echo 0; }

ar=(--model npu_inputs/argy_final.pt --start npu_inputs/argy_start_T600.extxyz --backend qant --path A --lin-gain auto
    --T 600 --dt 1.0 --charge 0 --seed 1100 --friction 0 --stride 10 --minutes 15)
for spec in backend:4 host:2; do
    p=${spec%%:*}; n=${spec#*:}; name=nve_argy600_$p; fails=0
    while [ "$(nseg $name)" -lt "$n" ] && [ $fails -lt 2 ]; do
        if [ -f "$R/$name/summary.json" ]; then extra=(--continue "$R/$name" --out "$R"); else extra=(--name "$name" --out "$R"); fi
        gap_run 1200 npu_md "${ar[@]}" --proj $p "${extra[@]}"; rc=$?
        [ $rc -ne 0 ] && { fails=$((fails + 1)); echo "$(date '+%F %T') $name: exit $rc"; }
    done
done
echo "$(date '+%F %T') insert 2 done"
