#!/usr/bin/env bash
# NPU queue 6 (2026-11-12), behind npu_queue5_20261111.sh. Same rules for the shared NPS (helpers as in queue 5): wait
# while another user's NPU-like process runs (an idle VS Code server does not count), retry on exit 3, 15-min segments.
# With ASE's LangevinBAOAB the NPU in H has no hot Li at 600 K (the excess under ASE's Langevin with fixcm came from the
# integrator), so the paper's argyrodite NPU runs use BAOAB: 8 h at 900 K in H (seed 1101; digital BAOAB reference
# runs/argy_md_check_baoab). Gain correction (--lin-gain auto). No arguments; log in ~/photonic_MLIP/logs.
cd "$(dirname "$(realpath "$0")")"
R=$HOME/photonic_MLIP/results/mlip
while pgrep -u "$USER" -f "bash npu_queue5_20261111[.]sh" > /dev/null; do sleep 60; done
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

ar9=(--model npu_inputs/argy_final.pt --start npu_inputs/argy_start_T900.extxyz --backend qant --path A --lin-gain auto
     --T 900 --dt 1.0 --charge 0 --stride 50 --integrator baoab)
chain 32 argy_final_npu_H_T900_baoab "${ar9[@]}" --proj backend --seed 1101
echo "$(date '+%F %T') queue 6 done"
