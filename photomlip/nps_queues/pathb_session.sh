#!/usr/bin/env bash
# Path B session on the NPS (planned for 2026-11-03, after the path-A chains): waits until no npu_chain.sh runs, installs
# the staged path-B code (~/photonic_MLIP/staging/pathb; the running chains import the photomlip tree, so it is only
# copied in afterwards), then on the NPU:
#   1. calibration control (scripts/npu_caltest.py, ~17 min);
#   2. static error of paths A, B and B2-B6 on the 101 held-out frames, 5 repeats (~15 min);
#   3. step timing in MD, 2 min each for paths A, B, B3, B5, B6 (host vs NPU time per step);
#   4. MD with the best B<M> (lowest added force error vs the digital student) as a chain of 16 x 30 min, if that
#      error is below 60 meV/A.
# Usage: setsid nohup bash pathb_session.sh > ~/photonic_MLIP/logs/pathb_session.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$(realpath "$0")")"
R=$HOME/photonic_MLIP/results/mlip
ST=$HOME/photonic_MLIP/staging/pathb
echo "$(date '+%F %T') waiting for the path-A chains"
while pgrep -u "$USER" -f "npu_chain[.]sh" > /dev/null; do sleep 60; done
echo "$(date '+%F %T') chains ended; installing the staged code"
cp -v "$ST/engine.py" src/photomlip/engine.py
cp -v "$ST/npu_static.py" "$ST/npu_md.py" "$ST/npu_caltest.py" scripts/
sleep 30

echo "$(date '+%F %T') 1. calibration control"
bash run_nps.sh 1800 npu_caltest --out "$R" || echo "$(date '+%F %T') calibration control ended with code $?"
sleep 20

echo "$(date '+%F %T') 2. static error, paths A B B2-B6"
if ! bash run_nps.sh 2400 npu_static --model npu_inputs/cluster_final.pt \
        --frames npu_inputs/hw21_T300_s12_every50.extxyz --backend qant --paths A B B2 B3 B4 B5 B6 --repeats 5 \
        --out "$R"; then
    echo "$(date '+%F %T') static run failed; stopping"
    exit 1
fi
static=$(ls -td "$R"/e2_static_qant_* | head -1)
best=$(.venv/bin/python - "$static/summary.json" <<'EOF'
import json
import sys

s = json.load(open(sys.argv[1]))
F = {p: s[p]["vs_digital"]["F"] for p in s if p[:1] == "B" and p[1:].isdigit()}
p = min(F, key=F.get)
print(p if F[p] < 60 else "none")
EOF
)
echo "$(date '+%F %T') static results in $static; best variant: $best"
sleep 20

echo "$(date '+%F %T') 3. step timing in MD, 2 min per path"
for p in A B B3 B5 B6; do
    bash run_nps.sh 600 npu_md --model npu_inputs/cluster_final.pt --start npu_inputs/hw21_T300_s12_every50.extxyz \
        --backend qant --path "$p" --T 300 --seed 41 --minutes 2 --name "timing_path${p}_$(date +%Y%m%d_%H%M)" \
        --out "$R" | grep -v Warn | tail -2 || true
    sleep 10
done
if [ "$best" = none ]; then
    echo "no path B variant adds less than 60 meV/A; no MD"
    exit 0
fi
sleep 20

echo "$(date '+%F %T') 4. MD with path $best, 16 x 30 min"
bash npu_chain.sh 16 30 "cluster_final_npu_path$best" --model npu_inputs/cluster_final.pt \
    --start npu_inputs/hw21_T300_s12_every50.extxyz --backend qant --path "$best" --T 300 --seed 31
echo "$(date '+%F %T') session done"
