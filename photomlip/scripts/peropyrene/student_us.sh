#!/usr/bin/env bash
# Umbrella sampling with a 1/r student in the teacher's windows (sample_windows.py --student; 500 K, 15 ps per window, a
# frame every 25 fs; 8 main workers, 4 gap workers started from the teacher's distance scan), then the free-energy
# profiles (pmf_compare.sh). Run from the photomlip directory.
# Usage: scripts/peropyrene/student_us.sh <model.pt> <out dir> [backend inject:noise:0] [proj backend] [seed 0]
set -e
L=$(pwd)
M=$(realpath $1); O=$(realpath -m $2); BE=${3:-inject:noise:0}; PR=${4:-backend}; SEED=${5:-0}
mkdir -p $O
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
common=(--mace $L/runs/perop_mace --out $O --student $M --backend $BE --proj $PR --T 500 --prod-ps 15 --every-fs 25
        --gap-every-fs 25 --dscan-from $L/runs/perop_dist_T500 --seed $SEED)
cd $L/scripts/peropyrene
for i in 0 1 2 3 4 5 6 7; do
    $L/.venv/bin/python sample_windows.py "${common[@]}" --worker $i/8 > $O/log_worker$i.txt 2>&1 &
done
for i in 0 1 2 3; do
    $L/.venv/bin/python sample_windows.py "${common[@]}" --tasks gap --worker $i/4 > $O/log_gap$i.txt 2>&1 &
done
wait
cd $L
PY=$L/.venv/bin/python scripts/peropyrene/pmf_compare.sh $O
echo "$O: $(ls $O/*.extxyz | wc -l) windows"
