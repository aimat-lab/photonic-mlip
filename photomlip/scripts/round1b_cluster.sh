#!/usr/bin/env bash
# Round 1b for H+(H2O)21. Round 1 showed the round-0 student has no repulsive wall: its MD collapsed (atoms closer
# than 0.6 A) after 0.03-5 ps in all 5 runs. Fix by data: teacher-labelled short-range frames (training only),
# on-policy frames from round 1, round-0 data subsampled to every 2nd frame (20 fs), and per-configuration force
# weighting (--f-scale) so the wall frames do not dominate. Then a stability test of the new cosine student.
cd "$(dirname "$(realpath "$0")")/.."
PY="nice -n 10 .venv/bin/python"
export OMP_NUM_THREADS=4
$PY scripts/short_range.py data/cluster/*.extxyz --pairs O-H:0.6:0.85 H-H:0.7:1.4 O-O:1.9:2.4:1.15 --n 150 \
    --out data/cluster_sr/raw/short_range.extxyz
$PY scripts/label.py data/cluster_sr/raw/short_range.extxyz --teacher omol-0 --dmin 0.5 --threads 4 --out data/cluster_sr
for k in cos mlp; do
    $PY -m photomlip.train --data 'data/cluster/*.extxyz@::2' 'data/cluster_r1/*.extxyz' \
        --train-only 'data/cluster_sr/*.extxyz' --f-scale 2.0 --elements 1 8 --r-cut 6.0 --n-max 6 --l-max 4 \
        --kind $k --threads 4 --out runs/r1b_cluster_$k
done
export OMP_NUM_THREADS=1
S="$PY scripts/student_md.py --model runs/r1b_cluster_cos/model.pt --system cluster --ps 10 --out data/cluster_r2/raw"
$S --T 300 --seed 20 & $S --T 300 --seed 21 & $S --T 400 --seed 22 & $S --T 300 --force-noise 0.03 --seed 23 & wait
$PY scripts/stability.py data/cluster_r2/raw/*.extxyz
echo ROUND1B_CLUSTER_DONE
