#!/usr/bin/env bash
# Round 1c for H+(H2O)21. Round 1b was stable in MD (4 x 10 ps, no contact below 0.6 A) but its thermal force error
# rose from 45 to 437 meV/A: the 293 round-1 on-policy frames came from collapsing trajectories (+0.2-1 eV/atom above
# the thermal ensemble, forces up to 70 eV/A) and dominated the fit. Here they are dropped. Data: GPU reference MD
# (hpc; 50 ps each, every 10th frame = 100 fs), with the 300 K run s12 held out whole; round-0 data every 2nd
# frame; the short-range wall frames for training only. cos and mlp train in parallel, then a stability test and
# on-policy frames of the new cosine student for the next round (frames with teacher forces above 15 eV/A skipped).
cd "$(dirname "$(realpath "$0")")/.."
PY="nice -n 10 .venv/bin/python"
export OMP_NUM_THREADS=4
for k in cos mlp; do
    $PY -m photomlip.train --data 'data/ref_cluster/hw21_T300_s1[01]_*.extxyz@::10' \
        'data/ref_cluster/hw21_T400_s13_*.extxyz@::10' 'data/cluster/*.extxyz@::2' \
        --train-only 'data/cluster_sr/*.extxyz' --holdout 'data/ref_cluster/hw21_T300_s12_*.extxyz@::25' \
        --f-scale 2.0 --elements 1 8 --r-cut 6.0 --n-max 6 --l-max 4 --kind $k --threads 4 \
        --out runs/r1c_cluster_$k > data/logs/train_r1c_cluster_$k.log 2>&1 &
done
wait
$PY scripts/diagnose.py runs/r1c_cluster_cos runs/r1c_cluster_mlp
export OMP_NUM_THREADS=1
S="$PY scripts/student_md.py --model runs/r1c_cluster_cos/model.pt --system cluster --ps 10 --out data/cluster_r3/raw"
$S --T 300 --seed 30 & $S --T 300 --seed 31 & $S --T 400 --seed 32 & $S --T 300 --force-noise 0.03 --seed 33 & wait
$PY scripts/stability.py data/cluster_r3/raw/*.extxyz
$PY scripts/label.py data/cluster_r3/raw/*.extxyz --teacher omol-0 --max 100 --fmax 15 --threads 4 --out data/cluster_r3
echo ROUND1C_CLUSTER_DONE
