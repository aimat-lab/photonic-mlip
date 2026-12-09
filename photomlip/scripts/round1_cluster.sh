#!/usr/bin/env bash
# On-policy round 1 for H+(H2O)21: the round-0 cosine student runs its own MD (clean, and with 3 % and 10 % force
# noise as a stand-in for the analog hardware), MACE-OMOL-0 labels a subset of the visited frames, then both students
# are retrained on round-0 + round-1 data. Sized to share the 8-core laptop with the carbon training (4 threads).
cd "$(dirname "$(realpath "$0")")/.."
until grep -q CLUSTER_DONE data/logs/train_r0_cluster.log; do sleep 30; done
PY="nice -n 10 .venv/bin/python"
export OMP_NUM_THREADS=1
S="$PY scripts/student_md.py --model runs/r0_cluster_cos/model.pt --system cluster --ps 10 --out data/cluster_r1/raw"
$S --T 300 --seed 10 & $S --T 300 --seed 11 & $S --T 400 --seed 12 & $S --T 300 --force-noise 0.03 --seed 13 & wait
$S --T 300 --force-noise 0.1 --seed 14
export OMP_NUM_THREADS=4
$PY scripts/label.py data/cluster_r1/raw/*.extxyz --teacher omol-0 --max 150 --threads 4 --out data/cluster_r1
for k in cos mlp; do
    $PY -m photomlip.train --data 'data/cluster/*.extxyz' 'data/cluster_r1/*.extxyz' --elements 1 8 --r-cut 6.0 \
        --n-max 6 --l-max 4 --kind $k --threads 4 --out runs/r1_cluster_$k
done
echo ROUND1_CLUSTER_DONE
