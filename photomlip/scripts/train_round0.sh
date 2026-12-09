#!/usr/bin/env bash
# Students on the round-0 teacher data: cosine net and MLP baseline per system, two chains of 4 threads (8-core laptop).
cd "$(dirname "$(realpath "$0")")/.."
export OMP_NUM_THREADS=4
T="nice -n 10 .venv/bin/python -m photomlip.train --threads 4"
( for k in cos mlp; do $T --data 'data/carbon/*.extxyz' --elements 6 --r-cut 5.0 --kind $k --out runs/r0_carbon_$k; done
  echo CARBON_DONE ) > data/logs/train_r0_carbon.log 2>&1 &
( for k in cos mlp; do $T --data 'data/cluster/*.extxyz' --elements 1 8 --r-cut 6.0 --n-max 6 --l-max 4 --kind $k --out runs/r0_cluster_$k; done
  echo CLUSTER_DONE ) > data/logs/train_r0_cluster.log 2>&1 &
wait
