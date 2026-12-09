#!/usr/bin/env bash
# Kinetic temperature per element (scripts/species_T.py) for groups of MD runs: whether an error heats one species
# (the argyrodite NPU runs in H have hot Li). One species_T.py call per argument, each a quoted set of run-dir globs;
# an optional "equil=<ps>:" prefix sets --equil (default 5 ps).
# Usage: sbatch scripts/gpu_cluster/species_T.sbatch 'runs/precision_argy_H_2L_K512/md/*' 'equil=2:runs/precision_H_2L_pcp0/md/*'
#SBATCH --job-name=species_T
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

# (runs in the submit directory: sbatch --chdir=<project dir> ...)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
for spec in "$@"; do
    eq=5
    case $spec in equil=*) eq=${spec%%:*}; eq=${eq#equil=}; spec=${spec#*:} ;; esac
    echo "== $spec (equil $eq ps)"
    .venv/bin/python scripts/species_T.py $spec --equil $eq 2>&1 | grep -v Warning
done
