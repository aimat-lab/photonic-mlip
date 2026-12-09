#!/usr/bin/env bash
# Precision tolerance of MD in placement H: the injected error (photomlip.inject) on every dense product, now with the
# projection P and P^T on the backend too (precision_sweep --proj backend), as breakeven.py assumes. Same levels and
# statistics as runs/precision_2L_gpu (50 ps x 4 seeds per level, 8 digital seeds, static error per level). Static
# test 2026-11-08: whitened students amplify the projection's error 3-13x, raw/plain-PCA ones hardly at all, so this
# runs the PCA students of the cluster: the one-layer raw-PCA net (runs/imp3_cluster_cos1L_raw) and the two-layer
# plain-PCA net (runs/imp2_cluster_pcp0).
# All levels incl. the common gain; MD with Langevin BAOAB (scripts/npu_md.py default since 2026-11-12).
# Usage: sbatch scripts/gpu_cluster/precision_H.sbatch <model.pt> <out dir> [digital seeds (8)] [teacher glob]
#SBATCH --job-name=precision_H
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --gres=gpu:4
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

# (runs in the submit directory: sbatch --chdir=<project dir> ...)
export PHOTOMLIP_CACHE=$HOME/photonic_MLIP/.cache/photomlip
.venv/bin/python scripts/precision_sweep.py --model "$1" --start npu_inputs/hw21_T300_s12_every50.extxyz --out "$2" \
    --ps 50 --seeds 4 --digital-seeds ${3:-8} --cores 0-31 --gpus 4 --proj backend \
    --teacher "${4:-data/ref_cluster_baoab/hw21_T300_*.extxyz}"
