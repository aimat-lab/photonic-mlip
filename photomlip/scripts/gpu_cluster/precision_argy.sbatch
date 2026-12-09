#!/usr/bin/env bash
# Precision tolerance of argyrodite MD in placement H (precision_sweep --system argyrodite --proj backend): the injected
# error (photomlip.inject: noise, fixed weights, fixed point, common gain) on every dense product, 100 ps x 4 seeds per
# level at 600 K (dt 1 fs), 8 digital seeds, static error per level on held-out frames; analysis
# (precision_analysis_argy.py: T, D_Li, Li-S RDF, PS4) against the digital student and the teacher's 8 x 100 ps
# (data/ref_argy_diff, 52 atoms, 600 K).
# MD with Langevin BAOAB (scripts/npu_md.py default since 2026-11-12).
# Usage: sbatch scripts/gpu_cluster/precision_argy.sbatch <model.pt> <out dir> [teacher dir (data/ref_argy_diff_baoab)]
#SBATCH --job-name=precision_argy
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --gres=gpu:4
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

# (runs in the submit directory: sbatch --chdir=<project dir> ...)
export PHOTOMLIP_CACHE=$HOME/photonic_MLIP/.cache/photomlip
.venv/bin/python scripts/precision_sweep.py --system argyrodite --model "$1" \
    --start 'data/ref_argy/argy_n52_T600_strain+0.000_swap0_s7_matpes-r2scan-0.extxyz' \
    --static-frames 'data/ref_argy_holdout/argy_n52_T600_strain+0.000_swap0_s91_matpes-r2scan-0.extxyz@::20' \
    --teacher "${3:-data/ref_argy_diff_baoab}/argy_n52_T600_*.extxyz" \
    --out "$2" --ps 100 --seeds 4 --cores 0-31 --gpus 4 --proj backend
