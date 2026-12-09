#!/usr/bin/env bash
# Functional test of the GPU paths of the active learning: teacher labels on cuda:1 and a short training on cuda:3.
#SBATCH --job-name=gpu_al_test
#SBATCH --account=<account>
#SBATCH --partition=dev_accelerated
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=76
#SBATCH --gres=gpu:4
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
mkdir -p runs/gpu_al_test
uv run --no-sync python -c "from ase.io import read, write; write('runs/gpu_al_test/f.extxyz', read('data/ref_carbon_lowT/lowT_rho2.50_n216_s104_matpes-r2scan-0.extxyz', '::100'))"
time uv run --no-sync python scripts/label.py runs/gpu_al_test/f.extxyz --teacher matpes-r2scan-0 --fmax 60 --dmin 0.8 \
    --threads 4 --device cuda:1 --out runs/gpu_al_test 2>&1 | grep -v Warn
uv run --no-sync python scripts/eval_frames.py runs/gpu_al_test/f_matpes-r2scan-0.extxyz --models runs/gputest_single/model.pt 2>&1 | grep -v Warn
uv run --no-sync python -m photomlip.train --data 'data/ref_carbon/*_s100_*.extxyz@::4' --block 5 --elements 6 --core \
    --train-only runs/gpu_al_test/f_matpes-r2scan-0.extxyz --epochs 2 --device cuda:3 --out runs/gpu_al_test/m 2>&1 | grep -v Warn | tail -4
