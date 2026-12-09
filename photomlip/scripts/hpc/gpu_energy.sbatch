#!/usr/bin/env bash
# Energy per MD step of the cluster student on one A100 (board power from nvidia-smi), 1 trajectory and 64 batched.
#SBATCH --job-name=gpu_energy
#SBATCH --account=<account>
#SBATCH --partition=dev_accelerated
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=19
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nvidia-smi --query-gpu=name,power.limit --format=csv,noheader
uv run --no-sync python scripts/energy_gpu.py --model npu_inputs/cluster_r04_m3.pt \
    --frames npu_inputs/hw21_T300_s12_every50.extxyz --replicas 1 64 --seconds 40 --json runs/energy_gpu_a100.json 2>&1 | grep -v -i warn
