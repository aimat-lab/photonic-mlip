#!/bin/bash
# Teacher cost on one A100 (MACE-MATPES-r2SCAN-0 carbon 64-1000 atoms, MACE-OMOL-0 XL cluster 64/193 atoms).
# Submit from the photomlip directory on hpc: sbatch scripts/hpc/time_gpu.sbatch
# Takes ~3-5 min, so it fits the dev queue: sbatch -p dev_accelerated scripts/hpc/time_gpu.sbatch
#SBATCH --job-name=pm-time-gpu
#SBATCH --account=<account>
#SBATCH --partition=accelerated
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=19
#SBATCH --mem=64G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
srun uv run --no-sync python scripts/time_gpu.py --device cuda --n 10 --out results/time_gpu_${SLURM_JOB_ID}.json
