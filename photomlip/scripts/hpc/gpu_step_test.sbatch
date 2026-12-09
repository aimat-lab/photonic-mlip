#!/usr/bin/env bash
# Timing: one MD step of the cluster cosine student (64 atoms) on an A100 and on the node's CPU, split into the
# network part (what the NPU can take over) and the rest; 1 trajectory, and batched trajectories for the discussion.
#SBATCH --job-name=gpu_step_test
#SBATCH --account=<account>
#SBATCH --partition=dev_accelerated
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=19
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name --format=csv,noheader; lscpu | grep "Model name"
a=(--model npu_inputs/cluster_r04_m3.pt --frames npu_inputs/hw21_T300_s12_every50.extxyz --steps 200)
uv run --no-sync python scripts/step_breakdown.py "${a[@]}" --device cuda --replicas 1 8 64 --json runs/step_breakdown_a100.json 2>&1 | grep -v -i warn
uv run --no-sync python scripts/step_breakdown.py "${a[@]}" --device cpu --threads 1 --replicas 1 --json runs/step_breakdown_hpccpu.json 2>&1 | grep -v -i warn
