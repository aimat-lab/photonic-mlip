#!/usr/bin/env bash
# Precision tolerance of MD with the two-layer cosine student of the cluster (cos2L, skip, sigma_w2 0.1, sigma_w 0.5:
# runs/cos2L_opt_cluster_skip_s01_sw0.5, val F 66.2 meV/A), copied to npu_inputs/cluster_2L_sw0.5.pt: the experiment
# of the one-layer final student (results/mlip/precision) with the same error models and levels (photomlip.inject on
# all four matmuls, placement A), 50 ps x 4 seeds per level, 8 digital seeds (the engine with exact matmuls) and the
# static error per level. One small node: one job per physical core (32), the injected matmuls in torch on the four
# GPUs (--gpus 4; the float64 CPU matmuls of 64 parallel two-layer runs were memory bound, ~140 ms per step).
#SBATCH --job-name=precision_2L
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --gres=gpu:4
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
export PHOTOMLIP_CACHE=$HOME/photonic_MLIP/.cache/photomlip
.venv/bin/python scripts/precision_sweep.py --model npu_inputs/cluster_2L_sw0.5.pt \
    --start npu_inputs/hw21_T300_s12_every50.extxyz --out runs/precision_2L_gpu --ps 50 --seeds 4 --cores 0-31 --gpus 4
