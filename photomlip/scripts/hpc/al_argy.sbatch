#!/usr/bin/env bash
# Active learning for the argyrodite Li6PS5Cl on one hpc gpu-h100 node (4 x H100, 128 CPUs). See scripts/al/argyrodite.json,
# which is re-read every round:
#   - the committee: 8 cosine students (core + distance floor) of mixed width: 4 x K 256 / h 1024, 2 x K 512, 2 x h 2048,
#     so every round also shows whether the best width moves as the data grow;
#   - student MD on the CPU cores: 300-1100 K, +-2 % strain, Cl/S site swaps, 52- and 104-atom cells, force noise;
#   - query by committee, MATPES-r2SCAN-0 labels on the GPUs.
# Before round 0, once: short-range frames for the core (data/argy_sr), as data/cluster_sr for the cluster. Each pair
# kind is pushed below its shortest distance in the teacher MD (T600: P-S 1.87, Li-S 1.99, Li-Cl 2.05, Li-Li 2.23,
# Li-P 2.52, S-S 2.89, S-Cl 3.19 A).
# Continues after the last finished round.
#SBATCH --job-name=al_argy
#SBATCH --account=<account>
#SBATCH --partition=gpu-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:4
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
uv run --no-sync python -c "import torch; print(torch.__version__, torch.cuda.device_count(), 'GPUs'); assert torch.cuda.device_count() == 4" || exit 1
if ! ls data/argy_sr/*.extxyz > /dev/null 2>&1; then
    uv run --no-sync python scripts/short_range.py data/ref_argy/*.extxyz --n 100 --seed 0 \
        --pairs P-S:1.3:1.85 Li-S:1.3:1.95 Li-Cl:1.3:2.0 Li-Li:1.4:2.2 Li-P:1.6:2.5 S-S:1.7:2.85 S-Cl:2.0:3.15 \
        --out data/argy_sr/raw/short_range.extxyz
    uv run --no-sync python scripts/label.py data/argy_sr/raw/short_range.extxyz --teacher matpes-r2scan-0 \
        --device cuda --threads 8 --out data/argy_sr
fi
uv run --no-sync python scripts/active_learning.py scripts/al/argyrodite.json --rounds ${ROUNDS:-12}
