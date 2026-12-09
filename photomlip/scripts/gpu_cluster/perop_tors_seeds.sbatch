#!/usr/bin/env bash
# Convergence of the teacher's torsion profile (2026-11-22). Beyond 150 deg the 15-ps torsion windows are not converged:
# the halves of the 30-ps teacher run (runs/perop_dist2_T500) differ by up to 138 meV beyond 165 deg, those of the BAOAB
# reference (runs/perop_dist_T500_baoab) by 67 meV, and the student agrees with two of the three teacher runs. Here:
# independent BAOAB teacher runs of the 13 torsion windows (sample_windows.py, round-2 fine-tuned teacher, 500 K,
# 15 ps per window, a frame every 25 fs), one Langevin seed per output directory, one process per window
# (--worker i/15 with i >= 2 gives one torsion window each), 13 processes per seed spread over the 4 GPUs.
# Usage: sbatch --chdir=<project dir> scripts/gpu_cluster/perop_tors_seeds.sbatch <seed> [<seed> ...]
#SBATCH --job-name=perop_tors_seeds
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --gres=gpu:4
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
k=0
for seed in "$@"; do
    O=runs/perop_tors_T500_baoab_s$seed
    mkdir -p $O
    for i in $(seq 2 14); do
        CUDA_VISIBLE_DEVICES=$((k % 4)) .venv/bin/python scripts/peropyrene/sample_windows.py --mace runs/perop_mace \
            --out $O --device cuda --model runs/perop_ft2_f32/perop_ft.model --T 500 --prod-ps 15 --every-fs 25 \
            --seed $seed --worker $i/15 > $O/log_worker$i.txt 2>&1 &
        k=$((k + 1))
    done
done
wait
for seed in "$@"; do
    O=runs/perop_tors_T500_baoab_s$seed
    echo "seed $seed: $(ls $O/tors_*.extxyz 2>/dev/null | wc -l) of 13 torsion windows"
    grep -h -E "torsion|Error" $O/log_worker*.txt | grep -v UserWarning
done
