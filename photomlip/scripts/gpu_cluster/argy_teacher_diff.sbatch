#!/usr/bin/env bash
# Li6PS5Cl (argyrodite): teacher reference for Li diffusion (MATPES-r2SCAN-0, float32 as in the AL labels): Langevin
# NVT of the 52-atom cubic cell (ordered Cl 4a / S2 4c, MATPES lattice parameter) at 600 and 900 K, 8 independent runs
# of 100 ps per temperature (1 fs, a frame every 50 fs with energy and forces), for D_Li and the Li-S RDF of teacher,
# digital student and NPU student in the same cell. 16 runs, 4 per GPU. Langevin BAOAB since 2026-11-12
# (data/ref_argy_diff_baoab; data/ref_argy_diff was ASE Langevin with fixcm).
# Usage: sbatch scripts/gpu_cluster/argy_teacher_diff.sbatch [out dir (data/ref_argy_diff_baoab)] [first seed (300)]
#SBATCH --job-name=argy_teacher_diff
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=120G
#SBATCH --gres=gpu:4
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

# (runs in the submit directory: sbatch --chdir=<project dir> ...)
O=${1:-data/ref_argy_diff_baoab}
base=${2:-300}
export OMP_NUM_THREADS=4
i=0
for T in 600 900; do
    for s in 0 1 2 3 4 5 6 7; do
        CUDA_VISIBLE_DEVICES=$((i % 4)) .venv/bin/python scripts/sample_argyrodite.py --teacher matpes-r2scan-0 --T $T \
            --ps 100 --dt 1 --stride 50 --device cuda --threads 4 --seed $((base + i)) --out $O \
            > logs/argy_teacher_diff_T${T}_s$((base + i))_$SLURM_JOB_ID.log 2>&1 &
        i=$((i + 1))
    done
done
wait
ls -la $O
