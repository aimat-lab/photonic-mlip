#!/usr/bin/env bash
# CPU reference with BAOAB for the one-layer cluster student npu_inputs/cluster_final.pt (16 x 50 ps, 300 K, dt 0.5 fs,
# frames every 10 fs), then the analysis of the 8-hour processor run with the phase-averaged photonic cosine
# (runs/npu_cluster/cluster_final_npu_pathB6_baoab) against it (scripts/gpu_cluster/cluster_npu_analysis.sbatch, TAG _pathB6_1L).
# Usage: sbatch --chdir=<project dir> scripts/gpu_cluster/cluster_final_ref.sbatch
#SBATCH --job-name=cluster_final_ref
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
mkdir -p runs/cluster_final_baoab_ref
for s in $(seq 0 15); do
    echo "scripts/npu_md.py --model npu_inputs/cluster_final.pt --start npu_inputs/hw21_T300_s12_every50.extxyz --backend digital \
--steps 100000 --minutes 1e6 --seed $((1000 + s)) --name digital_s$s --out runs/cluster_final_baoab_ref --T 300 --dt 0.5 --stride 20"
done | xargs -P 16 -I{} bash -c '.venv/bin/python {} > /dev/null 2>&1'
ls runs/cluster_final_baoab_ref
bash scripts/gpu_cluster/cluster_npu_analysis.sbatch "REF=runs/cluster_final_baoab_ref/digital_s*" TAG=_pathB6_1L runs/npu_cluster/cluster_final_npu_pathB6_baoab
