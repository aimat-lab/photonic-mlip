#!/usr/bin/env bash
# H+(H2O)21 teacher reference (MACE-OMOL-0, float32): Langevin BAOAB at 300 K (friction 0.01/fs, dt 0.5 fs), 8 runs of
# 50 ps with a frame every 10 fs (energy and forces), started from equilibrated frames (>= 12.5 ps) of the old reference
# runs data/ref_cluster/hw21_T300_s1[012] (ASE Langevin with fixcm), for the observables of teacher, digital student and
# NPU student (temperature, O-O distribution, hop rate). 2 runs per GPU.
# Usage: sbatch --chdir=<project dir> scripts/gpu_cluster/cluster_teacher_ref.sbatch [out dir (data/ref_cluster_baoab)]
#SBATCH --job-name=cluster_teacher_ref
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --gres=gpu:4
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out

export OMP_NUM_THREADS=4
O=${1:-data/ref_cluster_baoab}
mkdir -p $O
i=0
for src in s10@-1 s11@-1 s12@-1 s10@2500 s11@2500 s12@2500 s10@1250 s11@1250; do
    f=data/ref_cluster/hw21_T300_${src%@*}_omol-0.extxyz
    CUDA_VISIBLE_DEVICES=$((i % 4)) .venv/bin/python scripts/sample_cluster.py --teacher omol-0 --T 300 --ps 50 \
        --stride 20 --device cuda --threads 4 --seed $((40 + i)) --start "$f@${src#*@}" --out $O \
        > logs/cluster_teacher_ref_s$((40 + i))_$SLURM_JOB_ID.log 2>&1 &
    i=$((i + 1))
done
wait
ls -la $O
