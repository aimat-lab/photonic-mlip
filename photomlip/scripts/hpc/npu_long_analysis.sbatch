#!/usr/bin/env bash
# Block statistics of the 8 h NPU runs of the final cluster student (scripts/npu_long_analysis.py) against the eight
# digital runs and the teacher: the three path-A runs pooled (seeds of 2026-11-01/02), and the path-B6 run (the NPU's
# own cosine, 6 phase-shifted copies; 2026-11-03), each at block lengths 12 and 24 ps. Raw hardware data: keep private.
#SBATCH --job-name=npu_long_analysis
#SBATCH --partition=dev-cpu
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
mkdir -p results/npu_long
ref=(runs/precision/md/digital_s{0..7})
tea='data/ref_cluster/hw21_T300_s1[012]_*.extxyz'
for b in 12 24; do
    .venv/bin/python scripts/npu_long_analysis.py runs/npu/cluster_final_npu_long runs/npu/cluster_final_npu_long2 \
        runs/npu/cluster_final_npu_long3 --ref "${ref[@]}" --teacher "$tea" --block-ps $b \
        --json results/npu_long/pathA_pooled_b$b.json > results/npu_long/pathA_pooled_b$b.log 2>&1 &
    .venv/bin/python scripts/npu_long_analysis.py runs/npu/cluster_final_npu_pathB6 --ref "${ref[@]}" --teacher "$tea" \
        --block-ps $b --json results/npu_long/pathB6_b$b.json > results/npu_long/pathB6_b$b.log 2>&1 &
done
wait
tail -n 20 results/npu_long/*.log
