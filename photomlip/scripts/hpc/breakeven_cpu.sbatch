#!/usr/bin/env bash
# CPU reference for the NPU break-even model on one CPU core of a hpc 'large' node (old hpchkn190x, expected
# Xeon Platinum 8368 as in the CPU energy measurement; the model name is printed): step split of the final cluster student and of the argyrodite K 256 student
# (scripts/step_compare.py, single-threaded), then CPU microbenchmarks and the cost model (scripts/breakeven.py).
#SBATCH --job-name=breakeven_cpu
#SBATCH --account=<account>
#SBATCH --partition=large
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
lscpu | grep -E "^Model name"
core=$(python3 -c "import os; print(min(os.sched_getaffinity(0)))")  # first CPU of this job, not CPU 0 of the node
out=results/mlip/breakeven_hpc
mkdir -p $out
taskset -c $core uv run --no-sync python scripts/step_compare.py data/ref_cluster/hw21_T300_s12_omol-0.extxyz \
    al/cluster/r06/m2/model.pt "data/ref_argy/argy_n52_T600_strain+0.000_swap0_s7_matpes-r2scan-0.extxyz" \
    runs/argy_sweep2_cos_n6l4_K256_lr3e-4/model.pt $out/step_compare.json
taskset -c $core uv run --no-sync python scripts/breakeven.py $out/step_compare.json --out $out
