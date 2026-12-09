#!/usr/bin/env bash
# Break-even model for two-cosine-layer students (h 1024 + h2 1024) on the reference CPU core (hpc 'large', Xeon
# Platinum 8368): the host parts of step_compare2 (optimized C path) and the stored microbenchmark of the first-layer
# shapes, plus the 1024 x 1024 second-layer matmul and the elementwise product measured here (scripts/breakeven.py
# adds what the stored rates lack). Separate output from the one-layer figure (results/mlip/breakeven_opt).
#SBATCH --job-name=breakeven_2L
#SBATCH --account=<account>
#SBATCH --partition=large
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
lscpu | grep -E "^Model name"
core=$(python3 -c "import os; print(min(os.sched_getaffinity(0)))")
taskset -c $core uv run --no-sync python scripts/breakeven.py results/mlip/host_opt/step_compare2.json \
    --rates results/mlip/breakeven_hpc/rates.json --h2 1024 --out results/mlip/breakeven_2L
