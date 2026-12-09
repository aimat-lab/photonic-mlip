#!/usr/bin/env bash
# Active learning for H+(H2O)21 on one cpuonly node: committee of 8 cosine students (core + distance floor), 32 student
# MD runs per round (250-450 K, with and without force noise, 10 ps each, started from teacher MD frames), query by
# committee, OMOL-0 labels on the CPU cores. See scripts/active_learning.py and scripts/al/cluster.json (re-read
# every round). Resubmitting continues after the last finished round.
#SBATCH --job-name=al_cluster
#SBATCH --account=<account>
#SBATCH --partition=cpuonly
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=76
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
lscpu | grep -E "^(CPU\(s\)|Thread|Core|Socket|NUMA node[0-9])"
uv run --no-sync python scripts/active_learning.py scripts/al/cluster.json --rounds ${ROUNDS:-8}
