#!/usr/bin/env bash
# OMOL-0 labels for hop round 1 of the cluster student (frames selected on gpu_cluster by scripts/gpu_cluster/cluster_hop1_select.sbatch,
# uploaded to al/cluster_hop1/sel/). Same settings as the committee rounds (scripts/al/cluster.json): frames with atoms
# closer than 0.6 A or teacher forces above 15 eV/A are skipped. 19 files at a time with 4 threads each.
# Usage: sbatch --chdir=<workspace>/photomlip scripts/hpc/label_hop1.sbatch
#SBATCH --job-name=label_hop1
#SBATCH --account=<account>
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=76
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

export OMP_NUM_THREADS=4
mkdir -p al/cluster_hop1/lab
ls al/cluster_hop1/sel/*.extxyz | xargs -P 19 -I{} uv run --no-sync python scripts/label.py {} --teacher omol-0 \
    --fmax 15 --dmin 0.6 --threads 4 --out al/cluster_hop1/lab
echo "labelled $(cat al/cluster_hop1/lab/*.extxyz | grep -c Properties) frames"
