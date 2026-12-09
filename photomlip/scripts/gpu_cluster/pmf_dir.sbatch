#!/usr/bin/env bash
# Free-energy profiles (scripts/peropyrene/pmf_compare.sh: torsion and cis ring closure, WHAM) of umbrella run directories.
# Usage: sbatch --chdir=<project dir> scripts/gpu_cluster/pmf_dir.sbatch <run dir> [...]
#SBATCH --job-name=pmf_dir
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

export OMP_NUM_THREADS=1
for d in "$@"; do
    echo "== $d"
    bash scripts/peropyrene/pmf_compare.sh "$d"
    tail -n 5 "$d/pmf_torsion.txt" "$d/pmf_dform_cis.txt"
done
