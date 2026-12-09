#!/usr/bin/env bash
# Teacher check for Li6PS5Cl: relaxed lattice parameter (MATPES-r2SCAN-0, MPA-0, OMAT-0) vs experiment, and 5 ps
# NVT MD of a 416-atom supercell at 600 and 900 K with MATPES-r2SCAN-0 (stability, Li diffusion).
#SBATCH --job-name=argyrodite_check
#SBATCH --account=<account>
#SBATCH --partition=dev_accelerated
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=19
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
uv run --no-sync python scripts/argyrodite_check.py --teachers matpes-r2scan-0 mpa-0 omat-0 --md-teacher matpes-r2scan-0 \
    --T 600 900 --ps 5 --device cuda --out runs/argyrodite_check 2>&1 | grep -v -i warn
