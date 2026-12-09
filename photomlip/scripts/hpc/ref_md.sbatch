#!/bin/bash
# Teacher reference MD for validation (ground truth for the observables), one A100 per array task.
#   Tasks 0-9:   carbon, 216 atoms, full melt-quench (10 ps) at 1.5-3.5 g/cm3, two seeds per density (~20 min each)
#   Tasks 10-13: H+(H2O)21, 50 ps; 300 K (tasks 10-12) and 400 K (task 13) (~3.2 h each at 0.11 s/step)
# Submit from the photomlip directory on hpc, with a time limit per group:
#   sbatch --array=0-9 --time=01:00:00 scripts/hpc/ref_md.sbatch
#   sbatch --array=10-13 --time=04:30:00 scripts/hpc/ref_md.sbatch
#SBATCH --job-name=pm-ref-md
#SBATCH --account=<account>
#SBATCH --partition=accelerated
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%A_%a.out
i=$SLURM_ARRAY_TASK_ID
run="srun uv run --no-sync python"
if [ "$i" -lt 10 ]; then
    rhos=(1.5 2.0 2.5 3.0 3.5)
    $run scripts/sample_carbon.py --teacher matpes-r2scan-0 --protocol meltquench --density "${rhos[$((i / 2))]}" \
        --natoms 216 --seed $((100 + i)) --device cuda --out data/ref_carbon
else
    T=300; [ "$i" -eq 13 ] && T=400
    $run scripts/sample_cluster.py --teacher omol-0 --T $T --ps 50 --seed "$i" --device cuda --out data/ref_cluster
fi
