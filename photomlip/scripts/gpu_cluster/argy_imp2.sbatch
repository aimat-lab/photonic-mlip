#!/usr/bin/env bash
# Li6PS5Cl (argyrodite), cosine students, round 2 of the improvements: in round 1 (gpu_cluster 55136) only the input
# preconditioning helped (holdout F: full whitening 49.3, --pc-power 0.5 44.9, plain PCA 41.3; MLP 35.5), the linear
# readout a bit (45.2); width, K 128, batch 16 and lr splits did not. Here: stronger emphasis of the leading components
# (pc-power -0.5, -1), plain PCA of the raw (unstandardized) descriptor, plain PCA with the linear readout, sigma_w 0.5, K 512, twice the epochs and a second seed,
# the one-layer net with plain PCA (also with lin), and the MLP with plain PCA (the fair reference). 12 runs, one node.
#SBATCH --job-name=argy_imp2
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --gres=gpu:4
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
common=(--data 'data/ref_argy/*.extxyz@::4' --holdout 'data/ref_argy_holdout/*.extxyz@::20'
        --elements 3 15 16 17 --core --f-scale 1.0 --clip 50 --sigma-w 1 --epochs 150 --r-cut 5.0 --n-max 6 --l-max 4
        --K 256 --lr 3e-4)
best="--kind cos2L --skip --sigma-w2 0.1"
runs=(
    "pcp0_seed1                $best --pc-power 0 --seed 1"
    "pcpm0.5                   $best --pc-power -0.5"
    "pcpm1                     $best --pc-power -1"
    "pcp0_lin                  $best --pc-power 0 --lin"
    "pcp0_sw0.5                $best --pc-power 0 --sigma-w 0.5"
    "pcp0_raw                  $best --pc-power 0 --pc-raw"
    "pcp0_K512                 $best --pc-power 0 --K 512 --lr-w 0.5"
    "pcp0_ep2x                 $best --pc-power 0 --epochs 300"
    "cos1L_pcp0                --kind cos --pc-power 0"
    "cos1L_pcp0_lin            --kind cos --pc-power 0 --lin"
    "mlp_pcp0                  --kind mlp --pc-power 0"
    "mlp_pcp0_seed1            --kind mlp --pc-power 0 --seed 1"
)
cpus=($(python3 -c "import os; print(*sorted(os.sched_getaffinity(0)))"))
per=$(( ${#cpus[@]} / ${#runs[@]} ))
export OMP_NUM_THREADS=$per
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "${#cpus[@]} CPUs, $per per run"
for i in "${!runs[@]}"; do
    set -- ${runs[$i]}
    name=$1; shift
    mine=$(IFS=,; echo "${cpus[*]:$((per * i)):$per}")
    taskset -c $mine .venv/bin/python -m photomlip.train "${common[@]}" "$@" --threads $per \
        --device cuda:$((i % 4)) --out runs/imp2_argy_$name > logs/imp2_argy_${name}_$SLURM_JOB_ID.log 2>&1 &
done
wait
.venv/bin/python scripts/runs_table.py runs/imp2_argy_*
