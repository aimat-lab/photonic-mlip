#!/usr/bin/env bash
# Li6PS5Cl (argyrodite): second round of two-cosine-layer tests, around the best of round 1 (job 121339: --skip
# --sigma-w2 0.1, holdout F 49.3, val 54.7; one layer 51.4 / 57.5; MLP K 512 46.4 / 50.1). Same variations as
# cluster_cos2L_opt.sbatch, and an MLP at K 256 (equal input width; the sweep-1 MLP had K 512). 12 runs on one node.
# gpu_cluster copy of scripts/hpc/argy_cos2L_opt.sbatch (same runs): one RTX 4090 node of the small partition (4 GPUs, 64 threads).
#SBATCH --job-name=argy_cos2L_opt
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
    "skip_s01_seed1            $best --seed 1"
    "skip_s01_seed2            $best --seed 2"
    "skip_s005                 --kind cos2L --skip --sigma-w2 0.05"
    "skip_s02                  --kind cos2L --skip --sigma-w2 0.2"
    "skip_s01_lrw2_0.08        $best --lr-w2 0.08"
    "skip_s01_lrw2_0.75        $best --lr-w2 0.75"
    "skip_s01_sw0.5            $best --sigma-w 0.5"
    "skip_s01_sw2              $best --sigma-w 2"
    "skip_s01_h2_512           $best --h2 512"
    "skip_s01_h2_2048          $best --h2 2048"
    "skip_s01_ep2x             $best --epochs 300"
    "mlp_K256                  --kind mlp"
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
        --device cuda:$((i % 4)) --out runs/cos2L_opt_argy_$name > logs/cos2L_opt_argy_${name}_$SLURM_JOB_ID.log 2>&1 &
done
wait
.venv/bin/python scripts/runs_table.py runs/cos2L_opt_argy_*
