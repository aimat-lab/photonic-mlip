#!/usr/bin/env bash
# Argyrodite final students, 300 epochs (argy_final.sbatch: 300 epochs gave the one-layer K 256 net 40.2 against
# 44.8 meV/A at 150): two-layer K 512 (2 seeds), one-layer K 512, two-layer K 256, MLP K 512 as the reference. Same data
# and recipe as argy_final.sbatch. 5 runs on one node.
#SBATCH --job-name=argy_ep300
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --gres=gpu:4
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
lab=(al/argyrodite/r*/lab/*.extxyz)
echo "${#lab[@]} on-policy label files"
common=(--data 'data/ref_argy/*.extxyz@::4' --holdout 'data/ref_argy_holdout/*.extxyz@::20'
        --train-only data/argy_sr/*.extxyz "${lab[@]}"
        --elements 3 15 16 17 --core --f-scale 1.0 --clip 50 --sigma-w 1 --epochs 300 --r-cut 5.0 --n-max 6 --l-max 4
        --K 256 --lr 3e-4 --pc-power 0 --pc-raw)
two="--kind cos2L --skip --sigma-w2 0.1"
runs=(
    "cos2L_K512_ep300          $two --K 512 --lr-w 0.5"
    "cos2L_K512_ep300_seed1    $two --K 512 --lr-w 0.5 --seed 1"
    "cos1L_K512_ep300          --kind cos --K 512 --lr-w 0.5"
    "cos2L_K256_ep300          $two"
    "mlp_K512_ep300            --kind mlp --K 512"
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
        --device cuda:$((i % 4)) --out runs/argy_final_$name > logs/argy_final_${name}_$SLURM_JOB_ID.log 2>&1 &
done
wait
.venv/bin/python scripts/runs_table.py runs/argy_final_*
