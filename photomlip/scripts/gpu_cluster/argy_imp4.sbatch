#!/usr/bin/env bash
# Li6PS5Cl (argyrodite), cosine students, round 4 of the improvements: with plain PCA of the raw descriptor
# (--pc-power 0 --pc-raw) round 3 (gpu_cluster 55147) put the one-layer net level with the two-layer one (holdout F 33.4 / 33.2
# vs 33.2-33.5 over three seeds; MLP 29.8 / 29.9), and K 512 took the two-layer net to 31.5. Here the one-layer recipe:
# K 384 / 512 (two seeds) / 768, sigma_w 0.5 (alone and with K 512), width h 2048; references: the two-layer net at
# K 512 (seed 1, and with sigma_w 0.5) and K 768, the MLP at K 512. 12 runs on one node.
#SBATCH --job-name=argy_imp4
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
    "cos1L_K384                --kind cos --pc-power 0 --pc-raw --K 384 --lr-w 0.67"
    "cos1L_K512                --kind cos --pc-power 0 --pc-raw --K 512 --lr-w 0.5"
    "cos1L_K512_seed1          --kind cos --pc-power 0 --pc-raw --K 512 --lr-w 0.5 --seed 1"
    "cos1L_K768                --kind cos --pc-power 0 --pc-raw --K 768 --lr-w 0.33"
    "cos1L_sw0.5               --kind cos --pc-power 0 --pc-raw --sigma-w 0.5"
    "cos1L_K512_sw0.5          --kind cos --pc-power 0 --pc-raw --K 512 --lr-w 0.5 --sigma-w 0.5"
    "cos1L_h2048               --kind cos --pc-power 0 --pc-raw --h 2048"
    "cos2L_K512_seed1          $best --pc-power 0 --pc-raw --K 512 --lr-w 0.5 --seed 1"
    "cos2L_K512_sw0.5          $best --pc-power 0 --pc-raw --K 512 --lr-w 0.5 --sigma-w 0.5"
    "cos2L_K768                $best --pc-power 0 --pc-raw --K 768 --lr-w 0.33"
    "mlp_K512                  --kind mlp --pc-power 0 --pc-raw --K 512"
    "mlp_K512_seed1            --kind mlp --pc-power 0 --pc-raw --K 512 --seed 1"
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
        --device cuda:$((i % 4)) --out runs/imp4_argy_$name > logs/imp4_argy_${name}_$SLURM_JOB_ID.log 2>&1 &
done
wait
.venv/bin/python scripts/runs_table.py runs/imp4_argy_*
