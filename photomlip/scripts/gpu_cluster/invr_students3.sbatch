#!/usr/bin/env bash
# 1/r students, round 3: round 2 (gpu_cluster 55257, runs/invr3_*) saturated in K at ~512 (one-layer val F 53 at K 512-861),
# showed 400 epochs (46.9 at K 861) and the second layer (45.7 at K 512) as the levers, raw PCA ahead of (partial)
# whitening and the MLP far behind (69). Train and val errors are close, so capacity and training length, not data.
# Here at K 512: 400 / 800 epochs, width 2048 / 4096, lr 2e-3, the two-layer net with 400 epochs and sigma_w2 0.5.
#SBATCH --job-name=invr_students3
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --gres=gpu:4
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
common=(--data 'runs/perop_dist_T500/*.extxyz' 'runs/perop_dist_T600/*.extxyz' --epochs 200 --K 256 --h 1024)
two="--kind cos2L --skip --sigma-w2 0.1"
runs=(
    "cos_ep400                --kind cos --lr 1e-3 --K 512 --lr-w 0.5 --epochs 400"
    "cos_ep800                --kind cos --lr 1e-3 --K 512 --lr-w 0.5 --epochs 800"
    "cos_ep400_lr2e-3         --kind cos --lr 2e-3 --K 512 --lr-w 0.5 --epochs 400"
    "cos_h2048_ep400          --kind cos --lr 1e-3 --K 512 --lr-w 0.5 --epochs 400 --h 2048 --lr-a 0.5"
    "cos_h4096_ep400          --kind cos --lr 1e-3 --K 512 --lr-w 0.5 --epochs 400 --h 4096 --lr-a 0.25"
    "cos_ep400_seed1          --kind cos --lr 1e-3 --K 512 --lr-w 0.5 --epochs 400 --seed 1"
    "cos2L_ep400              --kind cos2L --skip --sigma-w2 0.3 --lr 1e-3 --K 512 --lr-w 0.5 --epochs 400"
    "cos2L_ep800              --kind cos2L --skip --sigma-w2 0.3 --lr 1e-3 --K 512 --lr-w 0.5 --epochs 800"
    "cos2L_s05_ep400          --kind cos2L --skip --sigma-w2 0.5 --lr 1e-3 --K 512 --lr-w 0.5 --epochs 400"
    "cos2L_ep400_seed1        --kind cos2L --skip --sigma-w2 0.3 --lr 1e-3 --K 512 --lr-w 0.5 --epochs 400 --seed 1"
    "cos2L_h2048_ep400        --kind cos2L --skip --sigma-w2 0.3 --lr 1e-3 --K 512 --lr-w 0.5 --epochs 400 --h 2048 --lr-a 0.5"
    "mlp_ep400                --kind mlp --lr 1e-3 --K 512 --epochs 400"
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
    taskset -c $mine .venv/bin/python -m photomlip.train_invr "${common[@]}" "$@" --threads $per \
        --device cuda:$((i % 4)) --out runs/invr3_$name > logs/invr3_${name}_$SLURM_JOB_ID.log 2>&1 &
done
wait
for i in "${!runs[@]}"; do
    set -- ${runs[$i]}
    python3 -c "import json, sys; r = json.load(open('runs/invr3_$1/result.json')); print(f\"invr3_$1: val E {r['val']['E_rmse']:.1f} meV F {r['val']['F_rmse']:.1f} meV/A | test E {r['test']['E_rmse']:.1f} F {r['test']['F_rmse']:.1f} | {r['n']} | MAC {r['mac_per_molecule']}\")" 2>/dev/null || echo "invr3_$1: no result"
done
