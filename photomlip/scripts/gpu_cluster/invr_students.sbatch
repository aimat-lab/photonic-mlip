#!/usr/bin/env bash
# First 1/r students for biphenalenylidene -> dihydroperopyrene (photomlip.train_invr): 861 inverse distances, plain
# PCA of the raw descriptor to K, then a one-layer cosine net, a two-layer one (skip, sigma_w2 0.1 and 0.3) or the MLP
# reference, trained on the distillation data of the round-2 teacher (runs/perop_dist_T500: 15 ps per window,
# runs/perop_dist_T600: 5 ps per window; a frame every 25 fs; blocks of 1 ps to train / val / test). 12 runs on one node.
#SBATCH --job-name=invr_students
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
    "cos_lr1e-3               --kind cos --lr 1e-3"
    "cos_lr3e-4               --kind cos --lr 3e-4"
    "cos_sw0.5                --kind cos --lr 1e-3 --sigma-w 0.5"
    "cos_sw2                  --kind cos --lr 1e-3 --sigma-w 2"
    "cos_K128                 --kind cos --lr 1e-3 --K 128 --lr-w 2"
    "cos_K512                 --kind cos --lr 1e-3 --K 512 --lr-w 0.5"
    "cos_b128                 --kind cos --lr 2e-3 --batch 128"
    "cos2L_lr1e-3             $two --lr 1e-3"
    "cos2L_lr3e-4             $two --lr 3e-4"
    "cos2L_s03                --kind cos2L --skip --sigma-w2 0.3 --lr 1e-3"
    "mlp_lr1e-3               --kind mlp --lr 1e-3"
    "mlp_lr3e-4               --kind mlp --lr 3e-4"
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
        --device cuda:$((i % 4)) --out runs/invr_$name > logs/invr_${name}_$SLURM_JOB_ID.log 2>&1 &
done
wait
for i in "${!runs[@]}"; do
    set -- ${runs[$i]}
    python3 -c "import json, sys; r = json.load(open('runs/invr_$1/result.json')); print(f\"invr_$1: val E {r['val']['E_rmse']:.1f} meV F {r['val']['F_rmse']:.1f} meV/A | test E {r['test']['E_rmse']:.1f} F {r['test']['F_rmse']:.1f} | {r['n']} | MAC {r['mac_per_molecule']}\")" 2>/dev/null || echo "invr_$1: no result"
done
