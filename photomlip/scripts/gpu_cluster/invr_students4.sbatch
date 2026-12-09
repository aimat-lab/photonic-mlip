#!/usr/bin/env bash
# 1/r students, round 4: the 800-epoch students of round 3 overfit (one-layer train 31 / val 45, two-layer 17 / 42 meV/A),
# so this adds runs/perop_dist2_T500 (gpu_cluster 55275: same windows, Langevin seed 1, 30 ps per window, ~2.5x the frames).
# The new files come after the old ones in --data, so the old files keep their train/val/test blocks (block_split draws
# in file order with seed 0) and the old test blocks stay comparable with round 3. K 512 unless noted.
#SBATCH --job-name=invr_students4
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --gres=gpu:4
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
common=(--data 'runs/perop_dist_T500/*.extxyz' 'runs/perop_dist_T600/*.extxyz' 'runs/perop_dist2_T500/*.extxyz'
        --K 512 --h 1024 --lr 1e-3 --lr-w 0.5)
two="--kind cos2L --skip --sigma-w2 0.3"
runs=(
    "cos_ep400                --kind cos --epochs 400"
    "cos_ep800                --kind cos --epochs 800"
    "cos_K861_ep400           --kind cos --epochs 400 --K 861"
    "cos2L_ep400              $two --epochs 400"
    "cos2L_ep800              $two --epochs 800"
    "cos2L_K861_ep400         $two --epochs 400 --K 861"
    "mlp_ep400                --kind mlp --epochs 400"
    "mlp_ep800                --kind mlp --epochs 800"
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
        --device cuda:$((i % 4)) --out runs/invr4_$name > logs/invr4_${name}_$SLURM_JOB_ID.log 2>&1 &
done
wait
for i in "${!runs[@]}"; do
    set -- ${runs[$i]}
    python3 -c "import json, sys; r = json.load(open('runs/invr4_$1/result.json')); print(f\"invr4_$1: val E {r['val']['E_rmse']:.1f} meV F {r['val']['F_rmse']:.1f} meV/A | test E {r['test']['E_rmse']:.1f} F {r['test']['F_rmse']:.1f} | {r['n']} | MAC {r['mac_per_molecule']}\")" 2>/dev/null || echo "invr4_$1: no result"
done
