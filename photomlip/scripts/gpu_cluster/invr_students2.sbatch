#!/usr/bin/env bash
# 1/r students, round 2: in round 1 (gpu_cluster 55234, runs/invr_*) the number of kept PCA directions mattered far more than
# depth or net type: one-layer cosine val F 241 / 82 / 53.5 meV/A at K 128 / 256 / 512 (two-layer at K 256 74, MLP 84),
# although K 256 keeps 99.98 % of the variance; the stiff bond stretches move 1/r least but carry the largest forces.
# Here K up to the full 861 (P then a pure rotation), partial and full whitening at K 861 for comparison, width 2048,
# 400 epochs, the two-layer net and the MLP at K 512 / 861. lr-w ~ 256 / K as in photomlip.train.
#SBATCH --job-name=invr_students2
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
    "cos_K640                 --kind cos --lr 1e-3 --K 640 --lr-w 0.4"
    "cos_K768                 --kind cos --lr 1e-3 --K 768 --lr-w 0.33"
    "cos_K861                 --kind cos --lr 1e-3 --K 861 --lr-w 0.3"
    "cos_K861_h2048           --kind cos --lr 1e-3 --K 861 --lr-w 0.3 --h 2048"
    "cos_K861_pcp0.5          --kind cos --lr 1e-3 --K 861 --lr-w 0.3 --pc-power 0.5"
    "cos_K861_pcp1            --kind cos --lr 1e-3 --K 861 --lr-w 0.3 --pc-power 1"
    "cos_K861_ep400           --kind cos --lr 1e-3 --K 861 --lr-w 0.3 --epochs 400"
    "cos_K512_seed1           --kind cos --lr 1e-3 --K 512 --lr-w 0.5 --seed 1"
    "cos2L_K512               --kind cos2L --skip --sigma-w2 0.3 --lr 1e-3 --K 512 --lr-w 0.5"
    "cos2L_K861               --kind cos2L --skip --sigma-w2 0.3 --lr 1e-3 --K 861 --lr-w 0.3"
    "mlp_K512                 --kind mlp --lr 1e-3 --K 512"
    "mlp_K861                 --kind mlp --lr 1e-3 --K 861"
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
        --device cuda:$((i % 4)) --out runs/invr2_$name > logs/invr2_${name}_$SLURM_JOB_ID.log 2>&1 &
done
wait
for i in "${!runs[@]}"; do
    set -- ${runs[$i]}
    python3 -c "import json, sys; r = json.load(open('runs/invr2_$1/result.json')); print(f\"invr2_$1: val E {r['val']['E_rmse']:.1f} meV F {r['val']['F_rmse']:.1f} meV/A | test E {r['test']['E_rmse']:.1f} F {r['test']['F_rmse']:.1f} | {r['n']} | MAC {r['mac_per_molecule']}\")" 2>/dev/null || echo "invr2_$1: no result"
done
