#!/usr/bin/env bash
# Li6PS5Cl (argyrodite): final students on ALL active-learning data (hpc job 117867, rounds 0-11: teacher MD at
# ::4 plus the on-policy labels of every round and the short-range frames, as an AL round 12 would train), with the
# recipe found on the teacher-MD data alone (gpu_cluster 55147/55150): plain PCA of the raw descriptor (--pc-power 0
# --pc-raw), lr 3e-4, 150 epochs. Variants: one-layer K 256 (3 seeds), K 512 (2 seeds), K 512 + sigma_w 0.5, 300
# epochs; two-layer (skip, sigma_w2 0.1) K 256 (2 seeds) and K 512; MLP K 256 / K 512 as references. Holdout: the four
# separate teacher runs. 12 runs on one node.
#SBATCH --job-name=argy_final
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
        --elements 3 15 16 17 --core --f-scale 1.0 --clip 50 --sigma-w 1 --epochs 150 --r-cut 5.0 --n-max 6 --l-max 4
        --K 256 --lr 3e-4 --pc-power 0 --pc-raw)
two="--kind cos2L --skip --sigma-w2 0.1"
runs=(
    "cos1L_K256                --kind cos"
    "cos1L_K256_seed1          --kind cos --seed 1"
    "cos1L_K256_seed2          --kind cos --seed 2"
    "cos1L_K256_ep300          --kind cos --epochs 300"
    "cos1L_K512                --kind cos --K 512 --lr-w 0.5"
    "cos1L_K512_seed1          --kind cos --K 512 --lr-w 0.5 --seed 1"
    "cos1L_K512_sw0.5          --kind cos --K 512 --lr-w 0.5 --sigma-w 0.5"
    "cos2L_K256                $two"
    "cos2L_K256_seed1          $two --seed 1"
    "cos2L_K512                $two --K 512 --lr-w 0.5"
    "mlp_K256                  --kind mlp"
    "mlp_K512                  --kind mlp --K 512"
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
