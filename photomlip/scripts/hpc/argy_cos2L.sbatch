#!/usr/bin/env bash
# Li6PS5Cl (argyrodite): two cosine layers at the data and split of sweep 2 (cos n6l4 K 256 lr 3e-4: holdout F 51.4,
# val 57.5; MLP K 512 of sweep 1: holdout 46.4, val 50.1). Same fixes as cluster_cos2L.sbatch: W2 learning rate scaled like W's (--lr-w2 default 0.25),
# small second-layer init (--sigma-w2), skip readout of the first cosines (--skip), lower lr; clipping 50 as in sweep 2.
# 9 runs on one H100 node (2-3 per GPU).
#SBATCH --job-name=argy_cos2L
#SBATCH --account=<account>
#SBATCH --partition=gpu-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:4
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
common=(--data 'data/ref_argy/*.extxyz@::4' --holdout 'data/ref_argy_holdout/*.extxyz@::20'
        --elements 3 15 16 17 --core --f-scale 1.0 --clip 50 --sigma-w 1 --epochs 150 --r-cut 5.0 --n-max 6 --l-max 4
        --K 256 --lr 3e-4 --threads 14)
runs=(
    "cos2L_w2                  --kind cos2L"
    "cos2L_w2_s03              --kind cos2L --sigma-w2 0.3"
    "cos2L_w2_skip             --kind cos2L --skip"
    "cos2L_w2_skip_s03         --kind cos2L --skip --sigma-w2 0.3"
    "cos2L_w2_skip_s01         --kind cos2L --skip --sigma-w2 0.1"
    "cos2L_w2_s03_lr1e-4       --kind cos2L --sigma-w2 0.3 --lr 1e-4"
    "cos2L_w2_skip_s03_lr1e-4  --kind cos2L --skip --sigma-w2 0.3 --lr 1e-4"
    "cos2L_w2_skip_s03_h2_512  --kind cos2L --skip --sigma-w2 0.3 --h2 512"
    "cos_gpu                   --kind cos"
)
export OMP_NUM_THREADS=14
nvidia-smi --query-gpu=name,memory.total --format=csv
for i in "${!runs[@]}"; do
    set -- ${runs[$i]}
    name=$1; shift
    taskset -c $((14 * i))-$((14 * i + 13)) uv run --no-sync python -m photomlip.train "${common[@]}" "$@" \
        --device cuda:$((i % 4)) --out runs/cos2L_argy_$name > logs/cos2L_argy_${name}_$SLURM_JOB_ID.log 2>&1 &
done
wait
python3 scripts/runs_table.py runs/argy_sweep2_cos_n6l4_K256_lr3e-4 runs/argy_sweep1_mlp_n6l4_rc5_K512 runs/cos2L_argy_*
