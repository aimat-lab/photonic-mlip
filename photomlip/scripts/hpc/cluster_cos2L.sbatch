#!/usr/bin/env bash
# H+(H2O)21: two cosine layers at the data and split of sweep 4 (val F: cos K 256 92.6, MLP 52.9; the plain cos2L
# diverged: 483). Fixes tried: the W2 learning rate scaled like W's (--lr-w2, default lr_w K / h = 0.25, so W2's
# phases move as fast as W's; before, each phase of the second layer moved ~4x faster), a small second-layer init
# (--sigma-w2: layer 2 starts nearly linear in the first cosines), a skip readout of the first cosines (--skip: the
# start contains the one-layer net), a lower lr, and gradient clipping (50, as for the argyrodite). Two controls: the
# one-layer net with clipping at lr 1e-3 and at 3e-4. 10 runs on one H100 node (2-3 per GPU).
#SBATCH --job-name=cluster_cos2L
#SBATCH --account=<account>
#SBATCH --partition=gpu-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=gpu:4
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
common=(--data 'data/ref_cluster/hw21_T300_s1[01]_*.extxyz@::10' 'data/ref_cluster/hw21_T400_s13_*.extxyz@::10'
        'data/cluster/*.extxyz@::2'
        --train-only 'data/cluster_sr/*.extxyz' 'data/cluster_r3/*.extxyz' 'data/cluster_r4/*.extxyz'
        'al/cluster/r00/lab/*_s1000[0-6]?_omol-0.extxyz'
        --holdout 'data/ref_cluster/hw21_T300_s12_*.extxyz@::25' 'al/cluster/r00/lab/*_s10007?_omol-0.extxyz'
        --elements 1 8 --r-cut 6.0 --n-max 6 --l-max 4 --core --f-scale 0.5 --lr 1e-3 --sigma-w 1 --K 256 --clip 50
        --threads 12)
runs=(
    "cos2L_w2                  --kind cos2L"
    "cos2L_w2_s03              --kind cos2L --sigma-w2 0.3"
    "cos2L_w2_skip             --kind cos2L --skip"
    "cos2L_w2_skip_s03         --kind cos2L --skip --sigma-w2 0.3"
    "cos2L_w2_skip_s01         --kind cos2L --skip --sigma-w2 0.1"
    "cos2L_w2_s03_lr3e-4       --kind cos2L --sigma-w2 0.3 --lr 3e-4"
    "cos2L_w2_skip_s03_lr3e-4  --kind cos2L --skip --sigma-w2 0.3 --lr 3e-4"
    "cos2L_w2_skip_s03_h2_512  --kind cos2L --skip --sigma-w2 0.3 --h2 512"
    "cos_clip50                --kind cos"
    "cos_clip50_lr3e-4         --kind cos --lr 3e-4"
)
export OMP_NUM_THREADS=12
nvidia-smi --query-gpu=name,memory.total --format=csv
for i in "${!runs[@]}"; do
    set -- ${runs[$i]}
    name=$1; shift
    taskset -c $((12 * i))-$((12 * i + 11)) uv run --no-sync python -m photomlip.train "${common[@]}" "$@" \
        --device cuda:$((i % 4)) --out runs/cos2L_cluster_$name > logs/cos2L_cluster_${name}_$SLURM_JOB_ID.log 2>&1 &
done
wait
python3 scripts/runs_table.py runs/sweep4_cluster_cos_K256 runs/sweep4_cluster_mlp_K256 runs/sweep4_cluster_cos2L_K256 \
    runs/cos2L_cluster_*
