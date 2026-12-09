#!/usr/bin/env bash
# Li6PS5Cl (argyrodite) sweep 2: stable training of the cosine students. In sweep 1 (lr 1e-3) every cosine student
# diverged during the one-cycle warm-up (K 1524 reached 133 meV/A after epoch 0, then grew to > 2 eV/A; the wider K,
# the faster), while the MLP reached 50 meV/A. With whitened inputs Adam moves every W_jk by ~lr per step, so each phase
# moves ~K * lr: here lower lr and the W learning rate scaled as 256/K (--lr-w). Same data and split as sweep 1.
# Also runs as a CPU step inside another allocation: DEVICE=cpu bash scripts/hpc/argy_sweep2.sbatch (~1 min/epoch).
#SBATCH --job-name=argy_sweep2
#SBATCH --account=<account>
#SBATCH --partition=accelerated
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=76
#SBATCH --gres=gpu:4
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
common=(--data 'data/ref_argy/*.extxyz@::4' --holdout 'data/ref_argy_holdout/*.extxyz@::20'
        --elements 3 15 16 17 --core --f-scale 1.0 --clip 50 --sigma-w 1 --epochs 150 --threads 9)
runs=(
    "cos_n6l4_K256_lr3e-4             --kind cos --n-max 6 --l-max 4 --K 256  --lr 3e-4"
    "cos_n6l4_K512_lr3e-4_w0.5        --kind cos --n-max 6 --l-max 4 --K 512  --lr 3e-4 --lr-w 0.5"
    "cos_n6l4_K512_lr1e-4_w0.5        --kind cos --n-max 6 --l-max 4 --K 512  --lr 1e-4 --lr-w 0.5"
    "cos_n6l4_K1524_lr3e-4_w0.17      --kind cos --n-max 6 --l-max 4 --K 1524 --lr 3e-4 --lr-w 0.17"
    "cos_n6l4_K1524_lr1e-4_w0.17      --kind cos --n-max 6 --l-max 4 --K 1524 --lr 1e-4 --lr-w 0.17"
    "cos_n8l6_K1024_lr3e-4_w0.25      --kind cos --n-max 8 --l-max 6 --K 1024 --lr 3e-4 --lr-w 0.25"
    "cos_n8l6_K3728_lr3e-4_w0.07      --kind cos --n-max 8 --l-max 6 --K 3728 --lr 3e-4 --lr-w 0.07"
    "cos_n6l4_K512_h2048_lr3e-4_w0.5  --kind cos --n-max 6 --l-max 4 --K 512  --lr 3e-4 --lr-w 0.5 --h 2048 --lr-a 0.5"
)
export OMP_NUM_THREADS=9
[ "${DEVICE:-cuda}" = cuda ] && nvidia-smi --query-gpu=name,memory.total --format=csv
for i in "${!runs[@]}"; do
    set -- ${runs[$i]}
    name=$1; shift
    uv run --no-sync python -m photomlip.train "${common[@]}" --r-cut 5.0 "$@" --device $([ "${DEVICE:-cuda}" = cpu ] && echo cpu || echo cuda:$((i % 4))) \
        --out runs/argy_sweep2_$name > logs/argy_sweep2_${name}_$SLURM_JOB_ID.log 2>&1 &
done
wait
python3 scripts/runs_table.py runs/argy_sweep2_*
for f in logs/argy_sweep2_*_$SLURM_JOB_ID.log; do echo "== $f"; grep -E '^holdout' "$f"; done
