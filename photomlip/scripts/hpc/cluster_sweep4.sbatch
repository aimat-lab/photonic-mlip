#!/usr/bin/env bash
# H+(H2O)21 sweep 4: cosine-student capacity on the active-learning data. Round 0 of the active learning showed the
# students' own MD reaching bent water (H-O-H down to ~57 deg) and over-compact clusters, 5-10 eV above the teacher's
# 300 K energies, i.e. spurious low-energy basins. The capacity question is whether a cosine net can cover those
# regions and stay accurate on thermal ones. Data: the AL base data + round-0 labels of members 0-6; held out: the
# teacher's s12 run (thermal) and the round-0 labels of member 7 (on-policy, distorted). Sweep 3 found K 256 better
# than 128, and wider nets worse, probably because with Adam the readout's effective step grows with h (--lr-a).
# Runs on one GPU node, two trainings per A100 (--device cuda), or on CPU cores when DEVICE=cpu.
#SBATCH --job-name=cluster_sweep4
#SBATCH --account=<account>
#SBATCH --partition=accelerated
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=76
#SBATCH --gres=gpu:4
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
DEVICE=${DEVICE:-cuda}
common=(--data 'data/ref_cluster/hw21_T300_s1[01]_*.extxyz@::10' 'data/ref_cluster/hw21_T400_s13_*.extxyz@::10'
        'data/cluster/*.extxyz@::2'
        --train-only 'data/cluster_sr/*.extxyz' 'data/cluster_r3/*.extxyz' 'data/cluster_r4/*.extxyz'
        'al/cluster/r00/lab/*_s1000[0-6]?_omol-0.extxyz'
        --holdout 'data/ref_cluster/hw21_T300_s12_*.extxyz@::25' 'al/cluster/r00/lab/*_s10007?_omol-0.extxyz'
        --elements 1 8 --r-cut 6.0 --n-max 6 --l-max 4 --core --f-scale 0.5 --lr 1e-3 --sigma-w 1 --threads 9)
runs=(
    "cos_K256                 --kind cos --K 256"
    "cos_K402                 --kind cos --K 402"
    "cos_K256_h2048_lra05     --kind cos --K 256 --h 2048 --lr-a 0.5"
    "cos_K256_h4096_lra025    --kind cos --K 256 --h 4096 --lr-a 0.25"
    "cos_K256_lra05           --kind cos --K 256 --lr-a 0.5"
    "cos_K256_ep400           --kind cos --K 256 --epochs 400"
    "cos2L_K256               --kind cos2L --K 256"
    "mlp_K256                 --kind mlp --K 256"
)
export OMP_NUM_THREADS=9
for i in "${!runs[@]}"; do
    set -- ${runs[$i]}
    name=$1; shift
    dev=cpu; [ "$DEVICE" = cuda ] && dev=cuda:$((i % 4))
    taskset -c $((9 * i))-$((9 * i + 8)) uv run --no-sync python -m photomlip.train "${common[@]}" "$@" --device $dev \
        --out runs/sweep4_cluster_$name > logs/sweep4_cluster_${name}_$SLURM_JOB_ID.log 2>&1 &
done
wait
python3 scripts/runs_table.py runs/sweep4_cluster_*
for f in logs/sweep4_cluster_*_$SLURM_JOB_ID.log; do echo "== $f"; grep -E '^holdout' "$f"; done
