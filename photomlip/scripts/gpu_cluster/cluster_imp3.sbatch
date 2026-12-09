#!/usr/bin/env bash
# H+(H2O)21 cluster, cosine students, round 3: raw-descriptor PCA (--pc-power 0 --pc-raw), the best input
# preconditioning for argyrodite (gpu_cluster 55140), gave val F 74.8 / holdout 149 here in round 2 (plain PCA of the
# standardized descriptor 65.5 / 239, whitening 76.4 / 177; MLP with plain PCA 49.4 / 148), i.e. within the split noise.
# Seeds 1 and 2 (other splits) for raw PCA, plain PCA and the MLPs, so each split has the full comparison (whitened
# cos2L seeds 1 / 2 exist from gpu_cluster 55091); raw PCA with lin, with partial whitening and with sigma_w 0.5; the
# one-layer net with raw PCA (seeds 0 and 1) and with plain PCA (seed 1). 12 runs on one node.
#SBATCH --job-name=cluster_imp3
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --gres=gpu:4
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
common=(--data 'data/ref_cluster/hw21_T300_s1[01]_*.extxyz@::10' 'data/ref_cluster/hw21_T400_s13_*.extxyz@::10'
        'data/cluster/*.extxyz@::2'
        --train-only 'data/cluster_sr/*.extxyz' 'data/cluster_r3/*.extxyz' 'data/cluster_r4/*.extxyz'
        'al/cluster/r00/lab/*_s1000[0-6]?_omol-0.extxyz'
        --holdout 'data/ref_cluster/hw21_T300_s12_*.extxyz@::25' 'al/cluster/r00/lab/*_s10007?_omol-0.extxyz'
        --elements 1 8 --r-cut 6.0 --n-max 6 --l-max 4 --core --f-scale 0.5 --lr 1e-3 --sigma-w 1 --K 256 --clip 50)
best="--kind cos2L --skip --sigma-w2 0.1"
runs=(
    "raw_seed1                 $best --pc-power 0 --pc-raw --seed 1"
    "raw_seed2                 $best --pc-power 0 --pc-raw --seed 2"
    "pcp0_seed2                $best --pc-power 0 --seed 2"
    "raw_lin                   $best --pc-power 0 --pc-raw --lin"
    "raw_pcp0.5                $best --pc-power 0.5 --pc-raw"
    "raw_sw0.5                 $best --pc-power 0 --pc-raw --sigma-w 0.5"
    "cos1L_raw                 --kind cos --pc-power 0 --pc-raw"
    "cos1L_raw_seed1           --kind cos --pc-power 0 --pc-raw --seed 1"
    "cos1L_pcp0_seed1          --kind cos --pc-power 0 --seed 1"
    "mlp_raw                   --kind mlp --pc-power 0 --pc-raw --clip 0"
    "mlp_raw_seed1             --kind mlp --pc-power 0 --pc-raw --seed 1 --clip 0"
    "mlp_pcp0_seed2            --kind mlp --pc-power 0 --seed 2 --clip 0"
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
        --device cuda:$((i % 4)) --out runs/imp3_cluster_$name > logs/imp3_cluster_${name}_$SLURM_JOB_ID.log 2>&1 &
done
wait
.venv/bin/python scripts/runs_table.py runs/imp3_cluster_*
