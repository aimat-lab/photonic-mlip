#!/usr/bin/env bash
# H+(H2O)21 cluster, cosine students: the input-preconditioning result of argyrodite (gpu_cluster 55136: plain PCA instead
# of full whitening, holdout F 49.3 -> 41.3) tested here. Around the round-1 base (cos2L, skip, sigma_w2 0.1): pc-power
# 0.5, 0, -0.5; plain PCA of the raw (unstandardized) descriptor; plain PCA with the linear readout; plain PCA with sigma_w 0.5, a second seed (another split)
# and K 402 (all components); the one-layer net with pc-power 0.5 and 0; the MLP with plain PCA. Seed 0 (the round-1 split) unless
# noted. 12 runs on one node of the small partition.
#SBATCH --job-name=cluster_imp2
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
    "pcp0.5                    $best --pc-power 0.5"
    "pcp0                      $best --pc-power 0"
    "pcpm0.5                   $best --pc-power -0.5"
    "pcp0_raw                  $best --pc-power 0 --pc-raw"
    "pcp0_lin                  $best --pc-power 0 --lin"
    "pcp0_sw0.5                $best --pc-power 0 --sigma-w 0.5"
    "pcp0_seed1                $best --pc-power 0 --seed 1"
    "pcp0_K402                 $best --pc-power 0 --K 402 --lr-w 0.64"
    "cos1L_pcp0.5              --kind cos --pc-power 0.5"
    "cos1L_pcp0                --kind cos --pc-power 0"
    "mlp_pcp0                  --kind mlp --pc-power 0 --clip 0"
    "mlp_pcp0_seed1            --kind mlp --pc-power 0 --seed 1 --clip 0"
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
        --device cuda:$((i % 4)) --out runs/imp2_cluster_$name > logs/imp2_cluster_${name}_$SLURM_JOB_ID.log 2>&1 &
done
wait
.venv/bin/python scripts/runs_table.py runs/imp2_cluster_*
