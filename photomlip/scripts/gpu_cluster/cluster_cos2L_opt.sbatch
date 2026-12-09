#!/usr/bin/env bash
# H+(H2O)21: second round of two-cosine-layer tests, around the best of round 1 (job 121338: --skip --sigma-w2 0.1,
# val F 76.4, holdout 177.3; one layer 88.2 / 188.5; MLP 52.9 / 192.8). Two more seeds of the best (noise), second-layer
# init 0.05 / 0.2, W2 learning-rate factor 0.08 / 0.75 (default lr_w K / h = 0.25), first-layer frequency scale 0.5 / 2,
# second width 512 / 2048, twice the epochs, and a second seed of the sweep-4 MLP (unclipped, as there). 12 runs on one 4-GPU node; each run gets its
# own slice of the CPUs the job was given (round 1 pinned fixed ranges, two of which were not in the job's set).
# gpu_cluster copy of scripts/hpc/cluster_cos2L_opt.sbatch (same runs): one RTX 4090 node of the small partition (4 GPUs, 64 threads).
#SBATCH --job-name=cluster_cos2L_opt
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
    "skip_s01_seed1            $best --seed 1"
    "skip_s01_seed2            $best --seed 2"
    "skip_s005                 --kind cos2L --skip --sigma-w2 0.05"
    "skip_s02                  --kind cos2L --skip --sigma-w2 0.2"
    "skip_s01_lrw2_0.08        $best --lr-w2 0.08"
    "skip_s01_lrw2_0.75        $best --lr-w2 0.75"
    "skip_s01_sw0.5            $best --sigma-w 0.5"
    "skip_s01_sw2              $best --sigma-w 2"
    "skip_s01_h2_512           $best --h2 512"
    "skip_s01_h2_2048          $best --h2 2048"
    "skip_s01_ep2x             $best --epochs 400"
    "mlp_seed1                 --kind mlp --seed 1 --clip 0"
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
        --device cuda:$((i % 4)) --out runs/cos2L_opt_cluster_$name > logs/cos2L_opt_cluster_${name}_$SLURM_JOB_ID.log 2>&1 &
done
wait
.venv/bin/python scripts/runs_table.py runs/cos2L_opt_cluster_*
