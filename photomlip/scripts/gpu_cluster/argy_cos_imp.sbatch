#!/usr/bin/env bash
# Li6PS5Cl (argyrodite): can the cosine students close the gap to the MLP? In round 2 (gpu_cluster 55092) every cos2L
# variant stalled at a training loss of ~2.2e-3 (holdout F 48.5-52 meV/A) while the MLP at the same settings fit the
# training set ~24x better (loss 9e-5, holdout 35.7): the cosine nets underfit. Single changes against that, around
# the round-1 base (cos2L, skip, sigma_w2 0.1): partial whitening of the inputs (--pc-power 0.5 / 0), fewer inputs
# (K 128), a linear readout of the descriptor (--lin), a wider first layer (h 2048; h 4096 with h2 512), batch 16,
# faster readouts (lr 1e-3 with the frequencies' steps kept: lr-w 0.3; lr-a 3); the one-layer net with partial
# whitening and with h 4096; and a second MLP seed. 12 runs on one 4-GPU node of the small partition.
#SBATCH --job-name=argy_cos_imp
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --gres=gpu:4
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
common=(--data 'data/ref_argy/*.extxyz@::4' --holdout 'data/ref_argy_holdout/*.extxyz@::20'
        --elements 3 15 16 17 --core --f-scale 1.0 --clip 50 --sigma-w 1 --epochs 150 --r-cut 5.0 --n-max 6 --l-max 4
        --K 256 --lr 3e-4)
best="--kind cos2L --skip --sigma-w2 0.1"
runs=(
    "mlp_seed1                 --kind mlp --seed 1"
    "pcp0.5                    $best --pc-power 0.5"
    "pcp0                      $best --pc-power 0"
    "K128                      $best --K 128 --lr-w 2"
    "lin                       $best --lin"
    "h2048                     $best --h 2048 --h2 1024"
    "h4096_h2_512              $best --h 4096 --h2 512"
    "b16                       $best --batch 16 --lr 6e-4"
    "lr1e-3_lrw0.3             $best --lr 1e-3 --lr-w 0.3"
    "lra3                      $best --lr-a 3"
    "cos1L_pcp0.5              --kind cos --pc-power 0.5"
    "cos1L_h4096               --kind cos --h 4096 --lr-a 0.25"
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
        --device cuda:$((i % 4)) --out runs/cosimp_argy_$name > logs/cosimp_argy_${name}_$SLURM_JOB_ID.log 2>&1 &
done
wait
.venv/bin/python scripts/runs_table.py runs/cosimp_argy_*
