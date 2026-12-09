#!/usr/bin/env bash
# H+(H2O)21 student sweep with the learned repulsive core (models.PairCore), 8 trainings side by side on one cpuonly
# node (9 cores each, pinned), then a stability test of every student (4 x 10 ps MD each, 1 core per run).
# Round 1b showed that fitting the short-range wall frames with the cosine network alone costs thermal accuracy; the
# core is zero on all thermal frames and carries the wall, and the descriptor sees no pair closer than the core
# radius (so wall frames stay near the thermal input range). Compared: sigma_w 1-3, force weighting off / 1 / 2
# eV/A, a lower learning rate (training spikes at the peak rate), random W (cosR), and the MLP. The no-core
# baseline is round 1c (local).
# Data as round 1c: GPU reference MD (two 300 K runs and the 400 K run, every 10th frame = 100 fs), the 300 K run s12
# held out whole, round-0 data every 2nd frame, short-range wall frames for training only.
#SBATCH --job-name=cluster_sweep
#SBATCH --account=<account>
#SBATCH --partition=cpuonly
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=76
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
common=(--data 'data/ref_cluster/hw21_T300_s1[01]_*.extxyz@::10' 'data/ref_cluster/hw21_T400_s13_*.extxyz@::10'
        'data/cluster/*.extxyz@::2' --train-only 'data/cluster_sr/*.extxyz'
        --holdout 'data/ref_cluster/hw21_T300_s12_*.extxyz@::25'
        --elements 1 8 --r-cut 6.0 --n-max 6 --l-max 4 --threads 9)
runs=(
    "cos_sw1_core       --kind cos  --sigma-w 1 --f-scale 2 --core"
    "cos_sw2_core       --kind cos  --sigma-w 2 --f-scale 2 --core"
    "cos_sw3_core       --kind cos  --sigma-w 3 --f-scale 2 --core"
    "cos_sw1_core_fs0   --kind cos  --sigma-w 1 --core"
    "cos_sw1_core_fs1   --kind cos  --sigma-w 1 --f-scale 1 --core"
    "cos_sw2_core_lr1   --kind cos  --sigma-w 2 --f-scale 2 --core --lr 1e-3"
    "cosR_sw2_core      --kind cosR --sigma-w 2 --f-scale 2 --core"
    "mlp_core           --kind mlp              --f-scale 2 --core"
)
names=()
export OMP_NUM_THREADS=9
for i in "${!runs[@]}"; do
    set -- ${runs[$i]}
    name=$1; shift
    names+=("$name")
    taskset -c $((9 * i))-$((9 * i + 8)) uv run --no-sync python -m photomlip.train "${common[@]}" "$@" \
        --out runs/sweep_cluster_$name > logs/sweep_cluster_${name}_$SLURM_JOB_ID.log 2>&1 &
done
wait
export OMP_NUM_THREADS=1
c=0
for name in "${names[@]}"; do
    out=data/sweep_cluster_md/$name
    for spec in "--T 300 --seed 40" "--T 300 --seed 41" "--T 400 --seed 42" "--T 300 --force-noise 0.03 --seed 43"; do
        taskset -c $c uv run --no-sync python scripts/student_md.py --model runs/sweep_cluster_$name/model.pt \
            --system cluster --ps 10 $spec --out $out > /dev/null 2>&1 &
        c=$(( (c + 1) % 72 ))
    done
done
wait
uv run --no-sync python scripts/diagnose.py runs/sweep_cluster_*
for name in "${names[@]}"; do
    echo "== stability $name"
    uv run --no-sync python scripts/stability.py data/sweep_cluster_md/$name/*.extxyz
done
