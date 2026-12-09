#!/usr/bin/env bash
# H+(H2O)21 sweep 2, 8 trainings side by side on one cpuonly node (9 cores each, pinned), then 4 x 10 ps stability MD
# per student. Sweep 1 (job 5221034): with core + distance floor all cosine students were stable; thermal accuracy
# improved with stronger down-weighting of high-force frames (f-scale off 225, 2: 170, 1: 105 meV/A on the held-out
# run), with a lower learning rate (195 -> 149) and with smaller sigma_w. Here: those trends pushed further, plus
# on-policy frames (teacher-labelled, forces <= 15 eV/A) from the MD of two earlier cosine students (sweep 1 best and
# round 1c), for training only. One diagnostic run without wall or on-policy frames (and no core) measures what the
# wall costs in thermal accuracy; the MLP without core is the best digital student so far (59 meV/A, round 1c).
#SBATCH --job-name=cluster_sweep2
#SBATCH --account=<account>
#SBATCH --partition=cpuonly
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=76
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
thermal=(--data 'data/ref_cluster/hw21_T300_s1[01]_*.extxyz@::10' 'data/ref_cluster/hw21_T400_s13_*.extxyz@::10'
         'data/cluster/*.extxyz@::2' --holdout 'data/ref_cluster/hw21_T300_s12_*.extxyz@::25'
         --elements 1 8 --r-cut 6.0 --n-max 6 --l-max 4 --threads 9)
extra=(--train-only 'data/cluster_sr/*.extxyz' 'data/cluster_r3/*.extxyz' 'data/cluster_r4/*.extxyz')
runs=(
    "cos_sw1_core_fs1_op         --kind cos --sigma-w 1   --f-scale 1   --core"
    "cos_sw1_core_fs05_op        --kind cos --sigma-w 1   --f-scale 0.5 --core"
    "cos_sw1_core_fs1_lr1_op     --kind cos --sigma-w 1   --f-scale 1   --core --lr 1e-3"
    "cos_sw1_core_fs05_lr1_op    --kind cos --sigma-w 1   --f-scale 0.5 --core --lr 1e-3"
    "cos_sw1_core_fs1_lr05_op    --kind cos --sigma-w 1   --f-scale 1   --core --lr 5e-4"
    "cos_sw07_core_fs1_lr1_op    --kind cos --sigma-w 0.7 --f-scale 1   --core --lr 1e-3"
    "cos_sw1_thermal_only_lr1    --kind cos --sigma-w 1   --f-scale 1   --lr 1e-3"
    "mlp_fs1_lr1_op              --kind mlp               --f-scale 1   --lr 1e-3"
)
names=()
export OMP_NUM_THREADS=9
for i in "${!runs[@]}"; do
    set -- ${runs[$i]}
    name=$1; shift
    names+=("$name")
    case $name in *thermal_only*) more=() ;; *) more=("${extra[@]}") ;; esac
    taskset -c $((9 * i))-$((9 * i + 8)) uv run --no-sync python -m photomlip.train "${thermal[@]}" "${more[@]}" "$@" \
        --out runs/sweep2_cluster_$name > logs/sweep2_cluster_${name}_$SLURM_JOB_ID.log 2>&1 &
done
wait
export OMP_NUM_THREADS=1
c=0
for name in "${names[@]}"; do
    out=data/sweep2_cluster_md/$name
    for spec in "--T 300 --seed 50" "--T 300 --seed 51" "--T 400 --seed 52" "--T 300 --force-noise 0.03 --seed 53"; do
        taskset -c $c uv run --no-sync python scripts/student_md.py --model runs/sweep2_cluster_$name/model.pt \
            --system cluster --ps 10 $spec --out $out > /dev/null 2>&1 &
        c=$(( (c + 1) % 72 ))
    done
done
wait
uv run --no-sync python scripts/diagnose.py runs/sweep2_cluster_*
for name in "${names[@]}"; do
    echo "== stability $name"
    uv run --no-sync python scripts/stability.py data/sweep2_cluster_md/$name/*.extxyz
    grep -E '^holdout' logs/sweep2_cluster_${name}_$SLURM_JOB_ID.log
done
