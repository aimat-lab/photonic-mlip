#!/usr/bin/env bash
# H+(H2O)21 sweep 3: student capacity. Sweep 2 (job 5221089): a cosine student trained on teacher MD alone reached
# 50 meV/A (6 %) on the held-out run, but with the wall and on-policy frames added the best was 125 meV/A, while the
# MLP stayed near 60: covering the extra regions strains the cosine net's capacity. Here, on sweep 2's data and the
# best sweep-2 settings (core, f-scale 0.5, lr 1e-3, sigma_w 1): wider hidden layer, more preconditioned inputs (K),
# a finer descriptor (n_max 8, l_max 6), and combinations; the MLP on the finer descriptor as the digital reference.
# On the NPU, h and the descriptor dimension set the matmul size per atom, not the number of NPU calls.
#SBATCH --job-name=cluster_sweep3
#SBATCH --account=<account>
#SBATCH --partition=cpuonly
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=76
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
thermal=(--data 'data/ref_cluster/hw21_T300_s1[01]_*.extxyz@::10' 'data/ref_cluster/hw21_T400_s13_*.extxyz@::10'
         'data/cluster/*.extxyz@::2' --holdout 'data/ref_cluster/hw21_T300_s12_*.extxyz@::25'
         --elements 1 8 --r-cut 6.0 --threads 9)
extra=(--train-only 'data/cluster_sr/*.extxyz' 'data/cluster_r3/*.extxyz' 'data/cluster_r4/*.extxyz'
       --core --f-scale 0.5 --lr 1e-3 --sigma-w 1 --n-max 6 --l-max 4)
runs=(
    "cos_h2048           --kind cos --h 2048"
    "cos_h4096           --kind cos --h 4096"
    "cos_K256            --kind cos --K 256"
    "cos_n8l6            --kind cos --n-max 8 --l-max 6"
    "cos_n8l6_K256       --kind cos --n-max 8 --l-max 6 --K 256"
    "cos_n8l6_K256_h2048 --kind cos --n-max 8 --l-max 6 --K 256 --h 2048"
    "cos_h2048_sw07      --kind cos --h 2048 --sigma-w 0.7"
    "mlp_n8l6_K256       --kind mlp --n-max 8 --l-max 6 --K 256"
)
names=()
export OMP_NUM_THREADS=9
for i in "${!runs[@]}"; do
    set -- ${runs[$i]}
    name=$1; shift
    names+=("$name")
    more=("${extra[@]}")
    taskset -c $((9 * i))-$((9 * i + 8)) uv run --no-sync python -m photomlip.train "${thermal[@]}" "${more[@]}" "$@" \
        --out runs/sweep3_cluster_$name > logs/sweep3_cluster_${name}_$SLURM_JOB_ID.log 2>&1 &
done
wait
export OMP_NUM_THREADS=1
c=0
for name in "${names[@]}"; do
    out=data/sweep3_cluster_md/$name
    for spec in "--T 300 --seed 50" "--T 300 --seed 51" "--T 400 --seed 52" "--T 300 --force-noise 0.03 --seed 53"; do
        taskset -c $c uv run --no-sync python scripts/student_md.py --model runs/sweep3_cluster_$name/model.pt \
            --system cluster --ps 10 $spec --out $out > /dev/null 2>&1 &
        c=$(( (c + 1) % 72 ))
    done
done
wait
uv run --no-sync python scripts/diagnose.py runs/sweep3_cluster_*
for name in "${names[@]}"; do
    echo "== stability $name"
    uv run --no-sync python scripts/stability.py data/sweep3_cluster_md/$name/*.extxyz
    grep -E '^holdout' logs/sweep3_cluster_${name}_$SLURM_JOB_ID.log
done
