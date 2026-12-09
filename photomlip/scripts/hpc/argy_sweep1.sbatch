#!/usr/bin/env bash
# Li6PS5Cl (argyrodite) sweep 1: which cosine student for the 4-element solid electrolyte, and what a wider descriptor
# costs or buys in accuracy. The NPU case for this system is a network that dominates the step: the species-resolved
# power spectrum is 1524 wide at n_max 6 / l_max 4 and 3728 at 8 / 6 (the water cluster's: 402), so the preconditioned
# input K and with it the matmuls can be 4-15x larger at the same host cost per neighbor. Data: the teacher MD of round
# 0 (MATPES-r2SCAN-0, 300-1100 K, Cl/S site swaps, +-2 % strain, 52 and 104 atoms); held out: four separate runs.
# Waits (at most 2 h) until the round-0 trajectories are complete (1000 frames each). Two trainings per A100.
#SBATCH --job-name=argy_sweep1
#SBATCH --account=<account>
#SBATCH --partition=accelerated
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=76
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
t0=$(date +%s)
while true; do
    n=$(for f in data/ref_argy/*.extxyz data/ref_argy_holdout/*.extxyz; do
            [ "$(grep -c Lattice "$f")" -ge 1000 ] && echo "$f"; done | wc -l)
    [ "$n" -ge 32 ] && break
    if [ $(( $(date +%s) - t0 )) -gt 7200 ]; then echo "data incomplete ($n of 32 runs), training on what exists"; break; fi
    sleep 300
done
common=(--data 'data/ref_argy/*.extxyz@::4' --holdout 'data/ref_argy_holdout/*.extxyz@::20'
        --elements 3 15 16 17 --core --f-scale 1.0 --lr 1e-3 --clip 50 --sigma-w 1 --epochs 150 --threads 9)
runs=(
    "cos_n6l4_rc5_K256           --kind cos --r-cut 5.0 --n-max 6 --l-max 4 --K 256"
    "cos_n6l4_rc5_K512           --kind cos --r-cut 5.0 --n-max 6 --l-max 4 --K 512"
    "cos_n6l4_rc5_K1524          --kind cos --r-cut 5.0 --n-max 6 --l-max 4 --K 1524"
    "cos_n6l4_rc6_K512           --kind cos --r-cut 6.0 --n-max 6 --l-max 4 --K 512"
    "cos_n8l6_rc5_K1024          --kind cos --r-cut 5.0 --n-max 8 --l-max 6 --K 1024"
    "cos_n8l6_rc5_K3728          --kind cos --r-cut 5.0 --n-max 8 --l-max 6 --K 3728"
    "cos_n6l4_rc5_K512_h2048     --kind cos --r-cut 5.0 --n-max 6 --l-max 4 --K 512 --h 2048 --lr-a 0.5"
    "mlp_n6l4_rc5_K512           --kind mlp --r-cut 5.0 --n-max 6 --l-max 4 --K 512"
)
export OMP_NUM_THREADS=9
nvidia-smi --query-gpu=name,memory.total --format=csv
for i in "${!runs[@]}"; do
    set -- ${runs[$i]}
    name=$1; shift
    uv run --no-sync python -m photomlip.train "${common[@]}" "$@" --device cuda:$((i % 4)) \
        --out runs/argy_sweep1_$name > logs/argy_sweep1_${name}_$SLURM_JOB_ID.log 2>&1 &
done
wait
python3 scripts/runs_table.py runs/argy_sweep1_*
for f in logs/argy_sweep1_*_$SLURM_JOB_ID.log; do echo "== $f"; grep -E '^holdout' "$f"; done
