#!/usr/bin/env bash
# Timing test: one carbon student (the carbon active-learning data and settings) trained for 3 epochs on one A100,
# and two at once on the same GPU, against ~120 s per epoch on 9 CPU cores.
#SBATCH --job-name=gpu_train_test
#SBATCH --account=<account>
#SBATCH --partition=dev_accelerated
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=38
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
args=(--data 'data/ref_carbon/*_s10[02468]_*.extxyz@::4' 'data/ref_carbon_lowT/*_s10[02468]_*.extxyz@::3'
      'data/ref_carbon_slowq/*_s3[01][02468]_*.extxyz@::16' 'data/ref_carbon_slowq_lowT/*_s3[01][02468]_*.extxyz@::6'
      'data/carbon/*.extxyz@::2' --train-only 'data/carbon_sr/*.extxyz'
      --elements 6 --kind cos --sigma-w 1 --core --f-scale 2 --lr 1e-3 --epochs 3 --clip 100 --threads 4 --device cuda)
uv run --no-sync python -m photomlip.train "${args[@]}" --out runs/gputest_single 2>&1 | grep -v Warn
for k in 0 1; do
    uv run --no-sync python -m photomlip.train "${args[@]}" --seed $k --out runs/gputest_pair$k > logs/gputest_pair${k}_$SLURM_JOB_ID.log 2>&1 &
done
wait
grep -h "^ep" logs/gputest_pair*_$SLURM_JOB_ID.log
nvidia-smi --query-gpu=memory.used --format=csv
