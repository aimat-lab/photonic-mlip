#!/usr/bin/env bash
# gpu_cluster copy of scripts/hpc/perop_ft.sbatch in float32 (the RTX 4090 has 1/64-rate FP64): fine-tuning of
# MACE-OMOL-0 (extra large) on the omega-B97M-V lowest-singlet labels, same splits (data/peropyrene/ft, made by
# labels_to_xyz.py from the hpc labels and uploaded) and same settings as the float64 run on hpc, which stays
# the reference. Resumes from the latest checkpoint. Then eval_teacher.py (float64 inference), fine-tuned vs foundation.
#SBATCH --job-name=perop_ft_f32
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=8
D=data/peropyrene/ft
[ -f $D/train.xyz ] || { echo "$D/train.xyz missing"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv
mkdir -p runs/perop_ft_f32
cd runs/perop_ft_f32
../../.venv/bin/mace_run_train --name perop_ft --foundation_model ~/.cache/mace/MACE-omol-0-extra-large-1024.model \
    --multiheads_finetuning False --train_file ../../$D/train.xyz --valid_file ../../$D/valid.xyz \
    --energy_key REF_energy --forces_key REF_forces --total_charge_key total_charge --total_spin_key total_spin \
    --E0s foundation --loss weighted --energy_weight 20 --forces_weight 100 --lr 1e-4 --batch_size 4 \
    --valid_batch_size 8 --max_num_epochs 100 --patience 20 --ema --ema_decay 0.99 --default_dtype float32 \
    --device cuda --seed 0 --eval_interval 1 --restart_latest || exit 1
cd ../..
[ -f runs/perop_ft_f32/perop_ft.model ] && .venv/bin/python scripts/peropyrene/eval_teacher.py \
    --models ft=runs/perop_ft_f32/perop_ft.model foundation=omol-0 --data $D/test.xyz $D/valid.xyz \
    --out runs/perop_ft_f32/eval.json --device cuda
