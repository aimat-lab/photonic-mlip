#!/usr/bin/env bash
# Round 2 of the fine-tuning of MACE-OMOL-0 (extra large) for biphenalenylidene -> dihydroperopyrene, in float32 on
# gpu_cluster (round 1: float32 here and float64 on hpc gave the same model, test F 8.3 / 8.1 meV/A): from the foundation
# model again, on the omega-B97M-V labels of both rounds (data/peropyrene/ft2 from labels_to_xyz.py: round 1 and the
# round-2 windows sampled with the round-1 model; test = the same 86 check frames). Settings as round 1. Then
# eval_teacher.py: round 2 vs round 1 vs foundation.
#SBATCH --job-name=perop_ft2_f32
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
D=data/peropyrene/ft2
[ -f $D/train.xyz ] || { echo "$D/train.xyz missing"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv
mkdir -p runs/perop_ft2_f32
cd runs/perop_ft2_f32
../../.venv/bin/mace_run_train --name perop_ft --foundation_model ~/.cache/mace/MACE-omol-0-extra-large-1024.model \
    --multiheads_finetuning False --train_file ../../$D/train.xyz --valid_file ../../$D/valid.xyz \
    --energy_key REF_energy --forces_key REF_forces --total_charge_key total_charge --total_spin_key total_spin \
    --E0s foundation --loss weighted --energy_weight 20 --forces_weight 100 --lr 1e-4 --batch_size 4 \
    --valid_batch_size 8 --max_num_epochs 100 --patience 20 --ema --ema_decay 0.99 --default_dtype float32 \
    --device cuda --seed 0 --eval_interval 1 --restart_latest || exit 1
cd ../..
[ -f runs/perop_ft2_f32/perop_ft.model ] && .venv/bin/python scripts/peropyrene/eval_teacher.py \
    --models ft2=runs/perop_ft2_f32/perop_ft.model ft1=runs/perop_ft_f32/perop_ft.model foundation=omol-0 \
    --data $D/test.xyz $D/valid.xyz --out runs/perop_ft2_f32/eval.json --device cuda
