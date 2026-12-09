#!/usr/bin/env bash
# Fine-tuning of MACE-OMOL-0 (extra large) for the biphenalenylidene -> dihydroperopyrene reaction on the
# omega-B97M-V lowest-singlet labels (broken-symmetry UKS where lower): naive fine-tuning of all weights from the
# foundation model, its atomic energies kept (same level of theory as OMol25), charge 0 / multiplicity 1 inputs.
# Splits from scripts/peropyrene/labels_to_xyz.py (made once): train/valid = umbrella windows and basin MD (valid 10 %
# per window), test = the 86 check frames. Resumes from the latest checkpoint (dev partition: submit again until the
# model file exists; or --partition=gpu-h100,gpu-h200 --time=...). Then eval_teacher.py, fine-tuned vs foundation.
#SBATCH --job-name=perop_ft
#SBATCH --account=<account>
#SBATCH --partition=dev-gpu-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=8
D=data/peropyrene/ft
[ -f $D/train.xyz ] || uv run --no-sync python scripts/peropyrene/labels_to_xyz.py --labels 'runs/perop_lab/lab_*.jsonl' \
    --check runs/perop_dft/dft.jsonl --out $D || exit 1
cat $D/summary.json | head -n 12
mkdir -p runs/perop_ft
cd runs/perop_ft
../../.venv/bin/mace_run_train --name perop_ft --foundation_model ~/.cache/mace/MACE-omol-0-extra-large-1024.model \
    --multiheads_finetuning False --train_file ../../$D/train.xyz --valid_file ../../$D/valid.xyz \
    --energy_key REF_energy --forces_key REF_forces --total_charge_key total_charge --total_spin_key total_spin \
    --E0s foundation --loss weighted --energy_weight 20 --forces_weight 100 --lr 1e-4 --batch_size 4 \
    --valid_batch_size 8 --max_num_epochs 100 --patience 20 --ema --ema_decay 0.99 --default_dtype float64 \
    --device cuda --seed 0 --eval_interval 1 --restart_latest || exit 1
cd ../..
[ -f runs/perop_ft/perop_ft.model ] && uv run --no-sync python scripts/peropyrene/eval_teacher.py \
    --models ft=runs/perop_ft/perop_ft.model foundation=omol-0 --data $D/test.xyz $D/valid.xyz \
    --out runs/perop_ft/eval.json --device cuda
