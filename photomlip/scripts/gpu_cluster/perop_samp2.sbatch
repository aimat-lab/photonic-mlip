#!/usr/bin/env bash
# Round 2 of the fine-tuning geometries for biphenalenylidene -> dihydroperopyrene: the umbrella windows of round 1
# (scripts/hpc/perop_samp.sbatch and perop_gap.sbatch: 13 torsion windows, 8 forming-distance windows in two chains,
# the relaxed distance scan from cis and 9 gap windows), now with MD on the fine-tuned teacher
# (runs/perop_ft_f32/perop_ft.model, float32) and 12 frames per window (every 250 fs of 3 ps): ~375 frames where the
# fine-tuned model goes, for the omega-B97M-V labels of round 2. Main windows: six workers on GPUs 0 and 1; the
# distance scan and then the gap windows (three workers) on GPU 2.
#SBATCH --job-name=perop_samp2
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=120G
#SBATCH --gres=gpu:3
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=4
O=runs/perop_samp2
mkdir -p $O
common=(--mace runs/perop_mace --out $O --device cuda --model runs/perop_ft_f32/perop_ft.model --prod-ps 3
        --every-fs 250 --gap-every-fs 250)
for i in 0 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES=$((i % 2)) .venv/bin/python scripts/peropyrene/sample_windows.py "${common[@]}" --worker $i/6 \
        > $O/log_worker$i.txt 2>&1 &
done
CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/peropyrene/sample_windows.py "${common[@]}" --tasks dscan \
    > $O/log_dscan.txt 2>&1
for i in 0 1 2; do
    CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/peropyrene/sample_windows.py "${common[@]}" --tasks gap \
        --worker $i/3 > $O/log_gap$i.txt 2>&1 &
done
wait
grep -h -E "torsion|d_form|gap|done|Error" $O/log_*.txt
ls $O/*.extxyz | wc -l
