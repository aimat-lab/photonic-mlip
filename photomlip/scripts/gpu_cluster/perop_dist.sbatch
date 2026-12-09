#!/usr/bin/env bash
# Distillation data for the 1/r student of biphenalenylidene -> dihydroperopyrene: umbrella-window MD with the round-2
# fine-tuned teacher (runs/perop_ft2_f32/perop_ft.model, float32; F 10.6 meV/A on unseen round-2 frames) in the windows
# of rounds 1 and 2 (13 torsion, 8 forming-distance in two chains, the relaxed distance scan from cis and 9 gap windows),
# a frame every 25 fs with the teacher's unbiased energy and forces. At 500 K (15 ps per window, ~18 000 frames) the
# frames double as the teacher's reference umbrella sampling; a second job at 600 K (5 ps per window) widens the
# coverage beyond the production distribution. Main windows: 8 workers (2 per GPU); the distance scan, then the gap
# windows (4 workers, 1 per GPU).
# Optional 4th argument: a Langevin seed (independent trajectories from the same start structures; the relaxed distance
# scan is then taken from runs/perop_dist_T500 instead of recomputed). 2026-11-08: seed 1 at 500 K, 30 ps per window,
# because the 800-epoch students overfit (two-layer: train F 17 vs val 42 meV/A), so more data should help.
# Usage: sbatch scripts/gpu_cluster/perop_dist.sbatch <T in K> <ps per window> <out dir> [seed]
#SBATCH --job-name=perop_dist
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=160G
#SBATCH --gres=gpu:4
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out

# (runs in the submit directory: sbatch --chdir=<project dir> ...)
export OMP_NUM_THREADS=4
O=$3
mkdir -p $O
seed=${4:-0}
common=(--mace runs/perop_mace --out $O --device cuda --model runs/perop_ft2_f32/perop_ft.model --T $1 --prod-ps $2
        --every-fs 25 --gap-every-fs 25 --seed $seed)
for i in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$((i % 4)) .venv/bin/python scripts/peropyrene/sample_windows.py "${common[@]}" --worker $i/8 \
        > $O/log_worker$i.txt 2>&1 &
done
if [ $seed = 0 ]; then
    CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/peropyrene/sample_windows.py "${common[@]}" --tasks dscan \
        > $O/log_dscan.txt 2>&1
    gapfrom=()
else
    gapfrom=(--dscan-from runs/perop_dist_T500)
fi
for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$i .venv/bin/python scripts/peropyrene/sample_windows.py "${common[@]}" --tasks gap \
        "${gapfrom[@]}" --worker $i/4 > $O/log_gap$i.txt 2>&1 &
done
wait
grep -h -E "torsion|d_form|gap|done|Error" $O/log_*.txt
ls $O/*.extxyz | wc -l
