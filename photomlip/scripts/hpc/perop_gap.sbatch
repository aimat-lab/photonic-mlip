#!/usr/bin/env bash
# Bond-forming region of the cis path for the biphenalenylidene -> dihydroperopyrene fine-tuning, which the umbrella
# chains of perop_samp miss (job 123253: the chain from Z stays trans-like above 2.3 A, the one from cis does not stretch
# beyond 1.9 A): relaxed MACE scan of the forming distance from the cis minimum (1.6 ... 3.0 A), then nine windows at
# 1.95 ... 2.75 A (60 eV/A^2, 20 frames each) from it, six workers on two GPUs (scripts/peropyrene/sample_windows.py
# --tasks dscan / gap). The output goes to runs/perop_samp, where the running label jobs pick it up.
#SBATCH --job-name=perop_gap
#SBATCH --account=<account>
#SBATCH --partition=dev-gpu-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=96G
#SBATCH --gres=gpu:2
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=6
O=runs/perop_samp
S="uv run --no-sync python scripts/peropyrene/sample_windows.py --mace runs/perop_mace --out $O --device cuda"
CUDA_VISIBLE_DEVICES=0 $S --tasks dscan || exit 1
for i in 0 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES=$((i % 2)) $S --tasks gap --worker $i/6 > $O/log_gap$i.txt 2>&1 &
done
wait
grep -h -E "gap|Error" $O/log_gap*.txt
