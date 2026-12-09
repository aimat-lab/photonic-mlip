#!/usr/bin/env bash
# Training geometries for the biphenalenylidene -> dihydroperopyrene fine-tuning: MACE-OMOL-0 umbrella-window MD at
# 500 K along the central torsion (13 windows) and the forming C-C distance (8 windows in two chains), 40 frames each
# (scripts/peropyrene/sample_windows.py). Six workers on two GPUs (42 atoms use a fraction of an H100): workers 0 and 1
# the two distance chains, 2-5 the torsion windows. Finished windows are kept, so a resubmission does the rest.
#SBATCH --job-name=perop_samp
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
mkdir -p $O
for i in 0 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES=$((i % 2)) uv run --no-sync python scripts/peropyrene/sample_windows.py --mace runs/perop_mace \
        --out $O --device cuda --worker $i/6 > $O/log_worker$i.txt 2>&1 &
done
wait
grep -h -E "torsion|d_form|done|Error" $O/log_worker*.txt
ls $O/DONE
