#!/usr/bin/env bash
# Teacher check for the biphenalenylidene -> dihydroperopyrene reaction, step 1: MACE-OMOL-0 minima (E, Z, trans and
# cis dihydro products), relaxed scan of the central C=C torsion with triplet single points, climbing-image NEBs Z ->
# trans and Z -> cis, and 2 ps MD at 500 K from each minimum (scripts/peropyrene/mace_paths.py). On the 1-h dev
# partition (gpu-h100 queue is days long): minima, scan and Z on one GPU, then both NEBs and the four MD runs as four
# processes on two GPUs (42 atoms use a fraction of an H100). The NEBs stop 6 min before the time limit; every stage
# resumes from runs/perop_mace, so a resubmission does the rest.
#SBATCH --job-name=perop_mace
#SBATCH --account=<account>
#SBATCH --partition=dev-gpu-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --gres=gpu:2
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

cd "$SLURM_SUBMIT_DIR"
T0=$(date +%s)
export OMP_NUM_THREADS=8
O=runs/perop_mace
S="uv run --no-sync python scripts/peropyrene/mace_paths.py --out $O --device cuda"
mkdir -p $O
CUDA_VISIBLE_DEVICES=0 $S --stages min,scan,z || exit 1
left=$(( (3600 - 360 - $(date +%s) + T0) / 60 ))
echo "minima, scan and Z done after $(( ($(date +%s) - T0) / 60 )) min; NEB limit $left min"
CUDA_VISIBLE_DEVICES=0 $S --stages neb_trans --neb-minutes $left > $O/log_neb_trans.txt 2>&1 &
CUDA_VISIBLE_DEVICES=1 $S --stages neb_cis --neb-minutes $left > $O/log_neb_cis.txt 2>&1 &
CUDA_VISIBLE_DEVICES=0 $S --stages md_E,md_Z > $O/log_md_EZ.txt 2>&1 &
CUDA_VISIBLE_DEVICES=1 $S --stages md_trans,md_cis > $O/log_md_tc.txt 2>&1 &
wait
$S --summary
grep -hE "NEB|MD |Error|error" $O/log_*.txt
for f in min_E min_Z min_trans min_cis scan neb_trans neb_cis md_E md_Z md_trans md_cis; do
    [ -f $O/$f.extxyz ] || { echo "missing $O/$f.extxyz"; exit 1; }
done
