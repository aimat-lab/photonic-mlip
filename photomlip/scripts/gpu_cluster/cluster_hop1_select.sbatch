#!/usr/bin/env bash
# Hop round 1 for the cluster student (after cluster_hopfix2.sbatch, whose all-round students still hop 1.28-1.37 per ps
# against 1.12-1.15 for the teacher): query by committee on the 32 digital BAOAB runs of the four test-2 students
# (runs/hopfix_md/*/digital_s*, 50 ps, frames every 10 fs). Committee: the six two-layer students of tests 1 and 2.
# Per run, every 2nd frame after 2 ps: the 10 frames with the largest sigma_F, the 6 with the largest sigma_F among frames
# with a shared proton (delta < 0.1 A) and 2 random frames, at least 4 read frames apart. Output: unlabelled frames in
# al/cluster_hop1/sel/, labelled with OMOL-0 on hpc (scripts/hpc/label_hop1.sbatch).
# Usage: sbatch --chdir=<project dir> scripts/gpu_cluster/cluster_hop1_select.sbatch
#SBATCH --job-name=cluster_hop1_select
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
models="runs/hopfix_td_s0/model.pt runs/hopfix_td_s1/model.pt runs/hopfix_al_s0/model.pt runs/hopfix_al_s1/model.pt
        runs/hopfix_altd_s0/model.pt runs/hopfix_altd_s1/model.pt"
mkdir -p al/cluster_hop1/sel
jobs=()
k=0
for m in hopfix_al_s0 hopfix_al_s1 hopfix_altd_s0 hopfix_altd_s1; do
    for d in runs/hopfix_md/$m/digital_s*; do
        jobs+=("$d/traj.extxyz --seed $k --out al/cluster_hop1/sel/${m}_$(basename $d).extxyz")
        k=$((k + 1))
    done
done
printf '%s\n' "${jobs[@]}" | xargs -P 32 -I{} bash -c ".venv/bin/python scripts/select_frames.py {} --models $(echo $models) \
--every 2 --skip 100 --top 10 --sharing 6 --random 2 --gap 4 --threads 1" 2>&1 | grep -v Warning
echo "selected $(cat al/cluster_hop1/sel/*.extxyz | grep -c Properties) frames in $(ls al/cluster_hop1/sel/*.extxyz | wc -l) files"
